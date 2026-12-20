"""Replay ScholarPeer concern identities through the actual paper rebuttal pipeline."""

import pytest
from pydantic import ValidationError

from scientisttwo.live.supplementary import (
    Concern,
    ConcernCoverage,
    ConcernDisposition,
    SupplementaryExecution,
    SupplementaryNegotiation,
    summarize_coverage,
)
from scientisttwo.research.paper_audit import verify_paper
from test_scientisttwo_v1 import make


def test_dotted_and_long_review_concerns_reach_rebuttal_and_reply(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, _ = make(tmp_path, rebuttal=True)
    scripted = controller.backend.responder
    long_text = "  " + "x" * 9996 + "  "
    expected = {"R1.2": long_text, "R1.3": "Can you obtain independent data?"}

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "peer_review" and output["score"] < 8:
            template = output["concerns"][0]
            output.update(questions=[], weaknesses=[])
            output["concerns"] = [
                dict(template, id=identifier, text=text) for identifier, text in expected.items()
            ]
        if role == "rebuttal_planner":
            assert {c["id"]: c["text"] for c in inputs["concerns"]} == expected
            assert inputs["reference_contract"]["concern_ids"] == list(expected)
            output["plans"][0]["concern_ids"] = ["R1.2"]
            output["unaddressed_concerns"] = [
                dict(concern_ids=["R1.3"], reason="Independent data unavailable")
            ]
        return output

    controller.backend.responder = respond
    try:
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        record = store.json(store.get("supplementary/method/0/rebuttal/0"))
        negotiation = SupplementaryNegotiation.model_validate(record["negotiation"])
        assert {c.id: c.text for c in negotiation.concerns} == expected
        executions = [SupplementaryExecution.model_validate(row) for row in record["executions"]]
        coverage = [ConcernCoverage.model_validate(row) for row in record["coverage"]]
        assert summarize_coverage(negotiation, executions, store=store) == coverage
        assert {c.concern_id: c.status for c in coverage} == {
            "R1.2": "executed",
            "R1.3": "unfulfilled",
        }
        responses = store.json(store.get("research_manuscript"))["concern_responses"]
        assert {r["concern_id"]: r["status"] for r in responses} == {
            "R1.2": "executed",
            "R1.3": "unaddressed",
        }
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
    finally:
        store.close()


def test_concern_expansion_preserves_legacy_ids_and_other_limits():
    assert Concern(id="_" * 128, review_key="review", text="legacy").id == "_" * 128
    with pytest.raises(ValidationError):
        Concern(id="R1.2", review_key="review", text="x" * 10001)
    with pytest.raises(ValidationError):
        ConcernDisposition(concern_ids=["R1.2"], reason="x" * 4001)
    with pytest.raises(ValidationError):
        SupplementaryExecution(
            plan_id="R1.2",
            status="not_run",
            seeds=[],
            evaluation_count=0,
            completed_diagnostics=[],
            observation_ids=[],
        )
