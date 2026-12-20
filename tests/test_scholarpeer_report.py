"""The paper reviewer supplies the report. The controller decides when to stop."""

from contextlib import closing
from functools import partial
import json

from pydantic import ValidationError
import pytest

from scientisttwo.backends import structured_schema
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.research import stages
from scientisttwo.research.reviews import fixture_review
from scientisttwo.research.scholarpeer.workflow import (
    LegacyReview,
    Review,
    _convert,
    rebuttal_concerns,
    run_review,
    verify_reviews,
)
from scientisttwo.store import IntegrityError, canonical, digest
from test_scientisttwo_v1 import make


@pytest.fixture(autouse=True)
def instant_transport(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)


def test_section_headings_do_not_exhaust_a_combined_report_limit():
    report = {
        "score": 8, "score_scale": 10, "summary": "a" * 2500, "strengths": ["b" * 2500],
        "weaknesses": ["c" * 2500], "questions": ["d" * 2450], "limitations_and_ethics": "e" * 25,
        "concerns": [],
    }
    # Only 9,975 characters. The old flat summary added section headings.
    old = LegacyReview.model_validate({**fixture_review().model_dump(), **report})
    with pytest.raises(AgentOutputError, match="10000"):
        _convert(old)
    assert _convert(Review.model_validate(report)).model_dump() == report
    lengthy = Review.model_validate({**report, "questions": ["Q" * 10000, "R" * 10000]})
    assert [c.text for c in rebuttal_concerns("peer", lengthy)] == [
        *lengthy.questions, *lengthy.weaknesses,
    ]
    for invalid in ({"questions": ["Q" * 10001]}, {"score": 11}, {"score_scale": 5}):
        with pytest.raises(ValidationError):
            Review.model_validate({**report, **invalid})


@pytest.mark.parametrize("legacy", [False, True])
def test_independent_peer_report_and_legacy_replay(tmp_path, monkeypatch, legacy):
    controller, store, roles = make(tmp_path, rebuttal=True)
    respond = controller.backend.responder
    reports = []
    if legacy:
        # Recreate the archived request, including the pre-change schema hash.
        assert digest(canonical(LegacyReview.model_json_schema())) == (
            "d74fbffb484e5b53e2554b8dcea50ef2f05c71719ca17d49b754654032211b02"
        )
        monkeypatch.setattr(stages, "run_review", partial(run_review, legacy_review=True))

    def scripted(role, inputs):
        output = respond(role, inputs)
        if role == "peer_review":
            if legacy:
                output = {**fixture_review(score=output["score"]).model_dump(), **output}
            else:
                wire = structured_schema(Review.model_json_schema())
                assert not {"decision", "rubric"} & wire["properties"].keys()
                assert not {"decision", "rubric"} & output.keys()
                assert "8/10" not in json.dumps(wire)
                assert "early-stop" not in json.dumps([wire, inputs])
                assert "10000" not in inputs["response_contract"]
                output.update(summary="Summary. " * 1400, strengths=["Strength. " * 700])
            reports.append(output)
        if role == "rebuttal_planner":
            assert inputs["feedback"]["scientific_review"] == reports[0]
        if role == "paper_meta":
            assert inputs["review"] == reports[1]
        return output

    controller.backend.responder = scripted
    with closing(store):
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        assert roles.count("peer_review") == 2 and roles.count("rebuttal_planner") == 1
        assert reports[0]["score"] < 8 <= reports[1]["score"]
        assert verify_reviews(store, controller.config) == 2
        key = "paper/peer/method/0/review/0"
        trace = store.json(store.get(key))
        if legacy:
            assert "review_format" not in trace
            trace["review_format"] = "scholarpeer-g8"
        else:
            assert trace.pop("review_format") == "scholarpeer-g8"
        store.set(key, store.put_json(trace))
        with pytest.raises(IntegrityError, match="differs from reconstructed prompt"):
            verify_reviews(store, controller.config)
