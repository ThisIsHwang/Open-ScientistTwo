"""Paper-only search contracts using synthetic model, literature and execution transports."""

import pytest

from scientisttwo.live.models import DevelopmentSpec, Observation
from scientisttwo.research import audit
from scientisttwo.research.contracts import SelectionReview
from scientisttwo.store import IntegrityError
from test_research_workflow import with_offset
from test_scientisttwo_v1 import make


def test_seed_coverage_is_not_novelty_and_duplicates_get_feedback(tmp_path):
    controller, store, roles = make(tmp_path, reject=True)
    respond = controller.backend.responder
    retries = {}

    def scripted(role, inputs):
        result = respond(role, inputs)
        if role in {"initial_idea", "additional_idea"}:
            i = inputs["index"]
            if inputs["attempt"]:
                retries[i] = inputs["previous_assessment"]
                result["hypothesis"] = f"Replacement {i}"
            elif i == 1:
                result["hypothesis"] = "  REPLACEMENT   0 "
            elif i == 2:
                result["title"] = " FIXTURE-SEED-0 "
        if role == "novelty_checker" and "other_seeds" in inputs:
            assert all("novelty_score" not in seed for seed in inputs["other_seeds"])
            if inputs["idea"]["hypothesis"] == "Synthetic offset mechanism 0":
                result.update(seed_decision="Regenerate", score=4, feedback="Try a new mechanism")
            if inputs["idea"]["hypothesis"] == "Replacement 1":
                result["score"] = 9
        return result

    controller.backend.responder = scripted
    try:
        assert controller.run()["outcome"] == "no_successful_idea"
        assert retries[0]["effective_status"] == "verified_scope"
        assert retries[0]["feedback"] == "Try a new mechanism"
        assert retries[0]["rejected_idea"]["hypothesis"] == "Synthetic offset mechanism 0"
        assert "Duplicate hypothesis" in retries[1]["feedback"]
        assert "Duplicate title" in retries[2]["feedback"]
        assert store.json(store.get("paper/round/0"))["proposals"][0]["title"] == "fixture-seed-1"
        assert roles.count("novelty_checker") == 7 + 4  # 6 accepted, 1 rejected, 4 evolved
        assert not store.get("novelty/seed/1/0/novelty")
        replay = audit._ReplayStore(tmp_path / "audit", store)
        try:
            assert audit._literature(store, replay)
        finally:
            replay.close()
    finally:
        store.close()


def test_zero_novelty_stops_before_experimentation_when_retries_exhausted(tmp_path):
    controller, store, roles = make(tmp_path)
    respond = controller.backend.responder

    def scripted(role, inputs):
        result = respond(role, inputs)
        if role == "novelty_checker":
            result.update(score=0, seed_decision="Accept", feedback="No distinction")
        return result

    controller.backend.responder = scripted
    try:
        state = controller.run()
        assert state["outcome"] == "paper_evidence_incomplete"
        assert "No novelty (0/10)" in state["reason"]
        assert "No distinction" in state["reason"]
        assert roles.count("novelty_checker") == controller.config.workflow.novelty_attempts
        assert "baseline_plan" not in roles and "implement" not in roles
    finally:
        store.close()


def test_engineering_exhaustion_is_bad_and_evolver_gets_bounded_logs(tmp_path, monkeypatch):
    controller, store, roles = make(tmp_path, reject=True)
    respond = controller.backend.responder
    feedback = controller.feedback

    def with_logs(result):
        return {**feedback(result), "execution_logs": ["x" * 5000 + result.id]}

    def scripted(role, inputs):
        if role == "engineer":
            return with_offset(inputs["candidate"], 0.4).model_dump()
        result = respond(role, inputs)
        if role == "critic" and roles.count("critic") <= 3:
            return {"decision": "Engineer", "reason": "Synthetic repair"}
        if role == "evolve":
            assert [v["decision"]["decision"] for v in inputs["attempts"][:3]] == [
                "Engineer",
                "Engineer",
                "Bad",
            ]
            assert "Synthetic repair" in inputs["attempts"][2]["decision"]["reason"]
            logs = inputs["diagnostics"]
            assert [v["trial_id"] for v in logs] == [t["id"] for t in inputs["attempts"]]
            assert (
                sum(len(v["execution_logs"][0]) for v in logs) <= controller.config.log_tail_chars
            )
            assert all(v["execution_logs"][0].endswith(v["trial_id"]) for v in logs)
        return result

    monkeypatch.setattr(controller, "feedback", with_logs)
    controller.backend.responder = scripted
    try:
        assert controller.run()["outcome"] == "no_successful_idea"
        assert roles.count("evolve") == 4
        assert "full_set_coder" not in roles
    finally:
        store.close()


def test_changed_handoff_must_pass_specification_screen_before_full_run(tmp_path):
    controller, store, roles = make(tmp_path, reject=True)
    controller.backend.handoff = "scientific"
    respond = controller.backend.responder

    def scripted(role, inputs):
        result = respond(role, inputs)
        if role == "critic" and roles.count("critic") == 1:
            result["decision"] = "Good"
        if role == "paper_rules" and inputs["purpose"] == "full_handoff_rescreen":
            result["supported"] = False
        return result

    controller.backend.responder = scripted
    try:
        assert controller.run()["outcome"] == "no_successful_idea"
        key = "search/0/0/full-handoff/rescreen"
        assert not store.json(store.get("paper/rules/" + key))["decision"]["supported"]
        recheck = next(t for t in controller.trials if t["id"] == key)
        assert recheck["decision"]["decision"] == "Bad"
        assert not any(t["result"]["phase"] == "full" for t in controller.trials)
    finally:
        store.close()


def test_selector_and_audit_share_the_original_guardrail_reference(tmp_path, monkeypatch):
    controller, store, _ = make(tmp_path)
    spec = DevelopmentSpec(
        metric="mse",
        direction="minimize",
        metric_specs={
            "cost": {"direction": "minimize", "max_degradation": 1.0},
        },
    )
    controller.config = controller.config.model_copy(update={"development": spec})

    def observation(key, loss, cost):
        return Observation(
            id=key,
            phase="full",
            status="success",
            protocol_hash="same",
            code_ref="fixture",
            metric="mse",
            value=loss,
            values=[loss],
            prediction_refs=["test"],
            metrics={"mse": loss, "cost": cost},
            metric_values={"mse": [loss], "cost": [cost]},
        )

    baseline = observation("baseline/full", 1.0, 10.0)
    candidate = observation("A", 0.9, 11.0)
    best = observation("B", 0.8, 8.0)
    controller.baselines["full"] = baseline
    trials = [
        {"id": v.id, "decision": {"decision": "Good"}, "result": v.model_dump()}
        for v in (candidate, best)
    ]
    store.set("paper/baseline", store.put_json({"reproduced": {"full": baseline.model_dump()}}))
    request = {}

    def select(key, role, inputs, schema):
        assert role == "selection_review"
        assert inputs["eligible_ids"] == ["A", "B"]
        assert [v["trial_id"] for v in inputs["diagnostics"]] == ["A", "B"]
        request["inputs"] = inputs
        return SelectionReview(selected_id="B", reason="Lower error")

    monkeypatch.setattr(controller, "ask", select)
    monkeypatch.setattr(controller, "evidence_package", lambda *a, **kw: {})
    monkeypatch.setattr(audit, "_observation", lambda _, key: {"A": candidate, "B": best}[key])
    monkeypatch.setattr(
        audit, "_agent", lambda *_: (request, store.json(store.get("selection_review")))
    )
    try:
        assert not controller.comparison(candidate, best)["valid"]
        assert controller.research_selection(trials, trials[1]) == trials[1]
        assert audit._selection(store, controller.config, controller.adapter)[0]["status"] == "pass"
        trials[0]["result"] = observation("invalid", 0.9, 12.0).model_dump()
        with pytest.raises(IntegrityError, match="validated full-set"):
            controller.research_selection(trials, trials[1])
    finally:
        store.close()


def test_verifier_sees_original_and_all_prior_assessments_until_round_limit(tmp_path):
    controller, store, roles = make(tmp_path)
    respond = controller.backend.responder

    def incomplete(role, inputs):
        result = respond(role, inputs)
        index = roles.count(role) - 1
        assert role in {"limitations", "verify_limitations"}
        assert any(s["id"] == "original-paper" for s in inputs["sources"])
        assert len(inputs["prior_findings"]) == index
        if index:
            assert inputs["prior_findings"][0]["extraction"]["limitations"] == ["Limitation 0"]
            assert inputs["prior_findings"][-1]["verification"]["reason"] == f"Missing {index}"
        result["limitations"] = [f"Limitation {index}"]
        if role == "verify_limitations":
            assert "sufficiently complete" in inputs["objective"]
            result.update(relevant=False, reason=f"Missing {index + 1}")
        return result

    controller.backend.responder = incomplete
    try:
        assert controller.run()["outcome"] == "insufficient_limitations"
        assert roles.count("limitations") == roles.count("verify_limitations") == 16
    finally:
        store.close()
