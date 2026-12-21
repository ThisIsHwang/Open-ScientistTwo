"""Paper-only search contracts using synthetic model, literature and execution transports."""

import pytest
from pydantic import ValidationError

from scientisttwo.live.context import input_characters
from scientisttwo.live.models import DevelopmentSpec, LiveSpec, Observation
from scientisttwo.research import audit
from scientisttwo.research.contracts import SeedProposal, SelectionReview
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError
from test_research_workflow import with_offset
from test_scientisttwo_v1 import make


def use_archived_seed_policy(controller):
    # The two-attempt seed policy belongs to manifests with a fixed writer allowance.
    frozen = controller.config.model_dump()
    frozen["workflow"].update(version=1, novelty_attempts=2, paperorchestra_max_calls=54)
    controller.config.workflow = LiveSpec.model_validate(frozen).workflow


@pytest.mark.parametrize("legacy", [False, True])
def test_seed_query_is_public_scoped_and_bound_to_the_frozen_lookup(tmp_path, legacy):
    controller, store, roles = make(tmp_path, reject=True)
    if legacy:
        use_archived_seed_policy(controller)
    respond = controller.backend.responder
    searches = []

    def scripted(role, inputs):
        value = respond(role, inputs)
        if role in {"initial_idea", "additional_idea"}:
            assert "public_query" in inputs["objective"]
            assert ("rejection_history" in inputs) is not legacy
            assert all("public_query" not in idea for idea in inputs["existing_ideas"])
            value["public_query"] = f"synthetic offset tests, method-{inputs['index']}"
        if role == "novelty_checker":
            assert "public_query" not in inputs["idea"]
            assert all("public_query" not in seed for seed in inputs["other_seeds"])
            bundle = inputs["literature"]
            assert {s["id"] for s in bundle["sources"]} == set(value["source_ids"])
            assert len(bundle["sources"]) == 2
            searches.append(bundle["query"])
        if role == "implement":
            assert "public_query" not in inputs["idea"]
        return value

    controller.backend.responder = scripted
    try:
        assert controller.run()["outcome"] == "no_successful_idea"
        assert searches == [f"synthetic offset tests method-{i} before:2026-09-18" for i in range(6)]
        assert "paper_query" not in roles
        assert all("public_query" not in t["idea"] for t in controller.trials)
        assert verify_paper(store, controller.config)
        store.cache("live-agent/seed/0/0/novelty/query", {}, {})
        with pytest.raises(IntegrityError, match="unexpected standalone seed query"):
            verify_paper(store, controller.config)
    finally:
        store.close()


@pytest.mark.parametrize("query", ["https://example.invalid", "/tmp/private", "name@example.org",
                                    "topic\nsecond query", "x" * 221])
def test_seed_rejects_nonpublic_search_fields(query):
    with pytest.raises(ValidationError):
        SeedProposal(title="Seed", hypothesis="Example hypothesis", source_ids=[], public_query=query)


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
                result["hypothesis"] = "  Replacement   0 "
            elif i == 2:
                result["title"] = " fixture-seed-0 "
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
        assert roles.count("novelty_checker") == 7 and "paper_query" not in roles
        assert store.json(store.get("research-admission/seed-generation"))["required_model_calls"] == 12
        assert store.json(store.get("research-admission/seed/0/1/regenerate"))["required_model_calls"] == 2
        assert roles.count("evolve") == 4
        evolved = [t["idea"] for t in controller.trials if t["idea"]["title"].startswith("Evolution")]
        assert len(evolved) == 4
        assert all(
            i["novelty_score"] is None and i["novelty_scope"] == "not_assessed" for i in evolved
        )
        assert not store.get("novelty/seed/1/0/novelty")
        replay = audit._ReplayStore(tmp_path / "audit", store)
        try:
            assert audit._literature(store, replay)
        finally:
            replay.close()
    finally:
        store.close()


def test_legacy_zero_novelty_obeys_frozen_attempt_limit(tmp_path):
    controller, store, roles = make(tmp_path)
    use_archived_seed_policy(controller)
    assert LiveSpec.model_validate_json(controller.config.model_dump_json()) == controller.config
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


def test_pool_retries_until_complete_and_audits_all_rejections(tmp_path):
    controller, store, roles = make(tmp_path, reject=True)
    respond = controller.backend.responder
    limitations = [f"Actionable finding {i}" for i in range(19)]

    def scripted(role, inputs):
        result = respond(role, inputs)
        if role in {"limitations", "verify_limitations"}:
            if role == "verify_limitations":
                assert inputs["assessment"]["limitations"] == limitations
            result["limitations"] = limitations
        if role in {"initial_idea", "additional_idea"}:
            assert inputs["limitations"]["limitations"] == limitations
            index, attempt = inputs["index"], inputs["attempt"]
            history = inputs["rejection_history"]
            assert len(history) == (11 if index else attempt)
            if index == 0:
                if attempt >= 2:
                    assert "No novelty (0/10)" in history[0]["feedback"]
                    assert "already rejected" in history[1]["feedback"]
                    result["hypothesis"] = f"Revised mechanism {attempt}"
                if attempt == 1:
                    result["hypothesis"] = "  Synthetic  offset mechanism 0 "
                if attempt > 2:
                    assert history[-1]["feedback"] == f"Improve mechanism {attempt - 1}"
        if role == "novelty_checker" and not inputs["other_seeds"]:
            mechanism = inputs["idea"]["hypothesis"]
            if mechanism == "Synthetic offset mechanism 0":
                result.update(score=0, feedback="No distinction")
            elif mechanism != "Revised mechanism 11":
                result.update(seed_decision="Regenerate", feedback="Improve mechanism " + mechanism.split()[-1])
        return result

    controller.backend.responder = scripted
    try:
        assert controller.config.workflow.novelty_attempts is None
        assert controller.run()["outcome"] == "no_successful_idea"
        assert roles.count("initial_idea") == 1
        assert roles.count("additional_idea") == 16
        assert roles.count("novelty_checker") == 16
        assert not store.get("novelty/seed/0/1/novelty")
        assert verify_paper(store, controller.config)
        store.set("paper/rejected/seed/0/10", store.get("paper/rejected/seed/0/9"))
        with pytest.raises(IntegrityError, match="wrong seed rejection"):
            verify_paper(store, controller.config)
    finally:
        store.close()


@pytest.mark.parametrize("resource", ["calls", "tokens", "deadline"])
def test_seed_retries_keep_the_campaign_and_closing_budgets(tmp_path, resource):
    controller, store, roles = make(tmp_path)
    invoke = controller.backend.invoke
    closing = controller.closing_calls()
    estimate = controller.config.workflow.estimated_tokens_per_call
    controller.config.max_calls = closing + 14  # two limitation calls and six attempts
    controller.config.token_stop_threshold = (closing + 12) * estimate

    def scripted(role, inputs, schema):
        result = invoke(role, inputs, schema)
        if role in {"initial_idea", "additional_idea"}:
            result.payload["hypothesis"] += f" attempt {inputs['attempt']}"
        if role == "novelty_checker":
            n = roles.count(role)
            if n < 6:
                result.payload.update(score=0, feedback="No distinction")
            if n == 3 and resource == "tokens":
                result.usage["input_tokens"] = 12 * estimate
            if n == 3 and resource == "deadline":
                store.set("live_deadline", 0)
        return result

    controller.backend.invoke = scripted
    try:
        state = controller.run()
        assert state["outcome"] == "budget_exhausted"
        assert roles.count("novelty_checker") == (6 if resource == "calls" else 3)
        if resource == "calls":
            assert "seed/1/0/generate" in state["reason"]
            assert len(roles) == controller.config.max_calls - closing
        elif resource == "tokens":
            assert "reserved closing work" in state["reason"]
        else:
            assert "wall-clock" in state["reason"]
        assert "baseline_coder" not in roles and "implement" not in roles
    finally:
        store.close()


def test_engineering_exhaustion_is_bad_and_evolver_gets_bounded_logs(tmp_path, monkeypatch):
    controller, store, roles = make(tmp_path, reject=True)
    respond = controller.backend.responder
    feedback = controller.feedback

    def with_logs(result):
        return {**feedback(result), "execution_logs": ["x" * 5000 + result.id]}

    def scripted(role, inputs):
        if role == "subset_engineer":
            offset = 0.4 if roles.count("subset_critic") == 1 else 0.3
            return {**with_offset(inputs["candidate"], offset).model_dump(),
                    "revised_hypothesis": f"Reduce offset to {offset} to lower error"}
        result = respond(role, inputs)
        if role == "subset_critic" and roles.count("subset_critic") <= 3:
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
            assert input_characters(inputs) <= controller.config.max_prompt_chars
            assert all(v["execution_logs"] == ["x" * 5000 + v["trial_id"]] for v in logs)
        return result

    monkeypatch.setattr(controller, "feedback", with_logs)
    controller.backend.responder = scripted
    try:
        assert controller.run()["outcome"] == "no_successful_idea"
        assert roles.count("evolve") == 4
        assert "full_set_coder" not in roles
    finally:
        store.close()


def test_scaling_patch_cannot_touch_files_outside_declared_scaling_paths(tmp_path):
    controller, store, roles = make(tmp_path, reject=True)
    controller.backend.handoff = "scaling"
    respond = controller.backend.responder

    def scripted(role, inputs):
        result = respond(role, inputs)
        if role == "subset_critic" and roles.count("subset_critic") == 1:
            result["decision"] = "Good"
        if role == "full_set_coder":
            assert inputs["scaling_paths"] == []
            result.pop("revised_idea", None)
        return result

    controller.backend.responder = scripted
    try:
        state = controller.run()
        assert state["outcome"] == "invalid_agent_output", state
        assert "Scaling edits exceed task-declared scaling paths" in state["reason"]
        assert not store.get("full-handoff/search/0/0/full-handoff")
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
    store.set("live_backend", {"synthetic": True})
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
        assert not {"initial_idea", "additional_idea", "baseline_coder"} & set(roles)
        assert not any(row["kind"] == "experiment" for row in controller.budget.summary())
    finally:
        store.close()


def test_failed_paper_baseline_stops_before_any_repair_or_search(tmp_path, monkeypatch):
    from test_research_baseline_repairs import FailingReferenceTransport, change_reference

    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    controller, store, roles = make(tmp_path)
    controller.runner.raw_executor.scientific = FailingReferenceTransport()
    respond = controller.backend.responder

    def broken_baseline(role, inputs):
        value = respond(role, inputs)
        if role == "baseline_coder":
            return change_reference(value, broken=True).model_dump()
        if role == "baseline_engineer":
            return change_reference(value, broken=False).model_dump()
        return value

    controller.backend.responder = broken_baseline
    try:
        state = controller.run()
        assert state["outcome"] == "baseline_failed"
        assert not {"baseline_engineer", "implement", "subset_critic", "full_set_coder"} & set(roles)
        failed = store.json(store.get("baseline-attempt/baseline/subset"))
        assert failed["status"] == "execution_failed" and failed["value"] is None
        operations = controller.budget.summary()
        assert [r["key"] for r in operations if r["kind"] == "experiment"] == [
            "experiment/baseline/subset"
        ]
        assert controller.run() == state
        assert controller.budget.summary() == operations
    finally:
        store.close()


def test_paper_manifest_does_not_allow_extended_search_or_meta_budgets(tmp_path):
    controller, store, _ = make(tmp_path)
    try:
        frozen = controller.config.model_dump()
        assert frozen["engineering_retries"] == 2 and frozen["meta_refinements"] == 1
        for field, value in (
            ("engineering_retries", 1), ("engineering_retries", 20),
            ("meta_refinements", 0), ("meta_refinements", 2), ("mode", "research_until_accept"),
        ):
            with pytest.raises(ValidationError):
                LiveSpec.model_validate({**frozen, field: value})
    finally:
        store.close()
