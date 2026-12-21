"""Exercise paper-stage boundaries with scripted agents and local observations."""

from copy import deepcopy

from pydantic import ValidationError
import pytest

from scientisttwo.backends import structured_schema
from scientisttwo.live.parent_audit import audit_parent_edits
from scientisttwo.research import audit, paper_tools
from scientisttwo.research.contracts import (
    FullSetEngineering,
    PaperFullSetHandoff,
    PaperMethodChange,
    PaperScalingHandoff,
    ResultComparison,
    UnscoredHypothesis,
)
from scientisttwo.research.paper import AblationFinding
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError
from test_scientisttwo_v1 import make


@pytest.fixture
def paper(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    controller, store, roles = make(tmp_path)
    try:
        yield controller, store, roles
    finally:
        store.close()


@pytest.mark.parametrize("comment", [False, True])
def test_seed_must_change_the_executed_baseline(paper, comment):
    controller, store, _ = paper
    respond = controller.backend.responder

    def unchanged(role, inputs):
        if role == "implement":
            source = deepcopy(inputs["baseline"])
            source["description"] = "New method"
            if comment:
                source["files"][0]["content"] += "\n# no executable change\n"
            return source
        return respond(role, inputs)

    controller.backend.responder = unchanged
    state = controller.run()
    assert state["outcome"] == "invalid_agent_output", state
    assert "Implement the seed against the reproduced baseline" in state["reason"]
    assert not store.get("request/search/0/0/subset/0/rules")
    assert not controller.trials


def test_screening_handoff_evolution_and_full_set_refinement(paper):
    controller, store, roles = paper
    respond = controller.backend.responder
    rejected = "search/0/0/subset/0"
    request_problem = controller.experiment_problem()
    reason = "Reduce the offset after the component test"
    compared = []

    def inspect(role, inputs):
        value = respond(role, inputs)
        if role == "paper_rules" and inputs["result"]["id"] == rejected:
            value.update(supported=False, reason="Changed data split")
        if role == "evolve":
            assert rejected not in inputs["reference_contract"]["evidence_ids"]
            assert rejected not in [t["id"] for t in inputs["attempts"]]
            assert rejected not in [t["trial_id"] for t in inputs["diagnostics"]]
            assert rejected not in [t["id"] for t in inputs["evidence_package"]["observations"]]
            (discard,) = inputs["discarded_for_rule_violations"]
            assert discard["violation"]["reason"] == "Changed data split"
            assert set(discard) == {"title", "violation"}
        if role in {
            "implement",
            "full_set_coder",
            "full_set_engineer",
            "result_comparison",
            "selection_review",
            "ablation_planner",
            "paper_attribution",
            "subset_critic",
            "full_set_critic",
        }:
            assert inputs["problem"] == request_problem
        if role == "full_set_coder":
            assert inputs["idea"] == controller.trials[-1]["idea"]
            assert inputs["subset_critique"]["decision"] == "Good"
            assert inputs["reference_contract"]["evidence_ids"] == [inputs["subset_result"]["id"]]
        if role in {"selection_review", "ablation_planner", "paper_attribution"}:
            assert inputs["reproduced_baseline"] == controller.baselines["subset"].model_dump()
        if role == "selection_review":
            value["selected_id"] = inputs["eligible_ids"][0]
        if role == "paper_attribution":
            (measured,) = inputs["measured_controls"].values()
            assert measured["removal_loss_by_metric"] == {"mse": measured["removal_loss"]}
            assert measured["removal_loss"] > 0
            if roles.count(role) == 1:
                value.update(decision="Refine", reason=reason)
            else:
                value.update(decision="Reject", supporting_control_ids=[])
        if role == "full_set_engineer":
            assert inputs["feedback"]["critique"]["reason"] == reason
            control, = inputs["feedback"]["evidence"]
            assert control["id"].endswith("/control")
            assert [row["id"] for row in inputs["evidence_package"]["observations"]] == [
                inputs["incumbent"]["id"], control["id"]
            ]
            assert inputs["incumbent"]["id"] in inputs["reference_contract"]["evidence_ids"]
            assert value["idea"]["novelty_score"] is None
            compared.append(inputs["incumbent"]["result"])
        if role == "result_comparison":
            assert inputs["stage_contract"]["promotion"]["authorizes"] == "adopt_revision_and_repeat_ablation"
            assert inputs["feedback"]["critique"]["reason"] == reason
            assert inputs["incumbent_result"] == compared[0]
            assert inputs["comparison"]["improved"]
            compared.append(inputs["evidence"]["observation"])
        return value

    controller.backend.responder = inspect
    state = controller.run()
    assert state["outcome"] == "unsupported_contribution", state
    assert len(compared) == 2 and compared[-1] == controller.best["result"]
    assert roles.count("full_set_engineer") == roles.count("result_comparison") == 1
    assert "refine" not in roles
    assert roles.count("ablation_planner") == 2
    assert "paper_query" not in roles and roles.count("novelty_checker") == 6
    report = verify_paper(store, controller.config)[0]
    assert report["full_good"] == 4 and report["full_set_refinements"] == 1
    key = "method/0/ablation/0/revision"
    for cycle, reference in enumerate(compared):
        stage = f"method/0/ablation/{cycle}"
        request = store.json(store.get(f"request/{stage}/critique"))["inputs"]
        assert request["candidate"]["result"] == reference
        assert request["evidence_package"]["matched_controls"][0]["matched_id"] == reference["id"]
        assert not store.get(f"request/{stage}/matched/rules")
    assert store.json(store.get(f"research-admission/{key}/planning"))["required_model_calls"] == 3
    assert any(
        row["parent_edit"] == key + "/full_set_engineer" and row["executed_child"] == "recorded"
        for row in audit_parent_edits(store, controller.adapter)
    )
    trial = store.cached("live-trial/" + key, {"key": key})
    original = store.put_json(trial)
    trial["idea"]["hypothesis"] = "Different from the submitted revision"
    store.db.execute(
        "UPDATE calls SET output_ref=? WHERE key=?", (store.put_json(trial), "live-trial/" + key)
    )
    with pytest.raises(IntegrityError, match="full-set engineering handoff changed"):
        verify_paper(store, controller.config)
    store.db.execute("UPDATE calls SET output_ref=? WHERE key=?", (original, "live-trial/" + key))
    store.set("novelty/evolve/1/novelty", store.get("novelty/seed/0/0/novelty"))
    with pytest.raises(IntegrityError, match="unexpected novelty assessment"):
        verify_paper(store, controller.config)


def test_full_coder_cannot_submit_a_new_hypothesis_even_with_a_valid_legacy_reply(paper):
    controller, store, _ = paper
    respond = controller.backend.responder

    def scientific(role, inputs):
        if role == "full_set_coder":
            assert "ScientificChange" not in inputs["instruction"]
            controller.backend.handoff = "scientific"
        value = respond(role, inputs)
        if role == "full_set_coder":
            assert PaperFullSetHandoff.model_validate(value).action == "ScientificChange"
            with pytest.raises(ValidationError):
                PaperScalingHandoff.model_validate(value)
        return value

    controller.backend.responder = scientific
    state = controller.run()
    assert state["status"] == "blocked", state
    assert controller.trials[-1]["id"] == "search/0/0/subset/0"
    assert not store.get("full-handoff/search/0/0/full-handoff")
    assert not any("/rescreen" in row["key"] for row in controller.budget.summary())


def test_full_coder_schema_and_tool_expose_only_scaling_actions():
    schema = structured_schema(PaperScalingHandoff.model_json_schema())
    fields = schema["properties"]
    assert set(fields["action"]["enum"]) == {"ReuseSnapshot", "ScalingPatch"}
    assert "revised_idea" not in fields
    stage = next(t for t in paper_tools.catalog(schema) if t["name"] == "stage_artifact")
    assert "revised_idea" not in stage["description"]
    with pytest.raises(ValidationError):
        PaperScalingHandoff(action="ReuseSnapshot", reason="Reuse", revised_idea=None)
    with pytest.raises(ValidationError):
        PaperScalingHandoff(action="ScalingPatch", reason="No edits supplied")


def test_replay_accepts_historical_unscored_scientific_handoff(tmp_path, monkeypatch):
    from scientisttwo.research import stages
    from test_research_workflow import campaign

    # Generate a historical-shaped receipt in the pilot, which still supports
    # scientific changes and the corresponding subset rescreen.
    controller, store, _, agents, _ = campaign(tmp_path, handoff="scientific")
    monkeypatch.setattr(stages, "FullSetHandoff", PaperFullSetHandoff)
    respond = agents.responder

    def legacy(role, inputs):
        reply = respond(role, inputs)
        if role == "full_set_coder":
            reply["revised_idea"].update(novelty_score=None, novelty_scope="not_assessed")
        return reply

    agents.responder = legacy
    try:
        state = controller.run()
        assert state["status"] == "complete", state
        replay = audit._ReplayStore(tmp_path / "legacy-replay", store)
        try:
            checks = audit._handoffs(store, replay, controller.adapter)
            assert checks and all(row["action"] == "ScientificChange" for row in checks)
        finally:
            replay.close()
    finally:
        store.close()


@pytest.mark.parametrize("unrelated", [False, True])
def test_full_repairs_can_edit_only_evolved_and_adapted_files(paper, tmp_path, monkeypatch, unrelated):
    controller, store, _ = paper
    context = controller.adapter.context
    monkeypatch.setattr(controller.adapter, "context", lambda: {
        **context(), "scaling_paths": ["train.py"],
        "editable_files": ["custom.py", "train.py", "unrelated.py"],
    })
    respond = controller.backend.responder
    prefix = "search/1/1"
    seen = []

    def scripted(role, inputs):
        if role == "full_set_engineer":
            parent = inputs["parent"]
            assert inputs["change_plan"]["changed_files"] == ["custom.py", "train.py"]
            files = {item["path"]: item["content"] for item in parent["files"]}
            assert inputs["feedback"]["observation"]["id"] == f"{prefix}/full/{len(seen)}"
            if not seen:
                assert "BATCH = 16" in files["train.py"]
                assert inputs["idea"]["hypothesis"] == "Reduce offset"
                path, before, after = "train.py", "BATCH = 16", "BATCH = 8"
                if unrelated:
                    assert "unrelated.py" in parent["new_files"]
                    path, before = "unrelated.py", None
            else:
                assert "BATCH = 8" in files["train.py"]
                path, before, after = "custom.py", "OFFSET = 0.25", "OFFSET = 0.125"
            seen.append(path)
            return {
                "parent_source_ref": parent["parent_source_ref"],
                "edits": [{"path": path, "before": before, "after": after, "reason": "Tune"}],
                "description": "Tune the full-set candidate",
                "revised_hypothesis": f"Expect lower error with {after}",
            }
        value = respond(role, inputs)
        if role == "full_set_coder" and inputs["subset_result"]["id"] == prefix + "/subset/0":
            parent = inputs["parent"]
            text = next(f["content"] for f in parent["files"] if f["path"] == "train.py")
            return {
                "action": "ScalingPatch",
                "reason": "Adapt batch size for the full set",
                "change_plan": {"changed_files": ["train.py"], "reason": "Batch size"},
                "patch": {
                    "parent_source_ref": parent["parent_source_ref"],
                    "edits": [{"path": "train.py", "before": text, "after": text + "\nBATCH = 16\n",
                               "reason": "Adjust batch size"}],
                    "description": "Full-set adaptation",
                },
            }
        if role == "full_set_critic" and inputs["evidence"]["observation"]["id"] in {
            prefix + "/full/0", prefix + "/full/1",
        }:
            value.update(decision="Engineer", reason="Tune the full-set implementation")
        if role == "paper_attribution":
            value.update(decision="Reject", supporting_control_ids=[])
        return value

    controller.backend.responder = scripted
    state = controller.run()
    if unrelated:
        assert state["outcome"] == "invalid_agent_output", state
        assert "Repair exceeds the prior declared file scope" in state["reason"]
        assert not store.get("request/" + prefix + "/full/1/critic")
        return
    assert state["outcome"] == "unsupported_contribution", state
    assert seen == ["train.py", "custom.py"]
    assert store.get("paper/successes")[-1] == prefix + "/full/2"
    assert not any("/rescreen" in row["key"] for row in controller.budget.summary())
    assert verify_paper(store, controller.config)[0]["full_good"] == 4
    replay = audit._ReplayStore(tmp_path / "handoff", store)
    try:
        actions = {item["action"] for item in audit._handoffs(store, replay, controller.adapter)}
        assert actions == {"ScalingPatch", "ReuseSnapshot"}
    finally:
        replay.close()
    repairs = [item for item in audit_parent_edits(store, controller.adapter)
               if item["parent_edit"].startswith(prefix + "/full/")]
    assert [r["changed_paths"] for r in repairs] == [["train.py"], ["custom.py"]]
    proof = store.json(repairs[0]["proof_ref"])
    proof["change_plan"]["changed_files"].append("unapproved.py")
    store.db.execute("UPDATE calls SET output_ref=? WHERE key=?",
                     (store.put_json(proof), "parent-edit/" + repairs[0]["parent_edit"]))
    with pytest.raises(IntegrityError, match="approved file scope"):
        verify_paper(store, controller.config)


def test_unscored_schema_does_not_accept_self_assigned_scores():
    from scientisttwo.research.contracts import PaperAblationDesigns

    for schema in (
        UnscoredHypothesis,
        PaperFullSetHandoff,
        PaperMethodChange,
        FullSetEngineering,
        PaperAblationDesigns,
        AblationFinding,
    ):
        assert structured_schema(schema.model_json_schema())["additionalProperties"] is False
    with pytest.raises(ValidationError):
        UnscoredHypothesis(title="Example", hypothesis="Test", source_ids=["task"], novelty_score=0)
    with pytest.raises(ValidationError):
        ResultComparison(decision="Engineer", reason="Request another repair")


@pytest.mark.parametrize("fault", ["forbidden_file", "stale_evidence", "comment_only", "unchanged_idea"])
def test_invalid_full_set_engineering_never_runs(paper, fault):
    controller, store, roles = paper
    respond = controller.backend.responder

    def invalid(role, inputs):
        reply = respond(role, inputs)
        if role == "selection_review":
            reply["selected_id"] = inputs["eligible_ids"][0]
        if role == "paper_attribution":
            reply["decision"] = "Refine"
        if role == "full_set_engineer":
            if fault == "forbidden_file":
                reply["change_plan"]["changed_files"] = ["protected.py"]
            elif fault == "stale_evidence":
                reply["idea"]["evidence_ids"] = ["final/0"]
            elif fault == "unchanged_idea":
                reply["idea"]["hypothesis"] = inputs["incumbent"]["idea"]["hypothesis"]
            else:
                edit = reply["patch"]["edits"][0]
                edit["after"] = edit["before"] + "\n# Documentation only\n"
        return reply

    controller.backend.responder = invalid
    state = controller.run()
    assert state["outcome"] == "invalid_agent_output", state
    assert "full_set_engineer" in state["reason"]
    assert "result_comparison" not in roles
    assert not store.db.execute(
        "SELECT 1 FROM calls WHERE key = 'development/method/0/ablation/0/revision'"
    ).fetchone()


def test_every_selected_ablation_runs_and_only_specification_violations_are_discarded(paper):
    controller, store, roles = paper
    respond = controller.backend.responder
    checks = []

    def mixed(role, inputs):
        value = respond(role, inputs)
        if role == "ablation_planner":
            first = value["plans"][0]
            value["plans"] = [{**deepcopy(first), "id": f"p{i}"} for i in range(5)]
            value["plans"][0]["design_review"]["decision"] = "Reject"
            value["plans"][1]["design_review"]["confounds"] = ["Extra training"]
            del value["plans"][4]["design_review"]
        if role == "paper_rules" and inputs["purpose"] == "ablation":
            design = inputs["ablation"]
            assert "design_review" not in design["plan"]
            assert "control_review_instructions" not in inputs
            assert "task compliance only" in inputs["instruction"]
            assert [f["path"] for f in design["reference_files"]] == ["custom.py"]
            assert design["source_changes"] == ["custom.py"]
            files = paper_tools._documents(inputs)
            assert files["@reference/custom.py"] != files["custom.py"]
            identifier = design["plan"]["id"]
            checks.append(identifier)
            if identifier == "p2":
                value["control_review"]["decision"] = "Reject"
            if identifier == "p3":
                value["control_review"]["decision"] = "DiagnosticOnly"
                value.update(supported=False, reason="Synthetic task violation")
            if identifier == "p4":
                del value["control_review"]
        if role == "paper_attribution":
            assert "isolation_policy" in inputs
            expected = [f"method/0/ablation/0/{i}/control" for i in (0, 1, 2, 4)]
            assert list(inputs["eligible_controls"]) == expected
            assert [o["id"] for o in inputs["observations"]] == expected
            assert all(c["attribution_restriction"]["isolated_component"] == "pending_critic"
                       for c in inputs["evidence_package"]["matched_controls"])
            value.update(decision="Reject", reason="Generic training changes", supporting_control_ids=[])
        return value

    controller.backend.responder = mixed
    state = controller.run()
    assert state["outcome"] == "unsupported_contribution", state
    assert checks == ["p0", "p1", "p2", "p3", "p4"]
    assert roles.count("baseline_coder") == roles.count("ablation_planner") == 1
    assert "baseline_plan" not in roles and "control_reviewer" not in roles
    assert not store.get("request/baseline/plan")
    assert (
        store.json(store.get("baseline_provenance"))["plan_origin"] == "controller_frozen_protocol"
    )
    assert roles.count("ablation_coder") == 5 and roles.count("paper_attribution") == 1
    assert not store.get("request/method/0/ablation/0/1/design-review")
    for i in range(5):
        key = f"ablation-design/method/0/ablation/0/{i}"
        design = store.json(store.get(key))
        assert "review" not in design and design["specification_passed"] is (i != 3)
    assert verify_paper(store, controller.config)
    store.set(key, store.put_json(dict(design, specification_passed=False)))
    with pytest.raises(IntegrityError, match="selected ablation differs"):
        verify_paper(store, controller.config)


def test_engineer_updates_hypothesis_with_code_through_both_phases_and_evolution(paper):
    from test_research_workflow import MARKER, with_offset

    controller, store, _ = paper
    respond = controller.backend.responder
    repairs = {
        "search/0/0/subset/0": 0.4,
        "search/0/0/full/0": 0.375,
        "search/1/1/subset/0": 0.2,
        "search/1/1/full/0": 0.125,
    }
    seed_subset = "Predict lower error at offset 0.4"
    seed_full = "Predict lower error at offset 0.375"
    evolved_full = "Predict lower error at offset 0.125"
    seen = []

    def adjust(role, inputs):
        if role in {"subset_engineer", "full_set_engineer"}:
            key = inputs["feedback"]["observation"]["id"]
            if "/full/" in key:
                assert role == "full_set_engineer" and "parent" in inputs
                assert "published SOTA" in inputs["instruction"] and "ablation" not in inputs["instruction"]
            else:
                assert role == "subset_engineer" and "subset baseline" in inputs["instruction"]
            offset = repairs[key]
            assert inputs["critique"]["reason"] == f"Try offset {offset}"
            if key == "search/0/0/full/0":
                assert inputs["idea"]["hypothesis"] == seed_subset
            if "parent" in inputs:
                parent = inputs["parent"]
                source = next(f["content"] for f in parent["files"] if f["path"] == "custom.py")
                before = next(line for line in source.splitlines() if line.startswith(MARKER))
                value = {
                    "parent_source_ref": parent["parent_source_ref"],
                    "edits": [
                        {
                            "path": "custom.py",
                            "before": before,
                            "after": f"{MARKER}{offset}",
                            "reason": "Tune offset",
                        },
                    ],
                    "description": "Synthetic repair",
                }
            else:
                value = with_offset(inputs["candidate"], offset).model_dump()
            seen.append(key)
            return {**value, "revised_hypothesis": f"Predict lower error at offset {offset}"}
        value = respond(role, inputs)
        if role in {"subset_critic", "full_set_critic"}:
            key = inputs["evidence"]["observation"]["id"]
            if "/full/" in key:
                assert role == "full_set_critic" and "published original SOTA" in inputs["instruction"]
            else:
                assert role == "subset_critic" and "reproduced subset baseline" in inputs["instruction"]
            if key in repairs:
                value.update(decision="Engineer", reason=f"Try offset {repairs[key]}")
            elif key.endswith("/1") and key[:-1] + "0" in repairs:
                offset = repairs[key[:-1] + "0"]
                assert inputs["idea"]["hypothesis"] == f"Predict lower error at offset {offset}"
                assert any(f"OFFSET = {offset}" in f["content"] for f in inputs["candidate"]["files"])
        if role == "full_set_coder" and inputs["subset_result"]["id"] == "search/0/0/subset/1":
            assert inputs["idea"]["hypothesis"] == seed_subset
            assert any("OFFSET = 0.4" in f["content"] for f in inputs["parent"]["files"])
        if role == "evolve":
            assert any(t["idea"]["hypothesis"] == seed_full for t in inputs["attempts"])
        if role == "selection_review":
            assert inputs["candidates"][0]["idea"]["hypothesis"] == seed_full
            assert inputs["candidates"][-1]["idea"]["hypothesis"] == evolved_full
        if role == "ablation_planner":
            assert inputs["incumbent"]["idea"]["hypothesis"] == evolved_full
        if role == "paper_attribution":
            value.update(decision="Reject", supporting_control_ids=[])
        return value

    controller.backend.responder = adjust
    state = controller.run()
    assert state["outcome"] == "unsupported_contribution", state
    assert seen == list(repairs)
    assert controller.trials[0]["idea"]["novelty_score"] == 5
    assert controller.trials[1]["idea"]["novelty_score"] is None
    assert controller.trials[2]["parents"] == ["search/0/0/subset/0", "search/0/0/subset/1"]
    assert controller.best["idea"]["hypothesis"] == evolved_full
    assert verify_paper(store, controller.config)[0]["full_good"] == 4
    patched = {
        check["parent_edit"] for check in audit_parent_edits(store, controller.adapter)
        if check["parent_edit"].endswith("/repair")
    }
    assert patched == {key + "/repair" for key in repairs if key != "search/0/0/subset/0"}
    extra = "live-agent/search/0/0/subset/0/repair/output-correction/1"
    store.cache(extra, {}, {})
    with pytest.raises(IntegrityError, match="one repair per Engineer"):
        verify_paper(store, controller.config)
    store.db.execute("DELETE FROM calls WHERE key=?", (extra,))
    key = "search/0/0/subset/1"
    trial = store.cached("live-trial/" + key, {"key": key})
    trial["idea"]["hypothesis"] = "Stale hypothesis"
    store.db.execute(
        "UPDATE calls SET output_ref=? WHERE key=?", (store.put_json(trial), "live-trial/" + key)
    )
    with pytest.raises(IntegrityError, match="engineering handoff changed"):
        verify_paper(store, controller.config)


def test_rejected_search_repair_gets_no_extra_turn_for_the_same_critique(paper):
    from test_research_workflow import with_offset

    controller, store, _ = paper
    controller.config.agent_output_retries = 1
    respond = controller.backend.responder
    seen = []

    def invalid(role, inputs):
        if role == "subset_critic":
            return {"decision": "Engineer", "reason": "Tune offset"}
        if role == "subset_engineer":
            seen.append(inputs["feedback"]["observation"]["id"])
            return {**with_offset(inputs["candidate"], 0.4).model_dump(),
                    "revised_hypothesis": inputs["idea"]["hypothesis"]}
        return respond(role, inputs)

    controller.backend.responder = invalid
    state = controller.run()
    assert state["outcome"] == "invalid_agent_output" and "Revise the hypothesis" in state["reason"]
    assert seen == ["search/0/0/subset/0"]
    key = "search/0/0/subset/0/repair"
    assert store.json(store.get("agent-output/" + key))["maximum_corrections"] == 0
    assert not store.get("request/" + key + "/output-correction/1")
    assert not store.get("request/search/0/0/subset/1/critic")


def test_general_search_retains_generic_critic_and_engineer(tmp_path):
    from test_research_workflow import campaign, with_offset

    controller, store, _, agents, _ = campaign(tmp_path)
    respond = agents.responder
    seen = []

    def repair(role, inputs):
        if role == "critic":
            seen.append((role, inputs["stage_contract"]["current_phase"]))
            if len(seen) == 1:
                return {"decision": "Engineer", "reason": "Tune offset"}
        if role == "engineer":
            seen.append((role, inputs["feedback"]["observation"]["phase"]))
            return with_offset(inputs["candidate"], 0.4).model_dump()
        return respond(role, inputs)

    agents.responder = repair
    try:
        assert controller.run()["outcome"] == "development_improvement"
        assert seen[:4] == [
            ("critic", "subset"), ("engineer", "subset"), ("critic", "subset"), ("critic", "full")
        ]
    finally:
        store.close()
