"""Offline controller regressions for paper compliance, replay and attribution."""

import pytest

from scientisttwo.live.models import Candidate, Observation
from scientisttwo.live.source_tree import candidate_snapshot, freeze_source_tree
from scientisttwo.research.paper import Finding, ablation_reference, executed_proposal
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError, canonical, digest
from test_scientisttwo_v1 import make


@pytest.fixture
def paper(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, roles = make(tmp_path)
    try:
        yield controller, store, roles
    finally:
        store.close()


@pytest.mark.parametrize("supported", [False, True])
def test_rejected_measurements_stay_out_of_paper_and_history_is_replayed(paper, supported):
    controller, store, _ = paper
    scripted = controller.backend.responder
    rejected = {"search/0/0/subset/0", "method/0/ablation/0/0/control"}

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "ablation_planner":
            value["plans"].append({**value["plans"][0], "id": "second"})
        if role == "paper_rules" and inputs["result"]["id"] in rejected:
            value.update(supported=supported, reason="Synthetic task violation",
                         corrections=["Restore the protocol."] if supported else [])
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    proof = store.json(store.get("paper/current_integrity"))
    ledger = store.json(proof["ledger_ref"])
    for obs_id in rejected:
        decision = store.json(store.get("paper/rules/" + obs_id))["decision"]
        assert decision["supported"] is supported
        assert decision["corrections"] == (["Restore the protocol."] if supported else [])
        assert obs_id not in ledger["observations"]
        assert obs_id not in proof["observed"]
    assert any(t["id"] in rejected for t in controller.trials)
    measured = {k for k, v in ledger["observations"].items() if v["status"] == "success"}
    assert {"baseline/subset", "search/0/1/subset/0"} <= measured
    assert "baseline/full" not in measured
    assert measured == proof["screens"].keys() == proof["observed"].keys()
    assert verify_paper(store, controller.config)
    del proof["observed"]["search/0/1/subset/0"]
    store.set("paper/current_integrity", store.put_json(proof))
    with pytest.raises(IntegrityError, match="incomplete measurement"):
        verify_paper(store, controller.config)


def test_ablation_reuses_exact_selected_execution_without_another_run_or_screen(paper, monkeypatch):
    controller, store, _ = paper
    execute = controller.runner.execute
    screen = controller.paper_screen
    calls, reviews = [], []

    def run(key, *args, **kwargs):
        calls.append(key)
        return execute(key, *args, **kwargs)

    def inspect(key, *args, **kwargs):
        reviews.append(key)
        return screen(key, *args, **kwargs)

    monkeypatch.setattr(controller.runner, "execute", run)
    monkeypatch.setattr(controller, "paper_screen", inspect)
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    best = store.get("paper/result")["best"]
    stage = "method/0/ablation/0"
    control = stage + "/0/control"
    for observed in (calls, reviews):
        assert observed.count(best["id"]) == 1
        assert [oid for oid in observed if oid.startswith(stage + "/")] == [control]
    admission = store.json(store.get("research-admission/" + stage + "/planning"))
    assert admission["required_experiments"] == 0
    assert admission["required_model_calls"] == 1
    execution = store.json(store.get("research-admission/" + stage + "/execution"))
    assert execution["required_experiments"] == 1
    assert execution["required_model_calls"] == 3
    proof = store.json(store.get("paper/current_integrity"))
    ledger = store.json(proof["ledger_ref"])
    entry, = ledger["control_context"]
    assert entry["matched_id"] == best["id"] and entry["control_id"] == control
    assert entry["matched_source_tree_ref"] == best["result"]["source_tree_ref"]
    assert entry["exact_protocol_match"] and stage + "/matched" not in ledger["observations"]
    record = store.json(entry["control_record_ref"])
    assert record["matched"] == best["result"]
    assert record["shared_matched_execution"] == best["id"]
    assert verify_paper(store, controller.config)

    # A coincidentally equal score, command or implementation cannot substitute
    # for the selected full-set execution, even if it belongs to another trial.
    for field in ("id", "source_tree_ref", "protocol_hash"):
        changed = {**best, "result": {**best["result"], field: "0" * 64}}
        with pytest.raises(IntegrityError, match="full-set incumbent"):
            ablation_reference(store, controller.config, changed)
    record["shared_matched_execution"] = control
    store.db.execute("UPDATE calls SET output_ref=? WHERE key=?",
                     (store.put_json(record), "control/" + stage + "/0"))
    with pytest.raises(IntegrityError, match="selected full-set execution"):
        verify_paper(store, controller.config)


def test_one_ablation_fits_without_reserving_six_before_planning(paper):
    controller, store, roles = paper
    controller.config.max_calls = 130
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("ablation_planner") == roles.count("ablation_coder") == 1
    assert roles.count("paper_attribution") == 1 and len(roles) <= 130
    assert verify_paper(store, controller.config)


def test_planner_can_exceed_recommendation_and_reserves_every_selected_plan(paper):
    from scientisttwo.research.contracts import PaperAblationDesigns
    from pydantic import ValidationError

    controller, store, roles = paper
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "ablation_planner":
            assert "max_plans" not in inputs and inputs["recommended_plans"] == 6
            assert "5–6" in inputs["plan_count_policy"]
            plan, = value["plans"]
            value["plans"] = [dict(plan, id=f"component-{i}", component=f"Offset {i}") for i in range(8)]
            value["plans"][3]["design_review"] = {"decision": "Reject", "reason": "Inapplicable"}
            with pytest.raises(ValidationError):
                PaperAblationDesigns.model_validate(value)  # historical campaign schema
        if role == "ablation_coder":
            edit = value["edits"][0]
            edit["after"] = edit["after"].replace("OFFSET = 0.9", f"OFFSET = 0.8{roles.count(role)}")
        if role == "paper_attribution":
            assert len(inputs["measured_controls"]) == len(inputs["eligible_controls"]) == 8
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    stage = "method/0/ablation/0"
    assert roles.count("ablation_coder") == 8 and store.get(f"request/{stage}/3/code")
    key = f"research-admission/{stage}/execution"
    block = store.json(store.get(key))
    assert block["required_experiments"] == 8 and block["required_model_calls"] == 17
    assert verify_paper(store, controller.config)
    from scientisttwo.research.paper_audit import _verify_ablation_reference
    incumbent = store.get("paper/result")["best"]["id"]
    original = store.get("paper/protocol")
    store.set("paper/protocol", store.put_json(dict(store.json(original), execution="agent_tool")))
    with pytest.raises(IntegrityError, match="ablation admission"):
        _verify_ablation_reference(store, controller.config, stage, incumbent)
    store.set(key, store.put_json(dict(block, required_model_calls=25)))
    controls, _ = _verify_ablation_reference(store, controller.config, stage, incumbent)
    assert len(controls) == 8
    store.set("paper/protocol", original)
    store.set(key, store.put_json(dict(block, required_experiments=6)))
    with pytest.raises(IntegrityError, match="ablation admission"):
        verify_paper(store, controller.config)


@pytest.mark.parametrize("flat", [True, False])
def test_nonpositive_removal_can_trigger_one_refinement_but_never_supports_it(paper, flat):
    controller, store, roles = paper
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "selection_review":
            # Select a valid seed so the full-development engineer can improve it.
            value["selected_id"] = inputs["eligible_ids"][0]
        if role == "ablation_coder":
            # MSE is unchanged by a sign flip. A zero offset strictly improves it.
            edit = value["edits"][0]
            delta = "-0.5" if roles.count(role) == 1 and flat else "0.0"
            edit["after"] = edit["after"].replace("OFFSET = 0.9", "OFFSET = " + delta)
        if role == "paper_attribution":
            assert not inputs["eligible_controls"]
            measured = next(iter(inputs["measured_controls"].values()))
            if roles.count(role) == 1 and flat:
                assert measured["removal_loss"] == pytest.approx(0)
            else:
                assert measured["removal_loss"] < 0
            value.update(decision="Refine", reason="Remove redundant offset")
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert store.get("paper/descriptive/method/0")["reason"] == "refinement_limit"
    assert verify_paper(store, controller.config)[0]["attribution_scope"] == "descriptive_only"
    assert roles.count("full_set_engineer") == roles.count("result_comparison") == 1
    assert "refine" not in roles
    assert roles.count("ablation_planner") == roles.count("paper_attribution") == 2
    assert store.get("research_manuscript") and not store.get("live_frozen")


def test_diagnostic_control_can_motivate_refinement_but_only_clean_recheck_supports_it(paper):
    controller, store, roles = paper
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "selection_review":
            value["selected_id"] = inputs["eligible_ids"][0]
        if role == "ablation_planner" and "paper_attribution" not in roles:
            value["plans"][0]["known_confounds"] = ["Extra compute"]
        if role == "paper_attribution" and roles.count(role) == 1:
            assert not inputs["eligible_controls"] and not inputs["measured_controls"]
            diagnostic, = inputs["diagnostic_controls"].values()
            assert diagnostic["confounds"] == ["Extra compute"]
            value.update(decision="Refine", reason="Hold compute fixed")
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("full_set_engineer") == roles.count("result_comparison") == 1
    assert roles.count("paper_attribution") == 2
    final = store.json(store.get("paper/current_attribution"))
    assert final["judgment"]["supporting_control_ids"] == ["method/0/ablation/1/0/control"]
    assert verify_paper(store, controller.config)
    key = "paper/attribution/method/0/ablation/0"
    first = store.json(store.get(key))
    store.set(key, store.put_json(dict(first, diagnostic_controls={})))
    with pytest.raises(IntegrityError, match="diagnostic controls"):
        verify_paper(store, controller.config)


def test_diagnostic_control_cannot_support_a_contribution(paper):
    controller, store, roles = paper
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "ablation_planner":
            value["plans"][0]["known_confounds"] = ["Extra training"]
        if role == "paper_attribution":
            assert inputs["diagnostic_controls"] and not inputs["eligible_controls"]
            value.update(decision="Good", supporting_control_ids=list(inputs["diagnostic_controls"]))
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "invalid_agent_output", state
    assert "paper_attribution" in roles and "full_set_engineer" not in roles
    assert not store.get("paper/current_attribution") and not store.get("research_manuscript")


def test_invalid_ablation_cannot_trigger_refinement(paper):
    controller, _, roles = paper
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "paper_rules" and inputs["purpose"] == "ablation":
            value.update(supported=False, reason="Synthetic task violation")
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "unsupported_contribution", state
    assert not {"paper_attribution", "refine", "full_set_engineer", "result_comparison"} & set(roles)


def test_snapshot_screen_reads_editable_sources_and_replay_uses_the_overlay(
    paper, tmp_path, monkeypatch
):
    controller, store, _ = paper
    source = tmp_path / "frozen"
    source.mkdir()
    for name in ("train.py", "custom.py", "protected.py"):
        (source / name).write_text(f"# {name}\n")
    snapshot = freeze_source_tree(store, source, ["train.py", "custom.py"])
    proposal = Candidate(
        base_snapshot_ref=snapshot,
        files=[],
        command=["python", "train.py"],
        description="Empty overlay",
    )
    tree_ref = store.put_json(candidate_snapshot(store, proposal))
    key = "baseline/subset"
    store.cache(
        "materialization/development/" + key,
        {},
        {
            "proposal_ref": store.put_json(proposal),
            "source_tree_ref": tree_ref,
            "code_ref": tree_ref,
        },
    )
    protocol = {"phase": "subset", "seeds": [0]}
    result = Observation(
        id=key,
        phase="subset",
        status="success",
        code_ref=tree_ref,
        source_tree_ref=tree_ref,
        protocol_ref=store.put_json(protocol),
        protocol_hash=digest(canonical(protocol)),
        metric="mse",
        value=1,
        values=[1],
        prediction_refs=[store.put_json({"fixture": True})],
    )
    store.cache(
        "development/" + key,
        {"candidate": proposal.model_dump(), "protocol": result.protocol_hash},
        result,
    )

    def inspect(_key, role, inputs, _schema):
        assert role == "paper_rules" and not inputs["candidate"]["files"]
        assert {f["path"]: f["content"] for f in inputs["implementation"]["files"]} == {
            "train.py": "# train.py\n",
            "custom.py": "# custom.py\n",
        }
        return Finding(supported=True, reason="Synthetic check", corrections=[])

    monkeypatch.setattr(controller, "ask", inspect)
    assert executed_proposal(store, result) == proposal
    assert controller.paper_screen(key, proposal, result, "reproduction")


def test_ablation_execution_failure_is_incomplete_evidence(paper, monkeypatch):
    controller, store, roles = paper
    execute = controller.runner.execute

    def fail(key, *args, **kwargs):
        result = execute(key, *args, **kwargs)
        if key == "method/0/ablation/0/0/control":
            return result.model_copy(
                update={
                    "status": "execution_failed",
                    "value": None,
                    "values": [],
                    "metrics": {},
                    "metric_values": {},
                    "prediction_refs": [],
                }
            )
        return result

    monkeypatch.setattr(controller.runner, "execute", fail)
    state = controller.run()
    assert state["status"] == "blocked" and state["outcome"] == "paper_evidence_incomplete"
    assert "paper_attribution" not in roles and "paperorchestra_model" not in roles
    assert verify_paper(store, controller.config) == []


def test_matching_critic_and_record_cannot_forge_ablation_losses(paper, monkeypatch):
    from copy import deepcopy

    from scientisttwo.research import audit, paper_audit

    controller, store, _ = paper
    state = controller.run()
    assert state["outcome"] == "development_improvement"
    key = "method/0/ablation/0"
    record_key = "paper/attribution/" + key
    request, verdict = audit._agent(store, key + "/critique")
    read_agent = audit._agent
    monkeypatch.setattr(audit, "_agent", lambda s, k: (forged, verdict) if k == key + "/critique"
                        else read_agent(s, k))
    original = store.get(record_key)
    for field in ("removal_loss", "removal_loss_by_metric", "design", "candidate"):
        forged, record = deepcopy(request), store.json(original)
        if field == "candidate":
            forged["inputs"]["candidate"]["result"]["phase"] = "subset"
        else:
            for target in (forged["inputs"], record):
                for group in ("measured_controls", "eligible_controls"):
                    entry, = target[group].values()
                    if field == "design":
                        entry[field]["source_changes"] = []
                    elif field == "removal_loss":
                        entry[field] += 0.5
                    else:
                        entry[field]["mse"] += 0.5
        store.set(record_key, store.put_json(record))
        with pytest.raises(IntegrityError, match="ablation critique"):
            paper_audit._verify_full_set_refinements(store, controller.config, state["outcome"])


@pytest.mark.parametrize("case", ["isolated", "duplicate", "confounded", "none", "rejected", "flat"])
def test_isolation_repair_after_failed_refinement(paper, case, monkeypatch):
    controller, store, roles = paper
    scripted = controller.backend.responder
    stage = "method/0/ablation/0"
    original = stage + "/0/control"
    extra = stage + "/isolation/0/control"

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "selection_review":
            value["selected_id"] = inputs["eligible_ids"][0]
        if role == "ablation_planner":
            plan, = value["plans"]
            if "diagnostic_plans" not in inputs:
                plan["known_confounds"] = ["Extra training"]
            else:
                assert "observations" not in inputs and "eligible_controls" not in inputs
                prior, = inputs["diagnostic_plans"]
                plan.update(id="matched", addresses=prior["id"], isolation="Freeze training",
                            design_review=None, limitations=["Development only"])
                if case == "confounded":
                    plan["known_confounds"] = ["Unmatched cost"]
                return {"reason": "Test a single factor", "plans": [] if case == "none" else [plan]}
        if role == "ablation_coder" and roles.count(role) == 2 and case != "duplicate":
            edit = value["edits"][0]
            offset = "-0.5" if case == "flat" else "0.8"
            edit["after"] = edit["after"].replace("OFFSET = 0.9", "OFFSET = " + offset)
        if role == "result_comparison":
            value["decision"] = "Bad"
        if role == "paper_attribution":
            assert original in inputs["diagnostic_controls"]
            if roles.count(role) == 2:
                assert [row["id"] for row in inputs["observations"]] == [original, extra]
                assert set(inputs["eligible_controls"]) == ({extra} if case in {"isolated", "rejected"} else set())
            if not inputs["eligible_controls"]:
                value.update(decision="Refine", reason="Cannot isolate gain")
            elif case == "rejected":
                value.update(decision="Reject", supporting_control_ids=[])
        return value

    controller.backend.responder = respond
    # Reproduce an earlier checkpoint whose optional repair was already planned.
    refine = controller.refine

    def with_legacy_batch(*args):
        best, improved = refine(*args)
        if not store.get("request/" + stage + "/isolation/plans"):
            prior = store.json(store.get("paper/current_attribution"))
            controller.research_ablations(stage + "/isolation", best, isolation=prior["diagnostic_controls"])
        return best, improved

    monkeypatch.setattr(controller, "refine", with_legacy_batch)
    if case == "isolated":
        ask = controller.ask

        def interrupt(key, *args, **kwargs):
            if key == stage + "/isolation/critique":
                raise KeyboardInterrupt
            return ask(key, *args, **kwargs)

        with monkeypatch.context() as ctx:
            ctx.setattr(controller, "ask", interrupt)
            with pytest.raises(KeyboardInterrupt):
                controller.run()
        assert store.get("live_state")["status"] == "interrupted"
        assert roles.count("ablation_coder") == 2
    state = controller.run()
    assert state["outcome"] == ("unsupported_contribution" if case == "rejected" else "development_improvement"), state
    assert roles.count("full_set_engineer") == 1 and roles.count("ablation_planner") == 2
    assert roles.count("ablation_coder") == roles.count("paper_attribution") == (1 if case == "none" else 2)
    assert verify_paper(store, controller.config)
    if case == "isolated":
        record = store.json(store.get("paper/current_attribution"))
        assert record["judgment"]["supporting_control_ids"] == [extra]
        store.set("paper/attribution/" + stage + "/isolation", store.put_json(dict(record, diagnostic_controls={})))
        with pytest.raises(IntegrityError, match="diagnostic controls"):
            verify_paper(store, controller.config)


def test_retained_incumbent_goes_directly_to_descriptive_review(paper):
    controller, store, roles = paper
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "selection_review":
            value["selected_id"] = inputs["eligible_ids"][0]
        if role == "ablation_planner":
            value["plans"][0]["known_confounds"] = ["Alternative implementation"]
        if role == "paper_attribution":
            value.update(decision="Refine", reason="Confounded", supporting_control_ids=[])
        if role == "full_set_engineer":
            edit = value["patch"]["edits"][0]
            edit["after"] = edit["after"].replace("OFFSET = 0.25", "OFFSET = -0.5")
        if role == "result_comparison":
            assert inputs["comparison"]["delta"] == pytest.approx(0)
            assert not inputs["comparison"]["improved"]
            # Even a favorable model verdict cannot promote a tie.
            value["decision"] = "Good"
        if role == "paperorchestra_model" and "paper_contract" in inputs:
            assert "no approved mechanism attribution" in inputs["instruction"]
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("ablation_planner") == roles.count("paper_attribution") == 1
    assert roles.count("result_comparison") == roles.count("paper_meta") == 1
    route = store.get("paper/descriptive/method/0")
    assert route["candidate_id"] == store.get("paper/result")["best"]["id"]
    assert route["reason"] == "revision_not_promoted"
    assert store.json(route["attribution_ref"])["judgment"]["supporting_control_ids"] == []
    assert verify_paper(store, controller.config)[0]["attribution_scope"] == "descriptive_only"
    store.set("paper/descriptive/method/0", dict(route, control_ids=[]))
    with pytest.raises(IntegrityError, match="descriptive draft handoff"):
        verify_paper(store, controller.config)
