"""Offline controller regressions for paper compliance, replay and attribution."""

import pytest

from scientisttwo.live.models import Candidate, Observation
from scientisttwo.live.source_tree import candidate_snapshot, freeze_source_tree
from scientisttwo.research.paper import Finding, executed_proposal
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


def test_rejected_measurements_stay_out_of_paper_and_history_is_replayed(paper):
    controller, store, _ = paper
    scripted = controller.backend.responder
    rejected = {"search/0/0/subset/0", "method/0/ablation/0/0/control"}

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "ablation_planner":
            value["plans"].append({**value["plans"][0], "id": "second"})
        if role == "paper_rules" and inputs["result"]["id"] in rejected:
            value.update(supported=False, reason="Synthetic task violation")
        return value

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    proof = store.json(store.get("paper/current_integrity"))
    ledger = store.json(proof["ledger_ref"])
    for obs_id in rejected:
        assert not store.json(store.get("paper/rules/" + obs_id))["decision"]["supported"]
        assert obs_id not in ledger["observations"]
        assert obs_id not in proof["reexecuted"]
    assert any(t["id"] in rejected for t in controller.trials)
    measured = {k for k, v in ledger["observations"].items() if v["status"] == "success"}
    assert {"baseline/subset", "baseline/full", "search/0/1/subset/0"} <= measured
    assert measured == proof["screens"].keys() == proof["reexecuted"].keys()
    assert verify_paper(store, controller.config)
    del proof["reexecuted"]["search/0/1/subset/0"]
    store.set("paper/current_integrity", store.put_json(proof))
    with pytest.raises(IntegrityError, match="incomplete measurement"):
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
    assert state["outcome"] == "unsupported_contribution", state
    assert roles.count("refine") == 1
    assert roles.count("ablation_planner") == roles.count("paper_attribution") == 2
    assert not store.get("research_manuscript") and not store.get("live_frozen")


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
    assert "paper_attribution" not in roles and "refine" not in roles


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


@pytest.mark.parametrize("failed_arm", ["matched", "0/control"])
def test_ablation_execution_failure_is_incomplete_evidence(paper, monkeypatch, failed_arm):
    controller, store, roles = paper
    execute = controller.runner.execute

    def fail(key, *args, **kwargs):
        result = execute(key, *args, **kwargs)
        if key == "method/0/ablation/0/" + failed_arm:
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
