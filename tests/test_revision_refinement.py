"""Exercise the method-level comparison and attribution loop using synthetic receipts."""
from contextlib import closing
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision.ledger import Ledger
from scientisttwo.revision.refinement import Proposal, _compare, refine_method
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project_fixture

project = project_fixture


def output(value, control, reference):
    def arm(score):
        return dict(metric="loss", unit="nats", value=score, n=12,
                    units_sha256=digest(b"full fixture IDs"), diagnostics={})

    return dict(results={"revised": arm(value), control: arm(reference)},
                checks={"revised": {"coverage": True}, control: {"coverage": True}})


@pytest.fixture
def campaign(project, tmp_path):
    folder = tmp_path / "round-002"
    folder.mkdir()
    plan = dict(incumbent="Unweighted estimate", hypothesis="Weighting reduces loss",
                modification="Weight estimates by training frequency", metric="loss", unit="nats",
                metric_excerpt="Minimize loss on all twelve units.", direction="minimize",
                protocol="All units from example.py under fixed folds", n=12,
                components=["weights"], files=["example.py"])
    state = SimpleNamespace(
        plan=plan, folder=folder, calls=[], trials=[], replay=False, failure=None,
        text=plan["metric_excerpt"], judgments=["Good"], controls=[], confounded=[], extra={},
        comparison=output(2, "incumbent", 3), ablation=output(2, "ablated", 4),
        change=dict(hypothesis="Shrinkage reduces loss", modification="Shrink weights",
                    components=["shrinkage"]),
        refinement=output(1, "incumbent", 2), repeat=output(1, "ablated", 3))
    script = "# A synthetic method body with no live execution."
    adjusted = "# Synthetic implementation after critique."

    class Backend:
        synthetic = True

        def invoke(self, role, inputs, schema):
            state.calls.append(role)
            if role == "method_disposition":
                if "incumbent_source" in inputs:
                    assert inputs["incumbent_source"] == script
                    history = inputs["previous_experiments"]
                    assert history[0]["attribution"]["decision"] == "Refine"
                    assert history[1]["measured"]["results"]["ablated"]["value"] == (
                        state.ablation["results"]["ablated"]["value"])
                    payload = dict(change=state.change, limitations="Modified after ablation")
                else:
                    assert inputs["materials"] == {"example.py": "x = 1"}
                    payload = dict(proposal=state.plan, limitations="Only these units")
            elif role == "full_set_engineer" and "numbered_source" in inputs:
                assert inputs["source"] == digest(script.encode())
                assert inputs["numbered_source"] == "1 | " + script
                payload = dict(edits=[dict(start_line=1, end_line=1, replacement=adjusted)], rationale="Adjusted")
            elif role == "full_set_engineer":
                assert inputs["files"] == {"example.py": "x = 1"}
                if "incumbent_source" in inputs:
                    assert inputs["incumbent_source"] == script
                    assert inputs["plan"] == dict(state.plan, incumbent=state.plan["hypothesis"],
                                                  **state.change)
                    if state.failure == "refinement_timeout":
                        from scientisttwo.backends import BackendError
                        raise BackendError("Codex invocation timed out. Response discarded.")
                    body = adjusted
                else:
                    assert inputs["plan"] == state.plan
                    if state.trials:
                        assert not inputs["previous"]["execution"]["ok"]
                    body = script
                payload = dict(code=body, rationale="Weights", additional_files=[])
            elif role == "experiment_critic":
                assert inputs["code"] == state.trials[-1] and inputs["execution"]["ok"]
                payload = dict(valid=state.failure != "check", explanation="Review validity")
            elif role == "result_comparison":
                assert inputs["execution"]["output"] in (state.comparison, state.refinement)
                assert inputs["critique"]["valid"]
                payload = dict(decision="Bad" if state.failure == "decision" else "Good",
                               reason="Compare full set")
            elif role == "ablation_planner":
                assert inputs["gain"] > 0 and inputs["decision"]["decision"] == "Good"
                names = inputs["plan"]["components"]
                if state.failure == "component":
                    names = ["bogus"]
                if state.failure == "omitted":
                    names = names[:-1]
                if state.failure == "duplicate":
                    names = names * 2
                payload = dict(removals=[dict(component=name, rationale=f"Isolate {name}",
                                              known_confounds=["capacity"] if name in state.confounded else [])
                                         for name in names])
            elif role == "ablation_critic":
                measured = inputs["measured_controls"]
                state.controls.append(measured)
                for control in measured.values():
                    assert any(code.endswith(control["driver"]) for code in state.trials)
                support = inputs["eligible_controls"]
                if state.failure == "support":
                    support = ["unrelated"]
                elif state.failure == "cherry_pick":
                    support = list(measured)
                decision = state.judgments[len(state.controls) - 1]
                payload = dict(decision="Reject" if state.failure == "attribution" else decision,
                               supporting_control_ids=support, reason="Inspect weights")
            else:
                pytest.fail(f"Unexpected role {role}")
            return AgentResult(payload=schema.model_validate(payload).model_dump(mode="json"),
                               model=project.config.model, backend="fixture", synthetic=True,
                               usage={"input_tokens": 2})

    class Worker:
        def experiment(self, code, seconds):
            assert code.startswith((script, adjusted)) and "evaluate('revised', None)" in code
            state.trials.append(code)
            receipt = dict(source=digest(code.encode()), code=0, ok=True)
            if "evaluate('incumbent', None)" in code:
                assert "evaluate('revised', 'weights')" not in code
                if state.failure == "code" or (state.failure == "repair" and len(state.trials) == 1):
                    return dict(receipt, code=1, ok=False)
                return dict(receipt, output=state.comparison)
            if "_parent_arm =" in code:
                assert code.startswith(script + "\n_parent_arm = evaluate('revised', None)\n" + adjusted)
                return dict(receipt, output=state.refinement)
            if code.startswith(adjusted):
                assert "evaluate('revised', 'shrinkage')" in code
                return dict(receipt, output=state.repeat)
            if "evaluate('revised', 'weights')" in code:
                if state.failure == "ablation":
                    return dict(receipt, code=1, ok=False)
                return dict(receipt, output=state.ablation)
            for name, measured in state.extra.items():
                if f"evaluate('revised', '{name}')" in code:
                    return dict(receipt, output=measured)
            pytest.fail("Unexpected ablation driver")

    def run():
        with closing(Store(tmp_path / "store")) as store:
            ledger = Ledger(store, project.config, Backend())
            ledger.replay = state.replay
            result = refine_method(ledger, project, Worker(), folder, folder.name,
                                   project.tex + " " + state.text,
                                   dict(score=8), dict(decision="Refine", reason="Address bias"), [])
            saved = json.loads((folder / "method-assessment.json").read_bytes())
            assert saved == dict(promoted=bool(result[0]), reason=result[1], evidence=result[0])
            return result

    state.run = run
    return state


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_only_strict_verified_gain_with_matched_attribution_can_advance(campaign, direction):
    c = campaign
    if direction == "maximize":
        c.text = "Maximize the log score on all twelve units."
        c.plan.update(direction=direction, metric="log score", metric_excerpt=c.text,
                      hypothesis="Weighting improves log score")
        c.comparison = output(5, "incumbent", 2)
        c.ablation = output(5, "ablated", 3)
        for data in (c.comparison, c.ablation):
            for row in data["results"].values():
                row["metric"] = c.plan["metric"]
    evidence, limits = c.run()
    assert [e["id"] for e in evidence] == ["round-002/method/comparison", "round-002/method/ablation"]
    assert [e["source"] for e in evidence] == [digest(code.encode()) for code in c.trials]
    assert [e["measured"] for e in evidence] == [c.comparison, c.ablation]
    assert all(e["valid"] and e["question"] for e in evidence)
    assert c.calls == ["method_disposition", "full_set_engineer", "experiment_critic",
                       "result_comparison", "ablation_planner", "ablation_critic"]
    assert limits == "Only these units" and len(c.trials) == 2
    c.replay = True
    assert c.run() == (evidence, limits)
    assert len(c.trials) == 2 and len(c.calls) == 6
    (c.folder / "method-ablation.py").write_text("changed program")
    with pytest.raises(IntegrityError, match="output changed"):
        c.run()


@pytest.mark.parametrize("candidate", [3, 4])
def test_no_improvement_ends_cycle_even_if_comparison_model_approves(campaign, candidate):
    c = campaign
    c.comparison = output(candidate, "incumbent", 3)
    evidence, reason = c.run()
    assert not evidence and "No strict" in reason
    assert len(c.trials) == 1 and c.calls[-1] == "result_comparison"
    assert (c.folder / "method-comparison-0.json").exists()
    c.replay = True
    assert c.run() == (evidence, reason)
    assert len(c.trials) == 1


@pytest.mark.parametrize("failure, attempts", [
    ("infeasible", 0), ("new_metric", 0), ("new_data", 0), ("unchanged", 0), ("code", 4),
    ("subset", 1), ("check", 1), ("decision", 1), ("component", 1), ("ablation", 2),
    ("replacement", 2), ("different_units", 2), ("flat", 2), ("support", 2), ("attribution", 2),
    ("omitted", 1), ("duplicate", 1),
])
def test_unsupported_changes_and_invalid_removals_keep_incumbent(campaign, failure, attempts):
    c = campaign
    c.failure = failure
    if failure == "infeasible":
        c.plan = None
    if failure == "new_metric":
        c.plan["metric"] = "accuracy"
    if failure == "new_data":
        c.plan["files"] = ["not-in-project.py"]
    if failure == "unchanged":
        c.plan["hypothesis"] = c.plan["incumbent"]
    if failure == "subset":
        c.comparison["results"]["revised"]["n"] = 11
    if failure == "replacement":
        c.ablation = output(1, "ablated", 4)
    if failure == "different_units":
        for arm in c.ablation["results"].values():
            arm.update(units_sha256=digest(b"other ids"))
    if failure == "flat":
        c.ablation = output(2, "ablated", 2)
    evidence, reason = c.run()
    assert not evidence and reason and len(c.trials) == attempts


def test_only_a_failed_run_can_be_repaired(campaign):
    campaign.failure = "repair"
    assert campaign.run()[0]
    assert len(campaign.trials) == 3


@pytest.mark.parametrize("field, value", [
    ("value", "1"), ("value", False), ("value", float("nan")), ("value", float("inf")),
    ("units_sha256", digest(b"different")), ("unit", "bits"), ("metric", "accuracy"), ("n", 12.0),
])
def test_strict_matched_measurement_contract(campaign, field, value):
    data = deepcopy(campaign.comparison)
    data["results"]["incumbent"][field] = value
    with pytest.raises(ValueError):
        _compare(data, Proposal(**campaign.plan))


def test_failed_protocol_check_is_not_waived_by_other_arms(campaign):
    campaign.comparison["checks"]["revised"]["coverage"] = False
    assert not campaign.run()[0]
    assert len(campaign.trials) == 1 and "ablation_planner" not in campaign.calls


def test_nonfinite_difference_fails_closed(campaign):
    with pytest.raises(ValueError, match="Non-finite"):
        _compare(output(1e308, "incumbent", -1e308), Proposal(**campaign.plan))


def test_accepted_paper_cannot_trigger_method_change():
    with pytest.raises(IntegrityError, match="Refine"):
        refine_method(None, None, None, None, None, None, None, {"decision": "Accept"}, [])


def test_all_selected_removals_and_adverse_effects_are_retained(campaign):
    c = campaign
    c.plan["components"] += ["smoothing", "folds"]
    c.extra = dict(smoothing=output(2, "ablated", 1), folds=output(2, "ablated", 4))
    c.confounded = ["folds"]
    evidence, _ = c.run()
    assert len(c.trials) == 4 and len(c.controls[0]) == 3
    assert list(c.controls[0]) == [item["id"] for item in evidence[1:]]
    assert [item["removal_effect"] for item in evidence[1:]] == [2, -1, 2]
    assert [item["supports_attribution"] for item in evidence[1:]] == [True, False, False]
    assert evidence[3]["known_confounds"] == ["capacity"]
    c.replay = True
    assert c.run()[0] == evidence and len(c.trials) == 4


@pytest.mark.parametrize("failure", ["ablation", "cherry_pick"])
def test_failed_or_misrepresented_control_cannot_promote(campaign, failure):
    c = campaign
    c.failure = failure
    c.plan["components"].append("folds")
    c.extra = dict(folds=output(2, "ablated", 2))
    assert not c.run()[0]
    assert len(c.trials) == 3 and (c.folder / "method-ablation-2.json").is_file()


def test_refinement_reuses_prior_incumbent_and_requires_new_attribution(campaign):
    c = campaign
    c.judgments = ["Refine", "Good"]
    c.ablation = output(2, "ablated", 1)
    evidence, limits = c.run()
    assert len(c.trials) == 4
    assert c.calls.count("result_comparison") == c.calls.count("ablation_planner") == 2
    assert c.calls.count("ablation_critic") == 2
    assert "Modified after ablation" in limits
    assert [row["id"].split("/method/")[1] for row in evidence] == [
        "refinement-1/comparison", "refinement-1/ablation", "comparison", "ablation"]
    new, control, old, adverse = evidence
    assert new["plan"]["incumbent"] == old["question"]
    assert new["implementation"] in c.trials[3] and "implementation" not in old
    assert old["superseded"] and old["attribution"]["decision"] == "Refine"
    assert adverse["removal_effect"] == -1 and not adverse["supports_attribution"]
    assert control["supports_attribution"] and new["attribution"]["decision"] == "Good"
    c.replay = True
    assert c.run() == (evidence, limits)
    assert len(c.trials) == 4 and c.calls.count("method_disposition") == 2


@pytest.mark.parametrize("issue, executions", [
    ("no_change", 2), ("same_idea", 2), ("different_units", 3), ("baseline_swap", 3),
    ("proxy", 3), ("tie", 3), ("worse", 3), ("repeated_refine", 4), ("unsupported", 4),
])
def test_ablation_refinement_cannot_lower_the_bar_or_extend_the_schedule(campaign, issue, executions):
    c = campaign
    c.judgments = ["Refine", "Good"]
    if issue == "no_change":
        c.change = None
    if issue == "same_idea":
        c.change["hypothesis"] = c.plan["hypothesis"]
    if issue == "different_units":
        for row in c.refinement["results"].values():
            row["units_sha256"] = digest(b"changed data")
    if issue == "baseline_swap":
        c.refinement["results"]["incumbent"]["value"] = 3
    if issue == "proxy":
        for row in c.refinement["results"].values():
            row["metric"] = "other"
    if issue in {"tie", "worse"}:
        # Both still improve on the original (3), but neither beats the new incumbent (2).
        c.refinement["results"]["revised"]["value"] = 2 if issue == "tie" else 2.5
    if issue == "repeated_refine":
        c.judgments[-1] = "Refine"
    if issue == "unsupported":
        c.repeat = output(1, "ablated", 0)
    assert not c.run()[0]
    assert len(c.trials) == executions and c.calls.count("method_disposition") == 2


def test_terminated_method_rewrite_use_next_slot_and_replay(campaign, project, tmp_path):
    from scientisttwo.backends import BackendError
    from scientisttwo.revision.dispatch import confirm_discard
    from scientisttwo.revision.ledger import verify_operations

    project.config = project.config.model_copy(update={"model_seconds": 0})
    c = campaign
    c.judgments = ["Refine", "Good"]
    c.failure = "refinement_timeout"
    with closing(Store(tmp_path / "store")) as store:
        store.set("revision/input", store.put_json(dict(project=dict(config=project.config.model_dump()))))
    with pytest.raises(BackendError, match="timed out"):
        c.run()
    with pytest.raises(BackendError, match="Blocked"):
        c.run()
    with closing(Store(tmp_path / "store")) as store:
        rows = verify_operations(store)
        confirm_discard(store, rows, rows[-1]["key"], vars(project.config))
    evidence, reason = c.run()
    assert evidence and len(c.trials) == 4
    assert (c.folder / "method-refinement-1-comparison-1-edits.json").exists()
    c.replay = True
    assert c.run() == (evidence, reason)
    with closing(Store(tmp_path / "store")) as store:
        assert verify_operations(store)[:len(rows)] == rows
