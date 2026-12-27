"""One paper, one history. These tests never dispatch a live request."""
from contextlib import closing
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.live.runtime import Budget
from scientisttwo.models import AgentResult, CriticDecision
from scientisttwo.research.harness import StudyHarness, latest
from scientisttwo.revision import harness, supervision, workflow
from scientisttwo.revision.control import Control, YieldCampaign, snapshot
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.stages import Judgment, Plan, experiment_cycle
from scientisttwo.store import IntegrityError, Store, digest
import test_existing_revision
from test_scientisttwo_v1 import make

project = test_existing_revision.project


@pytest.mark.parametrize("stage,ok,gain,compliant,verdict,n,action", [
    ("subset", True, True, True, "Good", 0, "run_full"),
    ("full", True, True, True, "Good", 0, "retain_candidate"),
    ("subset", True, False, True, "Good", 0, "reject"),
    ("subset", False, True, True, "Good", 0, "reject"),
    ("full", True, True, False, "Good", 0, "reject"),
    ("full", True, True, False, "Engineer", 0, "reject"),
    ("subset", False, False, True, "Engineer", 1, "repair"),
    ("full", False, False, True, "Engineer", 2, "reject"),
    ("full", True, True, True, "Bad", 0, "reject"),
])
def test_direction_never_bypasses_measurement_or_critic(tmp_path, stage, ok, gain, compliant, verdict, n, action):
    with closing(Store(tmp_path)) as store:
        study = StudyHarness(store)
        obs = SimpleNamespace(status="success" if ok else "error", model_dump=lambda: {"observed": ok})
        decision = CriticDecision(decision=verdict, reason="Synthetic check")
        def route(improved):
            return study.candidate("x", stage, obs, {"improved": improved}, decision, n, 2,
                                   compliant=compliant)
        assert route(gain) == action
        assert route(gain) == action
        with pytest.raises(IntegrityError):
            route(not gain)
        assert latest(store)["action"] == action


def test_peer_limit_does_not_grant_acceptance(tmp_path):
    with closing(Store(tmp_path)) as store:
        study = StudyHarness(store)
        assert study.peer("0", 7, False, {}) == "rebuttal"
        assert study.peer("1", 8, False, {}) == "meta_review"
        assert study.peer("2", 6, True, {}) == "meta_review"
        assert study.meta("2", "Refine", 0, 1, {}) == "refine_method"
        assert study.meta("3", "Refine", 1, 1, {}) == "refinement_limit"
        with pytest.raises(IntegrityError):
            study.meta("4", "unrecognized", 0, 1, {})
        assert study.supplement("a", {"ok": True, "screening": {"supported": False}},
                                Judgment(valid=True, explanation="bad promotion"), True) == "withhold"
        assert study.supplement("b", {"ok": True}, None, True) == "withhold"


@pytest.mark.parametrize("failure", ["execution", "specification", "evidence"])
def test_supervised_repair_rescreens_then_replays_without_calls(project, tmp_path, failure):
    dispatches, executed = [], []
    class Backend:
        synthetic = True
        revision_inputs = project
        def invoke(self, role, inputs, schema):
            dispatches.append(role)
            if schema == supervision.Strategy:
                assert inputs["cause"] == failure
                reply = dict(action="inspect_sources", diagnosis="Inspect actual input shape",
                             instructions="Use the declared source and rerun", file_ids=[1],
                             findings=[item["id"] for item in inputs["findings"]])
            elif role == "rebuttal_planner":
                reply = dict(tasks=[dict(question="Test", design="Control", files=["example.py"])],
                             limitations="Fixture")
            elif role == "rebuttal_coder":
                assert "workload deterministic" in inputs["instruction"]
                if executed:
                    assert inputs["recovery"]["excerpts"]["example.py"] == "x = 1"
                reply = dict(code="# Synthetic program attempt " + str(len(executed)),
                             rationale="Test", additional_files=[])
            elif role == "paper_rules":
                assert "partial results" in inputs["instruction"]
                good = len(executed) > 1 or failure != "specification"
                reply = dict(supported=good, reason="Fixture", corrections=[] if good else ["Fix protocol"])
            elif role == "experiment_critic":
                good = len(executed) > 1 or failure != "evidence"
                reply = dict(valid=good, explanation="Check units")
            else:
                pytest.fail(role)
            return AgentResult(model=project.config.model, payload=schema.model_validate(reply).model_dump(),
                               synthetic=True, backend="fixture", usage={"input_tokens": 7})

    class Worker:
        inputs = project
        def experiment(self, code, seconds):
            executed.append(code)
            return dict(ok=len(executed) > 1 or failure != "execution",
                        output={"results": [len(executed)]}, source=digest(code.encode()))

    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        supervision.boundary(store, [], enable=True)
        def attempt(replay):
            ledger = Ledger(store, project.config, Backend())
            ledger.historical, ledger.replay = set(), replay
            return experiment_cycle(ledger, project, Worker(), store.root, "round-000",
                                    project.tex, {}, None, [])[0]
        first = attempt(False)
        assert len(executed) == 2 and first[0]["measured"] == {"results": [2]}
        assert dispatches.count("rebuttal_planner") == 2
        assert dispatches[-2:] == ["paper_rules", "experiment_critic"]
        assert latest(store)["action"] == "admit"
        calls = verify_operations(store)
        assert attempt(True) == first
        assert verify_operations(store) == calls and len(executed) == 2
        assert len(dispatches) == len(calls) - 2
        assert not store.verify()


def test_planning_capacity_depends_on_resources_not_three(tmp_path, project):
    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False)
        supervision.boundary(store, [], enable=True)
        ledger = Ledger(store, project.config, SimpleNamespace())
        def ask(name, role, request, schema, validator):
            assert request["resource_limits"]["slots"] == 4
            task = dict(question="?", design="measure", files=[])
            plan = schema(tasks=[task]*4, limitations="Fixture")
            validator(plan)
            with pytest.raises(AgentOutputError):
                validator(schema(tasks=[task]*5, limitations="Fixture"))
            return plan
        ledger.ask = ask
        result = supervision.grouped_plan(ledger, "plan", {"instruction": "one to three"}, Plan)
        assert len(result.tasks) == 4


def test_wait_and_yield_never_reserve_or_reopen_an_unknown_call(tmp_path, project, monkeypatch):
    root = tmp_path / "run"
    job = harness.Job(project.root / "project.json", root, resume=True)
    with closing(Store(root)) as store:
        workflow.bind(store, project, False)
        budget = Budget(store, project.config)
        budget.reserve("pending", "model", {"version": 1})
        anchor, state = snapshot(root)
        assert state["unfinished"] == 1
        monkeypatch.setattr(harness, "preflight", lambda *a: pytest.fail("live call"))
        assert harness.supervise(job)["phase"] == "unknown_completion"
        assert len(budget.summary()) == 1
        control = Control(root, "revision")
        control.inspect()
        with control.lease():
            control.emit("executing")
            next_engine = Control(root, "revision")
            with pytest.raises(BlockingIOError):
                next_engine.request_yield(2)
            next_engine.engine = "replacement"
            next_engine.request_yield(2)
            with pytest.raises(YieldCampaign):
                control.checkpoint("next")
        store.set("live_deadline", store.get("live_deadline") + 30)
        with pytest.raises(IntegrityError):
            snapshot(root, anchor)
        assert len(budget.summary()) == 1


def test_sealed_and_unverified_cannot_be_voted_again(tmp_path):
    job = harness.Job(tmp_path, tmp_path)
    state = dict(unfinished=0, deadline=None, calls=8, max_calls=10, token_stop_threshold=20, observed_tokens=12)
    assert harness.disposition(dict(result_stands=True), job, state) == "verified"
    assert harness.disposition(dict(result_stands=False), job, state) == "unverified"
    assert harness.disposition({}, job, dict(state, deadline=1)) == "deadline"
    assert harness.disposition({}, job, dict(state, observed_tokens=20)) == "budget_reached"
    assert harness.disposition({}, job, dict(state, calls=10)) == "budget_reached"
    assert harness.disposition({}, job, dict(state, unfinished=1)) == "unknown_completion"
    info = dict(state="evidence_exhausted", phase="any/reconcile")
    assert harness.disposition(info, job, state) == "evidence_exhausted"
    assert harness.disposition(info, replace(job, strengthen_evidence=True), state) == "resume"


def test_no_live_without_explicit_permissions():
    result = CliRunner().invoke(harness.app, ["run", "manifest", "out"])
    assert result.exit_code != 0 and "permission" in result.output


def test_native_paper_entrypoint_uses_pinned_codex_and_indexes(tmp_path, monkeypatch):
    controller, store, _ = make(tmp_path, provider="openalex_s2")
    with closing(store):
        path = tmp_path / "pinned.json"
        path.write_text(controller.config.model_dump_json())
        job = harness.Job(path, tmp_path / "study", harness.Mode.research, network=True)
        spec = job.inputs()
        assert spec.provider.kind == "codex" and spec.workflow.literature["providers"] == ["openalex_s2"]
        with pytest.raises(IntegrityError):
            replace(job, network=False).inputs()
        called = []
        def run(config, output, **kwargs):
            called.append(kwargs)
            assert config == spec
            with closing(Store(output)) as db:
                db.set("live_spec_ref", db.put_json(spec))
                db.set("live_state", dict(stage="complete", status="complete", outcome="no_successful_idea"))
        monkeypatch.setattr("scientisttwo.live.cli.execute", run)
        outcome = harness.supervise(job)
        assert outcome["phase"] == "research_complete" and outcome["outcome"] == "no_successful_idea"
        assert called == [dict(allow_live=True, allow_literature_network=True)]
        replace(job, resume=True).validate(spec)


def test_recovery_policy_cannot_be_rebound(tmp_path, project):
    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False)
        supervision.boundary(store, [], enable=True, coding_seconds=900)
        with pytest.raises(IntegrityError):
            supervision.boundary(store, [], enable=True, coding_seconds=1800)
        store.cache("recovery-capacity/plan", {}, {})
        store.set(supervision.BOUND, None)
        with pytest.raises(IntegrityError):
            supervision.boundary(store, [], enable=True)


def test_advisory_call_skipped_when_critic_would_be_unaffordable(tmp_path, project):
    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False)
        supervision.boundary(store, [], enable=True)
        ledger = Ledger(store, project.config.model_copy(update={"max_calls": 3}), SimpleNamespace())
        request = dict(task={}, previous={"execution": {"ok": False, "error": "bad output"}})
        assert supervision.guide(ledger, "x", "rebuttal_coder", request) == request
        assert ledger.budget.summary() == []


@pytest.mark.parametrize("old,new,allowed", [
    (None, None, True), (None, 1, False), (1, None, False),
    (100_000_000, 100_000_000, True), (60_000_000, 100_000_000, False),
    (9_000_000, 10_000_000, True), (3_000_000, 2_000_000, False),
])
def test_historical_threshold_cannot_expand_by_adoption(old, new, allowed):
    from scientisttwo.revision.audit_continuation import _valid_limit
    assert _valid_limit(old, new) is allowed


def test_decision_reader_omits_material_and_rejects_wrong_references(tmp_path):
    cli = CliRunner()
    with closing(Store(tmp_path)) as store:
        study = StudyHarness(store)
        study.peer("first", 4, False, {"text": "private draft"})
        study.peer("second", 8, False, {"text": "changed draft"})
        result = cli.invoke(harness.app, ["decisions", str(tmp_path)])
        assert result.exit_code == 0 and "private draft" not in result.output
        assert [x["action"] for x in json.loads(result.output)] == ["rebuttal", "meta_review"]
        store.set("study/decision/first/route", store.get("study/latest"))
        assert cli.invoke(harness.app, ["decisions", str(tmp_path)]).exit_code == 2


def test_strengthening_reserves_two_executions_per_check(tmp_path, project):
    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False)
        supervision.boundary(store, [], enable=True)
        ledger = Ledger(store, project.config, SimpleNamespace())
        capacity = supervision.planning_capacity(ledger, "x/plan", {}, repeats=2)
        assert capacity["slots"] == 2
        ledger.replay = True
        assert supervision.planning_capacity(ledger, "x/plan", {}, repeats=2) == capacity
        with pytest.raises(IntegrityError):
            supervision.planning_capacity(ledger, "x/plan", {}, repeats=1)


def test_checkpoints_do_not_import_unscheduled_draft_strategies(tmp_path, project):
    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace())
        assert not ledger.supervised
        request = dict(previous_attempt=dict(issues=["discrepancy"]))
        assert supervision.guide(ledger, "write", "draft_enhancer", request) == request
        assert ledger.budget.summary() == []


@pytest.mark.parametrize("observation,expected", [
    (dict(previous_attempt=dict(problem="overflow")), "compilation"),
    (dict(previous_attempt=dict(issues=["unit error"])), "alignment"),
    (dict(references=dict(review=dict(corrections=["citation missing"]))), "citations"),
    (dict(scores=dict(status="fail", reason="missing trial")), "alignment"),
    (dict(scores=dict(status="pass")), None),
])
def test_editorial_diagnosis_preserves_validation_categories(observation, expected):
    assert supervision.classify("draft_enhancer", observation)[0] == expected
    assert supervision.classify("paper_meta", observation) == (None, [])


def test_attribution_limit_is_a_draft_route_without_support(tmp_path):
    from scientisttwo.research.paper import Attribution

    with closing(Store(tmp_path)) as store:
        study = StudyHarness(store)
        def choose(decision, cycle):
            verdict = Attribution(decision=decision, reason="Fixture", supporting_control_ids=[])
            return study.attribution(f"{decision}/{cycle}", verdict, cycle, 1, {}, [])
        assert choose("Refine", 0) == "refine_method"
        assert choose("Refine", 1) == "draft"
        assert not latest(store)["facts"]["supported"]
        assert choose("Reject", 1) == "reject"
