"""Authenticated operating changes are prospective. Review and replay stay frozen."""
from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from scientisttwo.live.runtime import LiveBudgetExhausted
from scientisttwo.models import AgentResult
from scientisttwo.process import UNBOUNDED_OPERATION
from scientisttwo.revision import control, harness, open_budget, recovery, supervision, workflow
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.stages import Program
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project


def code(ledger, key):
    return ledger.ask(key, "rebuttal_coder", dict(
        instruction="Measure. Time limit 1200 seconds. Report.", time_limit_seconds=1200), Program)


@pytest.fixture
def history(tmp_path, project):
    calls = []

    class Backend:
        synthetic = True

        def invoke(self, role, inputs, schema):
            calls.append((self.timeout, inputs))
            payload = dict(code="print('validated output')", additional_files=[], rationale="fixture")
            return AgentResult(model=project.config.model, synthetic=True, backend="fixture",
                               usage={"input_tokens": 10}, payload=payload)

    with closing(Store(tmp_path / "campaign")) as store:
        workflow.bind(store, project, False)
        supervision.boundary(store, [], enable=True, coding_seconds=5400)
        ledger = Ledger(store, project.config, Backend())
        code(ledger, "first")
        assert calls[0][0] <= project.config.campaign_seconds
        yield store, ledger, calls


@pytest.mark.parametrize("legacy", [False, True])
def test_open_survives_default_resume_and_never_serializes_infinity(history, project, legacy):
    store, old, calls = history
    rows = verify_operations(store)
    store.set("live_deadline", 1)
    with pytest.raises(LiveBudgetExhausted):
        code(old, "expired")
    if legacy:
        ref = store.put_json(open_budget._record(store, rows, 100, 1))
        store.set(open_budget.LEGACY, ref)
    else:
        ref = open_budget.authorize(store, rows)
    with pytest.raises(IntegrityError, match="Operating policy"):
        code(old, "stale")
    ledger = Ledger(store, project.config, old.backend)
    code(ledger, "first")
    assert rows == verify_operations(store) and len(calls) == 1
    capacity = supervision.planning_capacity(ledger, "stage", {"x": 1})
    assert capacity["slots"] is None and canonical(capacity)
    assert supervision.affordable(capacity["available"], ["rebuttal_coder"], 100)
    code(ledger, "second")
    assert calls[1] == (UNBOUNDED_OPERATION, dict(instruction="Measure. Report.",
                                                 execution_budget=open_budget.GUIDANCE))
    assert open_budget.authorize(store, verify_operations(store)) == store.get(open_budget.KEY)
    current = Ledger(store, project.config, old.backend)
    code(current, "second")
    assert len(calls) == 2
    runs = []

    def run(source, seconds):
        runs.append(seconds)
        return dict(source=digest(source.encode()), ok=True, output={"ok": 1})

    worker = SimpleNamespace(experiment=run)
    for i in range(project.config.max_experiments + 1):
        current.experiment(str(i), worker, "program", {})
    assert runs == [UNBOUNDED_OPERATION] * (project.config.max_experiments + 1)
    status = json.loads((store.root / "status.json").read_bytes())
    assert status["deadline"] is status["model_seconds"] is None
    assert status["prior_deadline"] == store.get("live_deadline") == 1
    report = recovery.inspect_run(project, store.root)
    state = control.snapshot(store.root)[1]
    assert state["deadline"] is report["deadline"] is state["max_calls"] is None
    assert state["observed_tokens"] == 20
    assert harness.disposition(report, SimpleNamespace(), state) == "resume"
    assert not store.verify() and ref


@pytest.mark.parametrize("change", ["input", "clock", "prefix", "approval", "stop"])
def test_tampering_or_scientific_stop_prevents_dispatch(history, project, change):
    store, old, calls = history
    open_budget.authorize(store, verify_operations(store))
    ledger = Ledger(store, project.config, old.backend)
    if change == "input":
        store.set("revision/input", "changed")
    elif change == "clock":
        store.set("live_deadline", 1)
    elif change == "prefix":
        store.db.execute("UPDATE live_operations SET seconds=seconds+1")
    elif change == "approval":
        store.set(open_budget.KEY, store.put_json({"count": True}))
    else:
        store.set(open_budget.RENEWAL + "-stop", "stop")
    with pytest.raises(IntegrityError):
        code(ledger, "next")
    assert len(calls) == 1


def test_explicit_authorization_only_at_settled_resume(history, project, monkeypatch):
    store, ledger, calls = history
    job = harness.Job(project.root / "project.json", store.root, resume=True, open_budget=True)
    with pytest.raises(IntegrityError):
        job.validate(project)
    ledger.budget.reserve("model/outstanding/0", "model", {})
    monkeypatch.setattr(harness, "preflight", lambda *a: pytest.fail("dispatched"))
    from dataclasses import replace
    assert harness.supervise(replace(job, upgrade=True))["phase"] == "unknown_completion"
    assert not store.get(open_budget.KEY)
    assert len(calls) == 1
