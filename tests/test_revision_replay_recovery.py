"""Only a proven local replay may recover a missing receipt."""
from contextlib import closing
import time
from types import SimpleNamespace

import pytest

from scientisttwo.revision import control, harness, replay_recovery, workflow
from scientisttwo.revision.ledger import Ledger, verify_operations, write
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project


@pytest.fixture
def interrupted(project, tmp_path):
    root = tmp_path / 'run'
    name = 'round-000/task-1'
    operation = 'experiment/coe/replay/' + name
    code = "print('verified output')"
    result = dict(source=digest(code.encode()), ok=True, output=dict(results=[12]))
    worker = SimpleNamespace(experiment=lambda *args: result)
    with closing(Store(root)) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace())
        ledger.experiment(name + '/attempt-1', worker, code, {})
        items = [dict(id=name, valid=True, source=result['source'], measured=result['output'])]
        store.set('round-000/revision', store.put_json(dict(evidence=store.put_json(items))))
        terminal = dict(synthetic=False, submission=dict(round=1))
        store.set('revision/result', store.put_json(terminal))
        write(root/'result.json', canonical(terminal))
        request = dict(image=project.config.python_image, task={}, code=code)
        assert ledger._claim(operation, 'experiment', request) is None
        ledger.status("experiment", operation=operation, source=result['source'])
    job = harness.Job(project.root/'project.json', root, resume=True, upgrade=True, open_budget=True)
    return job, control.Control(root, 'revision'), name, code, result


def test_interrupted_replay_keeps_failure_and_reserves_once(project, interrupted, monkeypatch):
    job, owner, name, code, result = interrupted
    monkeypatch.setattr(replay_recovery, '_quiescent', lambda inputs: True)
    with owner.lease():
        owner.inspect()
        assert replay_recovery.recover(job, owner)
        assert owner.inspect()['unfinished'] == 0
        with closing(Store(job.output)) as store:
            runs = []
            worker = SimpleNamespace(experiment=lambda source, seconds: runs.append(source) or result)
            for i in range(2):
                ledger = Ledger(store, project.config, SimpleNamespace())
                assert ledger.experiment('coe/replay/' + name, worker, code, {}) == result
            assert runs == [code]
            original, failed, retry = verify_operations(store)
            assert failed['status'] == 'failed' and retry['status'] == 'success'
            assert original['request_hash'] == retry['request_hash'] == failed['request_hash']
            assert retry['key'] == failed['key'] + '/recovery-1'
            assert store.json(failed['result_ref'])['error'] == replay_recovery.LOST
            with pytest.raises(IntegrityError):
                ledger.experiment('coe/replay/' + name, worker, code + '# changed', {})


@pytest.mark.parametrize("reason", ["active", "future", "changed_source", "different_program", "unapproved"])
def test_uncertain_replay_remains_pending(interrupted, reason, monkeypatch):
    from dataclasses import replace
    job, owner, _, _, _ = interrupted
    monkeypatch.setattr(replay_recovery, '_quiescent', lambda inputs: reason != 'active')
    with owner.lease():
        if reason == 'unapproved':
            job = replace(job, open_budget=False)
        if reason == 'different_program':
            with closing(Store(job.output)) as s:
                s.set('round-000/revision', s.put_json(dict(evidence=s.put_json([]))))
        if reason in ('future', 'changed_source'):
            path = job.output/'status.json'
            status = control.read(path)
            status.update(dict(time=time.time()+60) if reason == 'future' else dict(source='changed'))
            write(path, status)
        assert not replay_recovery.recover(job, owner)
        assert owner.inspect()['unfinished'] == 1


def test_supervisor_recovers_new_local_dispatch_failure_without_voting_again(
        interrupted, monkeypatch):
    job, owner, name, code, result = interrupted
    monkeypatch.setattr(replay_recovery, "_quiescent", lambda inputs: True)
    monkeypatch.setattr(harness.time, "sleep", lambda seconds: None)
    executions = []

    def execute(job, supervisor):
        def run(source, seconds):
            executions.append(source)
            if len(executions) == 1:
                raise RuntimeError("Local Docker dispatch failed")
            return result

        with closing(Store(job.output)) as store:
            ledger = Ledger(store, job.inputs().config, SimpleNamespace())
            worker = SimpleNamespace(experiment=run)
            assert ledger.experiment('coe/replay/' + name, worker, code, {}) == result
            assert [r['status'] for r in verify_operations(store)] == [
                'success', 'failed', 'failed', 'success']
        return supervisor.emit("verified")

    monkeypatch.setattr(harness, "execute", execute)
    assert harness.supervise(job)["phase"] == "verified"
    assert executions == [code, code]
