"""Offline policy and workspace receipt checks for incomplete retained programs."""
from contextlib import closing

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import screening, workflow, workload, workload_records, workload_tools
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project


CODE = "import time\nitems = range(8)\nif time.time() > finish: items = range(3)\nprint(list(items))"
FULL = dict(results=dict(blocks=list(range(8))), checks=dict(n=8), execution=dict(threads=1))
SHORT = dict(results=dict(blocks=[0, 1, 2], status="incomplete_capacity_limit"),
             checks=dict(n=3), execution=dict(threads=1, elapsed_seconds=1.3))
ORIGINAL = dict(FULL, execution=dict(threads=1, elapsed_seconds=0.9))


def receipt(code, output):
    return dict(ok=True, source=digest(code.encode()), output=output)


class Agent:
    synthetic = True
    mode = "partial"
    repeats = 0
    drift = False
    reject = False

    def invoke(self, role, inputs, schema):
        if role == "rebuttal_coder":
            assert inputs["workload_repair"] and "expected" not in inputs
            assert inputs["retain_execution_keys"] == ["elapsed_seconds"] and "omit_execution_keys" not in inputs
            data = dict(parent_source_ref=digest(CODE.encode()), rationale="remove deadline",
                        edits=[dict(path="experiment.py", before=CODE.splitlines()[2], after="assert len(items)==8")])
        elif role == "experiment_critic":
            data = dict(valid=not self.reject, explanation="independent assessment")
        elif schema is workload.Diagnosis:
            data = dict(disposition=self.mode, reason="clock", incidental=inputs["eligible_execution_keys"])
        else:
            data = dict(supported=True, corrections=[], reason="checked")
        return AgentResult(payload=data, synthetic=True, usage={}, model=self.inputs.config.model, backend="test")

    def experiment(self, code, seconds):
        self.repeats += 1
        if code == CODE:
            return receipt(code, SHORT)
        output = dict(FULL, execution=dict(threads=1, elapsed_seconds=1.1 + self.repeats))
        return receipt(code, SHORT if self.drift and self.repeats % 2 == 0 else output)


def fix(ledger, worker):
    raw = receipt(CODE, SHORT)
    check = dict(reproduced=False, replay=ledger.store.put_json(raw), specification=None, operation="old")
    artifact = dict(code=CODE, output=ORIGINAL)
    workload.repair(ledger, "coe/check", worker, dict(code=CODE, task={}), receipt(CODE, ORIGINAL), raw,
                    check, artifact)
    return check, artifact


def test_new_candidate_is_withheld_for_automatic_retry(tmp_path, project):
    with closing(Store(tmp_path / "run")) as s:
        worker = Agent()
        worker.inputs = project
        workflow.bind(s, project, False)
        ledger = Ledger(s, project.config, worker)
        ledger.historical = screening.enable(s, [])
        decision = screening.candidate(ledger, "trial", worker, CODE, {})
        assert not decision["ok"] and decision["screening"]["corrections"] and "output" not in decision
        assert s.json(verify_operations(s)[0]["result_ref"])["output"] == SHORT
        worker.mode = "protocol_timed"
        assert screening.candidate(ledger, "timed", worker, CODE, {})["ok"]


@pytest.mark.parametrize("mode", ["good", "drift", "reject", "budget", "protocol_timed"])
def test_replacement_needs_exact_reference_review_and_repeat(project, tmp_path, mode):
    with closing(Store(tmp_path / "run")) as s:
        worker = Agent()
        worker.inputs = project
        worker.reject = mode == "reject"
        worker.drift = mode == "drift"
        if mode == "protocol_timed":
            worker.mode = mode
        if mode == "budget":
            project.config.max_experiments = 1
            project.identity["config"] = project.config.model_dump()
        workflow.bind(s, project, False)
        ledger = Ledger(s, project.config, worker)
        check, item = fix(ledger, worker)
        assert check["reproduced"] == (mode == "good")
        if mode == "good":
            assert worker.repeats == 2 and item["output"]["results"] == FULL["results"] and item["code"] != CODE
            assert s.json(check["workload"]["original"]["replay"])["output"] == SHORT
            assert check["workload"]["accepted"] and s.json(check["replay"])["output"] != item["output"]
            attempt = check["workload"]["attempts"][0]
            assert attempt["run_hash"] == attempt["repeat_hash"] == check["workload"]["comparison"]["reference"]
            assert s.json(check["run"])["output"]["execution"]["elapsed_seconds"] == 2.1
            assert s.json(check["replay"])["output"]["execution"]["elapsed_seconds"] == 3.1
        else:
            assert item == dict(code=CODE, output=ORIGINAL)
        before = verify_operations(s)
        ledger.replay = True
        assert fix(ledger, worker) == (check, item)
        assert verify_operations(s) == before


def test_no_scientific_exemptions_and_no_unbound_receipts():
    assert workload.varying(ORIGINAL, SHORT) == ["elapsed_seconds"]
    assert not workload.matches(ORIGINAL, SHORT, ["elapsed_seconds"])
    assert not workload.matches(ORIGINAL, dict(FULL, checks=dict(n=7)), ["elapsed_seconds"])
    assert not workload.matches(ORIGINAL, dict(FULL, execution={}), ["elapsed_seconds"])
    assert workload.signals(CODE, dict(results=[1]), dict(results=[1, 2]))
    assert not workload.signals("print('ok')", FULL)
    trace = dict(tools=["read_file", "stage_artifact"], artifact_sha256=digest(canonical(FULL)))
    workload_tools.verify(FULL, trace)
    with pytest.raises(IntegrityError):
        workload_tools.verify(SHORT, trace)
    with pytest.raises(IntegrityError):
        workload_tools.verify(FULL, dict(trace, tools=["stage_artifact"]))


def test_silent_deadline_branch_and_plain_timing():
    assert workload.signals("from time import monotonic as tick\nt=tick()\nif t > end: quit()", FULL)
    assert not workload.signals("import time\nstarted=time.time()\nprint(time.time()-started)", FULL)

def test_diagnostic_values_stay_present_and_scientific_differences_fail():
    fields = ["elapsed_seconds"]
    other = dict(ORIGINAL, execution=dict(threads=1, elapsed_seconds=777.0))
    before = canonical(other)
    assert workload_records.compare(ORIGINAL, other, fields)
    assert canonical(other) == before
    assert not workload_records.compare(ORIGINAL, other, [])
    assert not workload_records.compare(ORIGINAL, FULL, fields)
    assert not workload_records.compare(ORIGINAL, SHORT, fields)
    assert not workload_records.compare(ORIGINAL, other, fields + ["threads"])
    assert not workload_records.compare(ORIGINAL, dict(other, checks={"n": 7}), fields)
    assert not workload_records.compare(ORIGINAL, dict(other, results={"elapsed_seconds": 1}), fields)
    for bad in (True, None, -1, float("nan"), "unknown", {}):
        assert not workload_records.compare(ORIGINAL, dict(other, execution=dict(threads=1, elapsed_seconds=bad)), fields)
