from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import coe, screening, workflow
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.numeric import NumericalMismatch, grouped_literals
from scientisttwo.revision.reconcile import recover
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project


def test_grouped_literature_values_preserve_sign_and_precision():
    assert grouped_literals("−1,234.56 +2{,}000 3, 456 0.3,0.5") == ["-1234.56", "+2000", "3", "456", "0.3", "0.5"]


@pytest.mark.parametrize("case", ["pass", "claim", "source", "spec", "critic", "context",
                                  "resolved", "unresolved", "regressed", "fitted", "diagnose"])
def test_derived_evidence_is_screened_verified_and_replayed(project, tmp_path, case):
    calls = []
    if case == "fitted":
        project.config = project.config.model_copy(update={"pages": 1})
    name = "round-000/reconcile/task-1"
    parent = project.tex
    failed = parent.replace("Initial missing evidence.", "Findings show 44.")
    failure = NumericalMismatch(["Missing scalar."], failed, failed.encode())
    evidence = [dict(id="original", valid=True, measured={"results": [2400]})]

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "numerical_auditor" and "initial" in inputs:
            payload = dict(original=[dict(issue=1, disposition="open", reason="still unsupported")],
                           remaining=[dict(issue=1, original_ids=[1], kind="scope", diagnosis="scope",
                                           earlier_id="", pointer="")])
        elif role == "rebuttal_planner" and "findings" in inputs:
            payload = dict(findings=[dict(issue=1, category="interpretation", lines=[5], action="correct")],
                           checks=[])
        elif role == "numerical_auditor" and "revised" in inputs:
            payload = dict(decisions=[dict(issue=1, resolved=case != "unresolved", explanation="verified")],
                           regressions=["missing context"] if case == "regressed" else [])
        elif role == "rebuttal_planner":
            payload = dict(tasks=[dict(question="Half", design="Divide", files=[])], limitations="derived")
        elif role == "rebuttal_coder":
            assert inputs["verified_inputs"] == {"original": {"results": [2400]}}
            payload = dict(code="print(verified_inputs['original']['results'][0] / 2)",
                           rationale="derived", additional_files=[])
        elif role == "paper_rules":
            payload = dict(supported=True, reason="check", corrections=["invalid"] if case == "spec" else [])
        elif role == "experiment_critic":
            payload = dict(valid=case != "critic", explanation="Derived from original inputs")
        elif role == "draft_enhancer" and "eligible_lines" in inputs:
            payload = dict(alternatives=[dict(line=5, text="Derived half in units is 1,200." + " Details." * 9)])
        elif role == "draft_enhancer":
            text = "Derived half in units is 1,200." + " Details." * calls.count(role)
            if case == "fitted" and calls.count(role) > 3:
                text += " Excess." * 10
            payload = dict(edits=[dict(start_line=5, end_line=5, replacement=text)],
                           evidence_used=["original", name], response_to_review="Corrected")
        else:
            assert role == "numerical_auditor"
            assert inputs["changed_lines"][0]["literals"] == ["1200"]
            assert inputs["parent_manuscript"] == parent
            link = dict(line=5, literal="1200", evidence_id=name, pointer="/results/half", scale="identity")
            payload = dict(issues=[], links=[link], context_only=[])
            if case == "context":
                payload.update(links=[], context_only=[dict(line=5, literals=["1200"], explanation="context")])
            if case in ("claim", "diagnose") or (case in ("resolved", "unresolved", "regressed", "fitted", "diagnose")
                                   and calls.count("draft_enhancer") <= 3):
                payload["issues"].append("Unsupported conclusion")
            if case == "source":
                link["pointer"] = "/missing"
        return AgentResult(model=project.config.model, backend="test", synthetic=True, payload=payload, usage={})

    def execute(code, seconds):
        calls.append("worker")
        assert '2400' in code and "verified_inputs = json.loads" in code
        return dict(source=digest(code.encode()), ok=True, code=0,
                    output=dict(results=dict(half=1200), checks={"inputs": True}))

    with closing(Store(tmp_path / "out")) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        hist = screening.enable(store, [])
        from scientisttwo.revision.reconcile import STOP
        from scientisttwo.revision.recovery import inspect_run
        folder = store.root / "round-000"
        folder.mkdir()
        store.set("round-000/verdict", store.put_json({"test": True}))

        def compile_fixture(tex, seconds):
            if "Excess." in tex:
                raise ValueError("Compiled 2 pages, require 1. Rebalance the text.")
            return tex.encode()

        def run(replay=False):
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.historical, ledger.replay = hist, replay
            return recover(ledger, project, SimpleNamespace(inputs=project, experiment=execute,
                           compile=compile_fixture), folder, "round-000", parent,
                           evidence, failure)
        if case == "pass":
            result = run()
            assert result[2][-1]["id"] == name and len(evidence) == 1
            before = calls[:]
            assert run(True) == result and before == calls
            store.set("round-000/revision", store.put_json(dict(evidence=store.put_json(result[2][1:]))))
            assert next(coe._retained(store, verify_operations(store), 1))[0] == name
            failure.candidate += "tampered"
            with pytest.raises(IntegrityError, match="Published output changed"):
                run(True)
        else:
            with pytest.raises(RuntimeError, match="No successful|Reconciliation exhausted"):
                run()
            if case in {"spec", "critic"}:
                assert "draft_enhancer" not in calls
                assert not store.get(STOP)
            else:
                summary = inspect_run(project, store.root)
                assert summary["state"] == "reconciliation_exhausted"
                assert summary["action"] == "inspect_amendments"
                before = calls[:]
                with pytest.raises(RuntimeError, match="Reconciliation exhausted"):
                    run(True)
                assert before == calls
                assert summary["can_resolve_numbers"]
                if case in ("resolved", "unresolved", "regressed", "fitted", "diagnose"):
                    from scientisttwo.revision.resolve import boundary
                    original = verify_operations(store)
                    boundary(store, original, activating=True)
                    with pytest.raises(IntegrityError):
                        boundary(store, original, activating=True)
                    if case in ("resolved", "fitted"):
                        result = run()
                        assert len(result[2]) == 2
                        after = calls[:]
                        assert run(True) == result and calls == after
                        assert inspect_run(project, store.root)["resolution_bound"]
                        assert not any(r.startswith("peer_") for r in calls)
                    else:
                        with pytest.raises(RuntimeError, match="resolution exhausted"):
                            run()
                        assert inspect_run(project, store.root)["state"] == "numeric_resolution_exhausted"
                        assert not (folder / "reconcile/accepted.json").exists()
                        if case == "diagnose":
                            from scientisttwo.revision.findings import diagnose
                            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
                            summary = diagnose(ledger)
                            assert summary["original"] == {"open": 1}
                            after = calls[:]
                            assert diagnose(ledger) == summary and calls == after
                            status = inspect_run(project, store.root)
                            assert status["state"] == "numeric_resolution_exhausted"
                            assert status["comparison_recorded"]
                            (folder / "reconcile/resolution/comparison.json").write_text("{}")
                            with pytest.raises(IntegrityError, match="comparison"):
                                inspect_run(project, store.root)
                    assert verify_operations(store)[:len(original)] == original
                    assert calls.count("worker") == 1
                    with pytest.raises(IntegrityError):
                        boundary(store, [dict(original[0], seconds=999)] + original[1:])
                    return
                (folder / "reconcile/edits-2.json").write_text("{}")
                with pytest.raises(IntegrityError, match="reconciliation stop"):
                    inspect_run(project, store.root)
            assert not (folder / "reconcile/accepted.json").exists()
        assert not any(r.startswith("peer_") for r in calls)


@pytest.mark.parametrize("split", [False, True, "network"])
def test_compact_coder_needs_explicit_discard_and_keeps_original_task(project, tmp_path, split):
    from scientisttwo.backends import BackendError
    from scientisttwo.revision.dispatch import confirm_discard, confirm_network_discard
    from scientisttwo.revision.ledger import confirm_timeout
    from scientisttwo.revision.stages import Plan, run_plan

    config = project.config.model_copy(update={"model_seconds": 0})
    diag = dict(diagnostic_categories=["network"], event_error_codes=[],
                stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    attempts = []
    executed = []
    original = {"prior": {"results": [45]}}
    plan = Plan(tasks=[dict(question="Recalculate", design="Check", files=[])], limitations="Prior")
    common = dict(scope="Check all", manuscript="paper", archive_notes="notes", verified_inputs=original,
                  issues=["missing evidence"], all_paths=["example.py"])

    def invoke(role, inputs, schema):
        if role == "rebuttal_planner":
            assert split and inputs["task"] == plan.tasks[0].model_dump()
            payload = dict(parts=[dict(objective="Half", files=["example.py"], evidence_ids=["prior"])] * 2)
        elif "assigned" in inputs:
            assert inputs["selected_inputs"] == original and inputs["files"] == attempts[-1]["files"]
            payload = dict(body="return dict(results=[1], checks=[True], limitations=[])")
        elif role == "rebuttal_coder":
            attempts.append(inputs)
            if len(attempts) == 1:
                payload = dict(code="# Need source material", rationale="source", additional_files=["example.py"])
            elif len(attempts) == 4 and split == "network":
                raise BackendError("Codex exited with status 1; response discarded; " + json.dumps(diag, sort_keys=True))
            elif len(attempts) <= 3 + bool(split):
                raise BackendError("Codex invocation timed out. Response discarded.")
            else:
                payload = dict(code="# Synthetic reconciliation", rationale="test", additional_files=[])
        else:
            assert role == "experiment_critic"
            payload = dict(valid=True, explanation="ok")
        return AgentResult(model=config.model, backend="test", synthetic=True, payload=payload, usage={})

    def execute(code, seconds):
        executed.append(code)
        return dict(source=digest(code.encode()), ok=True, code=0, output=dict(results=[1]))

    with closing(Store(tmp_path / "run")) as store:
        store.set("revision/input", store.put_json(dict(project=dict(config=config.model_dump()))))
        def run(replay=False):
            ledger = Ledger(store, config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.replay = replay
            return run_plan(ledger, project, SimpleNamespace(experiment=execute), store.root,
                            "round-000/reconcile", plan, common, verified=original)

        with pytest.raises(BackendError, match="timed out"):
            run()
        rows = verify_operations(store)
        with pytest.raises(IntegrityError):
            confirm_discard(store, rows, rows[-1]["key"], vars(config))
        confirm_timeout(store, rows[-1]["key"])
        with pytest.raises(BackendError, match="timed out"):
            run()
        before = verify_operations(store)
        with pytest.raises(BackendError, match="Blocked"):
            run()
        confirm_discard(store, before, before[-1]["key"], vars(config))
        if split:
            with pytest.raises(BackendError, match="discarded"):
                run()
            compact = verify_operations(store)
            with pytest.raises(BackendError, match="Blocked"):
                run()
            if split == "network":
                path = tmp_path / "network.json"
                def confirm(diagnostic):
                    path.write_text(json.dumps(dict(operation=compact[-1]["key"], diagnostic=diagnostic)))
                    confirm_network_discard(store, compact, path)
                with pytest.raises(IntegrityError):
                    confirm(dict(diag, stderr_sha256="c" * 64))
                with pytest.raises(IntegrityError):
                    confirm(dict(diag, diagnostic_categories=["auth"]))
                confirm(diag)
            else:
                confirm_discard(store, compact, compact[-1]["key"], vars(config))
        expected = run()
        assert expected == run(True) and len(executed) == 1
        if split:
            assert "def _part_1(" in executed[0] and "copy.deepcopy(verified_inputs)" in executed[0]
            compile(executed[0], "fixture", "exec")
        assert len(attempts) == 4 and attempts[1] == attempts[2]
        assert "manuscript" not in attempts[-1] and "archive_notes" not in attempts[-1]
        for field in ("task", "scope", "verified_inputs", "issues", "files", "all_paths", "previous"):
            assert attempts[-1][field] == attempts[2][field]
        after = verify_operations(store)
        assert after[:len(before)] == before
        assert after[len(before)]["key"].endswith("/attempt-2/code/0")


def test_controller_header_and_generated_body_are_distinct_on_new_requests(tmp_path):
    from scientisttwo.revision.stages import bind_operands
    from scientisttwo.store import canonical

    with closing(Store(tmp_path / "out")) as store:
        values = {"trial": [3]}
        body = "verified_inputs = {}\n"
        task = {}
        code = bind_operands(store, "check", values, body, task)
        origin = task["operand_origin"]
        assert origin["header_sha256"] == digest(code.removesuffix(body).encode())
        assert origin["body_sha256"] == digest(body.encode())
        for old in (True, False):
            saved = dict(verified_inputs=digest(canonical(values))) if old else task
            store.set("request/experiment/check", store.put_json(dict(task=saved)))
            replay = {}
            assert bind_operands(store, "check", values, body, replay) == code
            assert replay == saved


@pytest.mark.parametrize("stdout,problem", [
    ("x" * 40001, "exceeds 40000"), ("unexpected stdout", "one valid"),
    ('{"results":{}}', "nonempty"), ('{"results":[1],"checks":[1]}', None)])
def test_worker_distinguishes_invalid_outputs_without_publishing_them(project, monkeypatch, stdout, problem):
    from scientisttwo.process import ProcessResult
    from scientisttwo.revision.sandbox import Worker

    worker = Worker(project)
    monkeypatch.setattr(worker, "run", lambda *args: ProcessResult(0, stdout, "", 1))
    result = worker.experiment("test", 1)
    if problem:
        assert not result["ok"] and problem in result["error"] and "output" not in result
    else:
        assert result["ok"] and result["output"] == json.loads(stdout)


@pytest.mark.parametrize("outcome", ["ok", "timeout", "exhausted"])
def test_section_fit_returns_to_remaining_amendment_slots(project, tmp_path, monkeypatch, outcome):
    from scientisttwo.revision import reconcile
    from scientisttwo.revision.fit import SectionFitExhausted

    project.config = project.config.model_copy(update={"pages": 1})
    parent = project.tex
    failed = parent.replace("Initial missing evidence.", "Reported 44.")
    failure = NumericalMismatch(["Missing scalar."], failed, failed.encode())
    name = "round-000/reconcile/task-1"
    calls = []

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "draft_enhancer":
            if len(calls) > 1:
                assert inputs["previous_attempt"]["fitting_draft_characters"] == len(failed)
            text = ("Long draft " * len(calls) + "6." if outcome == "exhausted" or len(calls) == 1
                    else "Corrected value 6.")
            payload = dict(edits=[dict(start_line=5, end_line=5, replacement=text)],
                           evidence_used=[name], response_to_review="Corrected")
        else:
            assert role == "numerical_auditor"
            payload = dict(links=[dict(line=5, literal="6", evidence_id=name, pointer="/results/x",
                                       scale="identity")], context_only=[], issues=[])
        return AgentResult(model=project.config.model, backend="test", synthetic=True, payload=payload, usage={})

    def compile_paper(tex, seconds):
        if "Long draft" in tex:
            raise ValueError("Compiled 2 pages, require 1. Rebalance the text.")
        return tex.encode()

    def reject(*args, **kwargs):
        if outcome == "timeout":
            raise RuntimeError("Compilation timed out")
        raise SectionFitExhausted()

    monkeypatch.setattr(reconcile, "section_fit", reject)
    with closing(Store(tmp_path / "store")) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
        args = (ledger, project, SimpleNamespace(compile=compile_paper), store.root, "round-000", parent,
                failure, [dict(id=name, valid=True, measured=dict(results=dict(x=6)))], "")
        if outcome == "ok":
            result = reconcile._amend(*args)
            ledger.replay = True
            assert reconcile._amend(*args) == result
            assert calls == ["draft_enhancer", "draft_enhancer", "numerical_auditor"]
        else:
            with pytest.raises(RuntimeError, match="timed out" if outcome == "timeout" else "exhausted"):
                reconcile._amend(*args)
            assert calls == ["draft_enhancer"] * (1 if outcome == "timeout" else 3)
