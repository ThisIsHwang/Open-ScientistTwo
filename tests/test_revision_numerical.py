from contextlib import closing
import json
import shutil
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.models import AgentResult
from scientisttwo.revision.extension import authorize_extension, verify_extension, expanded
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.numeric import Audit, NumericalMismatch, changed_numbers, discrepancies
from scientisttwo.revision.stages import experiment_cycle, revise
from scientisttwo.revision.workflow import bind
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project


def link(**overrides):
    return dict(dict(line=5, literal="0.345", evidence_id="result", pointer="/results/0", scale="identity"), **overrides)


@pytest.mark.parametrize("change", [dict(literal="0.34"), dict(evidence_id="other"), dict(line=4),
                                    dict(pointer="/results/1"), dict(pointer="/results/-1"),
                                    dict(pointer="/results/2"), dict(scale="percent")])
def test_independent_value_grounding_rejects_broken_links(change):
    audit = Audit(links=[link(**change)], context_only=[], issues=[])
    assert discrepancies({5: "Gain 0.345"}, {"result": {"results": [0.34512, -0.34512, True]}}, audit)


def test_repeated_cell_rounding_pointer_and_percent():
    lines = changed_numbers("heading\nold", "heading\n−3.5 & −3.5")
    target = link(line=2, literal="-3.5", pointer="/a~1b/0", scale="percent")
    audit = Audit(links=[target], context_only=[], issues=[])
    values = {"result": {"a/b": [-.0346]}}
    assert discrepancies(lines, values, audit)
    audit.links *= 2
    assert not discrepancies(lines, values, audit)
    audit.issues.append("Swapped groups")
    assert discrepancies(lines, values, audit)


def test_compile_then_check_then_correct_before_review_and_replay(project, tmp_path):
    calls = []
    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "draft_enhancer":
            first = len(calls) == 1
            if not first:
                assert "disagrees" in inputs["previous_attempt"]["problem"]
            text = "We measured the following outcome across the complete population " + ("0.543" if first else "0.345")
            payload = dict(edits=[dict(start_line=5, end_line=5, replacement=text)],
                           evidence_used=["result"], response_to_review="test")
        else:
            assert role == "numerical_auditor" and inputs["binding"]["pdf"]
            payload = dict(links=[link(literal=inputs["changed_lines"][0]["literals"][0])], context_only=[], issues=[])
        return AgentResult(model=project.config.model, synthetic=True, backend="test", payload=payload, usage={})

    def compile_paper(tex, seconds):
        calls.append("compile")
        return tex.encode()

    with closing(Store(tmp_path / "campaign")) as store:
        bind(store, project, False, verify_numbers=True)
        def run():
            backend = SimpleNamespace(invoke=invoke, synthetic=True)
            worker = SimpleNamespace(compile=compile_paper)
            return revise(Ledger(store, project.config, backend), project, worker, store.root, "round-000",
                          project.tex, {}, None, [dict(id="result", valid=True, measured={"results": [.34512]})], "")
        result = run()
        assert "0.345" in result[0] and run() == result
        assert calls == ["draft_enhancer", "compile", "numerical_auditor"] * 2
        assert not json.loads((store.root / "numbers-0.json").read_text())["passed"]
        assert json.loads((store.root / "numbers-1.json").read_text())["passed"]


def test_expand_only_on_exact_failed_coder_and_preserve_history(project, tmp_path):
    folder = project.root / "extended-materials"
    shutil.copytree(project.data, folder)
    (folder / "SUPPLEMENT.md").write_text("New archive")
    extra = folder / "measurements.csv"
    extra.write_text("value\n7")
    diagnostic = dict(diagnostic_categories=["network"], event_error_codes=[],
                      stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    calls = []
    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "rebuttal_planner":
            payload = dict(tasks=[dict(question="?", design="test", files=[])], limitations="test")
        elif role == "rebuttal_coder":
            if "additional_materials" not in inputs:
                raise BackendError("Codex exited with status 1; response discarded; " + json.dumps(diagnostic, sort_keys=True))
            assert "measurements.csv" in inputs["all_paths"]
            payload = dict(code="# Synthetic program with supplement", rationale="test", additional_files=[])
        else:
            assert role == "experiment_critic" and inputs["additional_materials"] == "New archive"
            payload = dict(valid=True, explanation="Verified")
        return AgentResult(model=project.config.model, synthetic=True, backend="test", payload=payload, usage={})

    class Worker:
        inputs = project
        def experiment(self, code, seconds):
            assert self.inputs.data == folder
            return dict(ok=True, source=digest(code.encode()), output={"results": [7]})

    with closing(Store(tmp_path / "campaign")) as store:
        bind(store, project, False)
        def run():
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.extension = verify_extension(store, project, verify_operations(store))
            return experiment_cycle(ledger, project, Worker(), store.root, "round-000", project.tex, {}, None, [])
        with pytest.raises(BackendError):
            run()
        old = verify_operations(store)
        deadline = store.get("live_deadline")
        path = tmp_path / "receipt.json"
        def confirm(d):
            path.write_text(json.dumps(dict(operation=old[-1]["key"], diagnostic=d)))
            authorize_extension(store, project, old, path)
        with pytest.raises(IntegrityError):
            confirm(dict(diagnostic, stdout_sha256="c" * 64))
        confirm(diagnostic)
        assert run() == run()
        after = verify_operations(store)
        assert after[:len(old)] == old and after[len(old)]["key"].endswith("/attempt-1/code/0")
        assert store.get("live_deadline") == deadline
        assert len(calls) == 4 and project.data != folder
        with pytest.raises(IntegrityError):
            confirm(diagnostic)
        extra.write_text("value\n9")
        with pytest.raises(IntegrityError):
            run()
        (folder / "example.py").write_text("changed")
        with pytest.raises(IntegrityError):
            expanded(project)


@pytest.mark.parametrize("case", ["correct", "overflow", "wrong", "unchanged", "erase"])
def test_fitted_numbers_require_distinct_verified_correction(project, tmp_path, monkeypatch, case):
    calls = []
    project.config = project.config.model_copy(update={"pages": 1})
    line = "We measured the following outcome across the complete population "
    fitted = project.tex.replace("Initial missing evidence.", line + "0.543")
    monkeypatch.setattr("scientisttwo.revision.stages.fit", lambda *args: (fitted, fitted.encode()))

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "draft_enhancer":
            value = "0.543"
            if "issues" in inputs:
                assert "disagrees" in inputs["issues"][0]
                attempt = int(bool(inputs["previous_attempt"]))
                value = {"correct": "0.345", "wrong": ["0.222", "0.333"][attempt],
                         "erase": "unreported", "overflow": ["0.888", "0.345"][attempt],
                         "unchanged": "0.543"}[case]
            payload = dict(edits=[dict(start_line=5, end_line=5, replacement=line + value)],
                           evidence_used=["result"], response_to_review="test")
        else:
            assert role == "numerical_auditor"
            payload = dict(links=[link(literal=inputs["changed_lines"][0]["literals"][0])], context_only=[], issues=[])
        return AgentResult(model=project.config.model, synthetic=True, backend="test", payload=payload, usage={})

    def compile_paper(tex, seconds):
        calls.append("compile")
        if "0.543" in tex or "0.888" in tex:
            raise ValueError("Compiled 2 pages, require 1. Rebalance the text.")
        return tex.encode()

    with closing(Store(tmp_path / "campaign")) as store:
        bind(store, project, False, verify_numbers=True)

        def run(replay=False):
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.replay = replay
            return revise(ledger, project, SimpleNamespace(compile=compile_paper), store.root, "round-000",
                          project.tex, {}, None, [dict(id="result", valid=True, measured={"results": [.34512]})], "")

        if case in {"correct", "overflow"}:
            result = run()
            before = calls[:]
            assert "0.345" in result[0] and run(True) == result
            assert calls.count("numerical_auditor") == 2
        else:
            error, message = ((NumericalMismatch, "disagrees") if case == "wrong"
                              else (RuntimeError, "No new review"))
            with pytest.raises(error, match=message):
                run()
            before = calls[:]
            with pytest.raises(error, match=message):
                run(True)
            assert calls.count("numerical_auditor") == (3 if case == "wrong" else 1)
        assert before == calls
        assert not json.loads((store.root / "numbers-fit.json").read_text())["passed"]


@pytest.mark.parametrize("bad", [False, True])
def test_last_overflow_refits_with_independent_numeric_audit(project, tmp_path, bad):
    from scientisttwo.revision.stages import correct_fitted

    project.config = project.config.model_copy(update={"pages": 1})
    calls = []
    long = "This finding is measured with care. " * 6
    short = "This finding is measured with care. " * 4
    fitted = project.tex.replace("Initial missing evidence.", "\\section{Test}\n" + long + "0.543")
    result = "0.111" if bad else "0.345"
    def invoke(role, inputs, schema):
        calls.append(role)
        if "blocks" in inputs:
            assert inputs["blocks"][0]["text"] == long + result
            payload = dict(alternatives=[dict(line=6, text=short + result)])
        elif role == "draft_enhancer":
            value = result if inputs["previous_attempt"] else "0.999"
            payload = dict(edits=[dict(start_line=6, end_line=6, replacement=long + value)],
                           evidence_used=["result"], response_to_review="test")
        else:
            assert role == "numerical_auditor"
            payload = dict(links=[link(line=6, literal=result)], context_only=[], issues=[])
        return AgentResult(model=project.config.model, synthetic=True, backend="test", payload=payload, usage={})

    def compile_paper(tex, seconds):
        if long in tex:
            raise ValueError("Compiled 2 pages, require 1. Rebalance the text.")
        return tex.encode()

    with closing(Store(tmp_path / "campaign")) as store:
        bind(store, project, False, verify_numbers=True)
        saved = store.root / "page-fit-selected.json"
        saved.write_text("original")
        for replay in (False, True):
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.replay = replay
            args = (ledger, project, SimpleNamespace(compile=compile_paper), store.root, "round-000",
                    project.tex, fitted, fitted.encode(), [dict(id="result", valid=True, measured={"results": [.34512]})],
                    ["mismatch"])
            if bad:
                with pytest.raises(NumericalMismatch):
                    correct_fitted(*args)
            else:
                assert short + result in correct_fitted(*args)[0]
            assert (store.root / "correction-page-fit-selected.json").exists()
            assert saved.read_text() == "original"
        assert calls == ["draft_enhancer"] * 3 + ["numerical_auditor"]


@pytest.mark.parametrize("postfit", [False, True])
def test_writer_can_recover_after_four_distinct_compilation_problems(project, tmp_path, postfit):
    from scientisttwo.revision.stages import correct_fitted

    calls = []
    def invoke(role, inputs, schema):
        assert role == "draft_enhancer"
        calls.append(role)
        if len(calls) > 1:
            assert inputs["previous_attempt"]["problem"] == f"Layout problem {len(calls) - 1}"
        body = "We measured the following outcome across the entire population " + "after review " * len(calls) + "5."
        payload = dict(edits=[dict(start_line=5, end_line=5, replacement=body)],
                       evidence_used=["result"], response_to_review="corrected")
        return AgentResult(model=project.config.model, synthetic=True, backend="test", payload=payload, usage={})

    def compile_paper(tex, seconds):
        if len(calls) <= 4:
            raise ValueError(f"Layout problem {len(calls)}")
        return tex.encode()

    with closing(Store(tmp_path / "study")) as store:
        bind(store, project, False)
        def run(replay):
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.replay = replay
            args = (ledger, project, SimpleNamespace(compile=compile_paper), store.root, "round-000", project.tex)
            evidence = [dict(id="result", valid=True, measured={"results": [5]})]
            if postfit:
                return correct_fitted(*args, project.tex.replace("Initial", "Fit 6"), b"fitted", evidence, ["Wrong"])
            return revise(*args, {}, None, evidence, "")
        result = run(False)
        assert result == run(True)
        assert len(calls) == 5
