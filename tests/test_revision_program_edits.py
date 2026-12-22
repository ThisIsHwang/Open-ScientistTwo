import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.models import AgentResult
from scientisttwo.revision.dispatch import confirm_discard, confirm_network_discard
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.stages import Edit, ProgramEdits, edit_program, experiment_cycle
from scientisttwo.store import Store, IntegrityError, digest
from test_existing_revision import project as project


@pytest.mark.parametrize("start,end", [(2, 1), (1, 5), (1, 2), (2, 2)])
def test_bad_source_ranges_rejected(start, end):
    proposal = ProgramEdits(edits=[Edit(start_line=2, end_line=2, replacement="# changed"),
                                   Edit(start_line=start, end_line=end, replacement="# also changed")],
                            rationale="Synthetic")
    with pytest.raises(ValueError):
        edit_program("# first line\n# second line", proposal)


@pytest.mark.parametrize("network", [False, True])
def test_rewrite_exhaustion_consumes_slot_and_fresh_edits_must_execute_and_pass(project, tmp_path, monkeypatch, network):
    calls, programs = [], []
    diagnostic = dict(diagnostic_categories=["network"], event_error_codes=[],
                      stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    code = "# Synthetic program\n# needs a repair"
    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "rebuttal_planner":
            payload = dict(tasks=[dict(question="test?", design="test", files=[])], limitations="test")
        elif role == "rebuttal_coder" and "program" in inputs:
            assert inputs["problem"] == "please fix"
            assert inputs["source"] == digest(code.encode())
            payload = dict(edits=[dict(start_line=2, end_line=2, replacement="# fixed")], rationale="test")
        elif role == "rebuttal_coder" and inputs["previous"]:
            if calls.count(role) < 5:
                raise BackendError("Codex reported a failed turn")
            if network:
                raise BackendError("Codex reported a failed turn; " + json.dumps(diagnostic, sort_keys=True))
            raise BackendError("Codex invocation timed out. Response discarded.")
        elif role == "rebuttal_coder":
            payload = dict(code=code, rationale="test", additional_files=[])
        else:
            assert role == "experiment_critic"
            payload = dict(valid=len(programs) == 2, explanation="please fix")
        return AgentResult(payload=payload, synthetic=True, backend="fixture", model=project.config.model,
                           usage={"input_tokens": 2, "output_tokens": 1})

    def experiment(source, seconds):
        programs.append(source)
        return dict(ok=True, source=digest(source.encode()), output={"results": [len(programs)]})

    monkeypatch.setattr("scientisttwo.revision.ledger.time.sleep", lambda _: None)
    config = project.config.model_copy(update={"model_seconds": 0})
    worker = SimpleNamespace(invoke=invoke, synthetic=True, experiment=experiment)
    with closing(Store(tmp_path / "campaign")) as store:
        store.set("revision/input", store.put_json(dict(project=dict(config=config.model_dump()))))
        def cycle():
            return experiment_cycle(Ledger(store, config, worker), project, worker, store.root, "round-000",
                                    project.tex, {}, None, [])
        with pytest.raises(BackendError, match="failed turn" if network else "timed out"):
            cycle()
        before = verify_operations(store)
        with pytest.raises(BackendError, match="attempts exhausted" if network else "Blocked"):
            cycle()
        with pytest.raises(IntegrityError):
            confirm_discard(store, before, "other", vars(config))
        receipt = tmp_path / "receipt.json"
        def confirm(operation, detail):
            receipt.write_text(json.dumps(dict(operation=operation, diagnostic=detail)))
            confirm_network_discard(store, before, receipt)

        op = before[-1]["key"]
        with pytest.raises(IntegrityError):
            confirm(before[-2]["key"], diagnostic)
        with pytest.raises(IntegrityError):
            confirm(op, dict(diagnostic, stdout_sha256="c" * 64))
        with pytest.raises(IntegrityError):
            confirm(op, dict(diagnostic, diagnostic_categories=["network", "auth"]))
        if network:
            with pytest.raises(IntegrityError):
                confirm_discard(store, before, op, vars(config))
            confirm(op, diagnostic)
        else:
            with pytest.raises(IntegrityError):
                confirm(op, diagnostic)
            confirm_discard(store, before, op, vars(config))
        evidence, _ = cycle()
        assert cycle()[0] == evidence
        assert evidence[0]["valid"] and evidence[0]["measured"] == {"results": [2]}
        assert programs == [code, "# Synthetic program\n# fixed"]
        assert calls.count("rebuttal_coder") == 6 and calls.count("experiment_critic") == 2
        after = verify_operations(store)
        assert after[:len(before)] == before and after[len(before)]["key"].endswith("attempt-2/edits/0")
