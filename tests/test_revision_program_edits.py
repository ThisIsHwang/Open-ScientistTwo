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


@pytest.mark.parametrize("network,dispatch", [(False, 0), (False, 1), (False, 2), (False, 3), (True, 3)])
def test_rewrite_consumes_slot_and_fresh_edits_must_execute_and_pass(project, tmp_path, monkeypatch, network, dispatch):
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
            if calls.count(role) < 2 + dispatch:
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
        if dispatch < 3:
            from scientisttwo.revision.dispatch import can_edit, _action, discarded_rewrite
            from scientisttwo.store import canonical
            row = before[-1]
            req = store.json(store.get("request/" + op))
            assert can_edit(store, row, req)
            assert not discarded_rewrite(row, req, store.json(row["result_ref"]), vars(config), include_optional=False)
            for changed in [dict(task={"question": "different"}), dict(previous=dict(
                    code="wrong", execution=dict(source=digest(b"wrong"), ok=False)))]:
                other = dict(req, inputs=dict(req["inputs"], **changed))
                with pytest.raises(IntegrityError, match="previous execution"):
                    _action(store, dict(row, request_hash=digest(canonical(other))), other)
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
        assert calls.count("rebuttal_coder") == 3 + dispatch and calls.count("experiment_critic") == 2
        after = verify_operations(store)
        assert after[:len(before)] == before and after[len(before)]["key"].endswith("attempt-2/edits/0")


@pytest.mark.parametrize("error", ["turn", "exit", "timeout"])
@pytest.mark.parametrize("requests", [0, 2])
def test_no_parent_consumes_slot_preserves_plan_and_replays_once(project, tmp_path, monkeypatch, error, requests):

    diagnostic = dict(diagnostic_categories=["network"], event_error_codes=[],
                      stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    detail = json.dumps(diagnostic, sort_keys=True)
    messages = {"turn": "Codex reported a failed turn; " + detail,
                "exit": "Codex exited with status 1; response discarded; " + detail,
                "timeout": "Codex invocation timed out. Response discarded."}
    calls, attempts, executions = [], [], []
    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "rebuttal_planner":
            payload = dict(tasks=[dict(question="Which?", design="Full evaluation", files=[])], limitations="")
        elif role == "rebuttal_coder":
            attempts.append(inputs)
            n = len(attempts) - requests
            if n <= 0:
                payload = dict(code="# Request additional files", rationale="source", additional_files=["example.py"])
            elif n <= 4:
                raise BackendError(messages["turn" if n < 4 else error])
            else:
                payload = dict(code="# New complete synthetic program", rationale="new", additional_files=[])
        else:
            assert role == "experiment_critic"
            payload = dict(valid=True, explanation="Checked")
        return AgentResult(payload=payload, synthetic=True, backend="fixture", model=project.config.model, usage={})

    def experiment(source, seconds):
        executions.append(source)
        return dict(ok=True, source=digest(source.encode()), output={"results": [7]})

    monkeypatch.setattr("scientisttwo.revision.ledger.time.sleep", lambda _: None)
    config = project.config.model_copy(update={"model_seconds": 0})
    worker = SimpleNamespace(invoke=invoke, synthetic=True, experiment=experiment)
    with closing(Store(tmp_path / "campaign")) as store:
        store.set("revision/input", store.put_json(dict(project=dict(config=config.model_dump()))))
        def cycle():
            return experiment_cycle(Ledger(store, config, worker), project, worker, store.root, "round-000",
                                    project.tex, {}, None, [])
        with pytest.raises(BackendError):
            cycle()
        before = verify_operations(store)
        op = before[-1]["key"]
        assert op.endswith(f"attempt-{requests}/code/3")
        assert not executions
        deadline = store.get("live_deadline")
        if error == "timeout":
            confirm_discard(store, before, op, vars(config))
        else:
            path = tmp_path / "receipt.json"
            path.write_text(json.dumps(dict(operation=op, diagnostic=diagnostic)))
            confirm_network_discard(store, before, path)
        result = cycle()
        assert result == cycle()
        assert result[0][0]["measured"] == {"results": [7]}
        assert calls.count("experiment_critic") == calls.count("rebuttal_planner") == 1
        assert len(attempts) == requests + 5 and len(executions) == 1
        assert attempts[-1]["instruction"].endswith(f"Attempt {requests + 2} of 4.")
        def context(d):
            return {k: v for k, v in d.items() if k != "instruction"}
        assert context(attempts[-1]) == context(attempts[-2])
        assert store.get("live_deadline") == deadline
        after = verify_operations(store)
        assert after[:len(before)] == before and after[len(before)]["key"].endswith(f"attempt-{requests+1}/code/0")


def test_program_discard_requires_remaining_slot_and_matching_parent():
    from scientisttwo.revision.dispatch import _next_program
    row = dict(key="model/round-004/task-2/attempt-2/code/3", kind="model", status="failed")
    payload = dict(task={"design": "fixed"}, previous={"archive_update": "frozen"}, files={})
    request = dict(role="rebuttal_coder", inputs=payload)
    assert _next_program(row, request) == "generate"
    for change in [dict(status="running"), dict(status="success"), dict(kind="experiment"),
                   dict(key=row["key"].replace("attempt-2", "attempt-3")),
                   dict(key=row["key"].replace("code/3", "code/2")),
                   dict(key=row["key"].replace("code/", "edits/"))]:
        assert _next_program(dict(row, **change), request) is None
    assert _next_program(row, dict(request, role="paper_meta")) is None
    for previous in [dict(code="unverified"), dict(execution={}), dict(critique="reject"),
                     dict(code="wrong", execution=dict(source=digest(b"other"), ok=False))]:
        assert _next_program(row, dict(request, inputs=dict(payload, previous=previous))) is None
    method = dict(row, key="model/round-004/method/comparison-1/code/3")
    engineer = dict(role="full_set_engineer", inputs=dict(plan={"fixed": True}, previous={}, files={}))
    assert _next_program(method, engineer) == "generate"
    assert _next_program(dict(method, key="model/round-004/method/comparison-3/code/3"), engineer) is None


@pytest.mark.parametrize("slot,dispatch,timeout", [
    (1, 0, True), (1, 2, True), (2, 0, True), (2, 2, True), (3, 3, True), (3, 3, False)])
def test_assembly_after_discard(project, tmp_path, monkeypatch, timeout, slot, dispatch):
    from scientisttwo.revision.dispatch import _action, can_split, discarded_rewrite
    from scientisttwo.revision.screening import enable
    from scientisttwo.revision.stages import Plan, run_plan

    diag = dict(diagnostic_categories=["network"], event_error_codes=[],
                stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    error = "Codex reported a failed turn; " + json.dumps(diag, sort_keys=True)
    config = project.config.model_copy(update={"model_seconds": 0})
    task = dict(question="test?", design="fixed population", files=["example.py"])
    plan = Plan(tasks=[task], limitations="fixture")
    common = dict(manuscript=project.tex, all_paths=sorted(project.files),
                  author_requirements=config.author_guidelines, review={"question": "test?"})
    calls, attempts, executions = [], [], []

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "rebuttal_planner":
            assert inputs["task"] == task and inputs["all_paths"] == common["all_paths"]
            assert inputs["scope"]["requirements"] == config.author_guidelines
            payload = dict(parts=[dict(objective=f"control {n}", files=["example.py"], evidence_ids=[])
                                  for n in range(2)])
        elif role == "rebuttal_coder" and "assigned" in inputs:
            assert inputs["task"] == task and inputs["files"] == {"example.py": "x = 1"}
            payload = dict(body="return dict(results=[1], checks=[True], limitations=[])")
        elif role == "rebuttal_coder":
            attempts.append(inputs)
            if len(attempts) == slot + dispatch + 1 and timeout:
                raise BackendError("Codex invocation timed out. Response discarded.")
            if len(attempts) > slot:
                raise BackendError(error)
            payload = dict(code="# More materials required", rationale="source", additional_files=["example.py"])
        elif role == "paper_rules":
            payload = dict(supported=True, reason="test", corrections=[])
        else:
            assert role == "experiment_critic" and inputs["task"] == task
            payload = dict(valid=True, explanation="test")
        return AgentResult(model=config.model, backend="fixture", synthetic=True, payload=payload, usage={})

    def execute(code, seconds):
        assert "import json\nverified_inputs = {}\n" in code and "def _part_1" in code
        compile(code, "fixture", "exec")
        executions.append(code)
        return dict(ok=True, source=digest(code.encode()), output={"results": [2]})

    monkeypatch.setattr("scientisttwo.revision.ledger.time.sleep", lambda _: None)
    worker = SimpleNamespace(inputs=project, invoke=invoke, synthetic=True, experiment=execute)
    with closing(Store(tmp_path / "campaign")) as store:
        store.set("revision/input", store.put_json(dict(project=dict(config=config.model_dump()))))
        def run(replay=False):
            ledger = Ledger(store, config, worker)
            ledger.historical = enable(store, verify_operations(store))
            ledger.replay = replay
            return run_plan(ledger, project, worker, store.root, "round-000", plan, common)

        with pytest.raises(BackendError):
            run()
        rows = verify_operations(store)
        op = rows[-1]["key"]
        assert op.endswith(f"attempt-{slot}/code/{dispatch}") and not executions
        req = store.json(store.get("request/" + op))
        if slot == 3:
            with pytest.raises(IntegrityError, match="four failed"):
                _action(store, dict(rows[-1], request_hash="a" * 64), req)
        else:
            row = rows[-1]
            result = store.json(row["result_ref"])
            assert can_split(store, row, req)
            assert not can_split(store, dict(row, request_hash="a" * 64), req)
            assert not discarded_rewrite(row, req, result, vars(config), include_optional=False)
            assert not discarded_rewrite(row, req, dict(result, retry=True), vars(config))
            assert not discarded_rewrite(row, dict(req, role="paper_meta"), result, vars(config))
            assert not discarded_rewrite(row, req, result, {"model_seconds": 6000})
            store.db.execute("SAVEPOINT prior_experiment")
            try:
                store.db.execute("UPDATE live_operations SET key='experiment/round-000/task-1/attempt-0' "
                                 "WHERE key=?", (rows[0]["key"],))
                with pytest.raises(IntegrityError, match="unexecuted task"):
                    confirm_discard(store, rows, op, vars(config))
            finally:
                store.db.execute("ROLLBACK TO prior_experiment")
                store.db.execute("RELEASE prior_experiment")
        if timeout:
            confirm_discard(store, rows, op, vars(config))
        else:
            path = tmp_path / "network.json"
            path.write_text(json.dumps(dict(operation=op, diagnostic=diag)))
            confirm_network_discard(store, rows, path)
        outcome = run()
        assert run(True) == outcome and len(executions) == 1
        assert outcome[0][0]["valid"] and calls[-2:] == ["paper_rules", "experiment_critic"]
        after = verify_operations(store)
        assert after[:len(rows)] == rows
        delivery = min(3, slot + 1)
        assert after[len(rows)]["key"].endswith(f"/attempt-{delivery}/functions/layout/0")
        assert [r["key"] for r in after if r["kind"] == "experiment"] == [
            f"experiment/round-000/task-1/attempt-{delivery}"]
        assert not any("attempt-4/" in r["key"] for r in after)
        with pytest.raises(IntegrityError, match="used implementation"):
            if timeout:
                confirm_discard(store, rows, op, vars(config))
            else:
                confirm_network_discard(store, rows, path)
