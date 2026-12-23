from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.models import AgentResult
from scientisttwo.revision import coe, screening, strengthen, workflow
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.numeric import NumericalMismatch
from scientisttwo.revision.reconcile import recover
from scientisttwo.revision.recovery import inspect_run
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project


def check(**kw):
    return dict(dict(question="Half?", procedure="Divide the operand by two", kind="derivation",
                     operands=["obs"], files=[], issue_ids=[1]), **kw)


@pytest.mark.parametrize("spec", [check(issue_ids=[2]), check(issue_ids=[1, 1]),
                                  check(files=["../outside"]), check(operands=["invented"]),
                                  check(kind="archive"), check(operands=[])])
def test_frozen_scope_and_complete_coverage(spec):
    with pytest.raises(AgentOutputError):
        strengthen.validate_agenda(strengthen.Agenda(checks=[spec]), ["unverified"], {"obs": {}}, {})


@pytest.mark.parametrize("case", ["pass", "fresh", "indexed", "drift", "critic", "rules", "failed_check"])
def test_exhaustion_to_verified_augmentation(project, tmp_path, case):
    project.config = project.config.model_copy(update={"max_experiments": 20, "max_calls": 100})
    project.identity["config"] = project.config.model_dump()
    root = tmp_path / "campaign"
    calls = []
    parent = project.tex
    rejected = parent.replace("Initial missing evidence.", "Half is 9.")
    evidence = [dict(id="obs", valid=True, measured={"results": [12]})]
    failure = NumericalMismatch(["Unsupported scalar"], rejected, rejected.encode())
    name = "round-000/reconcile/strengthen/check-1"

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "rebuttal_planner":
            if "findings" in inputs:
                assert len(inputs["diagnostics_only"]) == 4
                if case == "indexed":
                    payload = dict(checks=[check(files=["example.py with annotation"])])
                else:
                    payload = dict(checks=[check()])
            elif schema is strengthen.Selection:
                assert case == "indexed" and len(inputs["slots"]) == 1
                assert inputs["inventory"][0]["path"] == sorted(project.files)[0]
                assert inputs["plan"]["checks"][0]["operands"] == ["obs"]
                payload = dict(indices=[1])
            else:
                payload = dict(tasks=[dict(question="Old?", design="Original plan", files=[])], limitations="")
        elif role == "rebuttal_coder":
            if "excerpts" in inputs:
                payload = dict(code="print(verified_inputs['obs']['results'][0]/2)")
            else:
                payload = dict(code="# Earlier rejected script", rationale="fixture", additional_files=[])
        elif role == "paper_rules":
            passed = case != "rules" and "Earlier" not in inputs["code"]
            payload = dict(supported=passed, reason="test", corrections=[] if passed else ["wrong population"])
        elif role == "experiment_critic":
            payload = dict(valid=case != "critic", explanation="derived only")
        elif role == "draft_enhancer":
            assert [row["id"] for row in inputs["evidence"] if row["valid"]] == ["obs", name]
            payload = dict(edits=[dict(start_line=5, end_line=5, replacement="Derived half is 6.")],
                           evidence_used=["obs", name], response_to_review="Corrected")
        else:
            assert role == "numerical_auditor"
            payload = dict(links=[dict(line=5, literal="6", evidence_id=name, pointer="/results/half",
                                       scale="identity")], context_only=[], issues=[])
        return AgentResult(model=project.config.model, backend="test", synthetic=True, payload=payload, usage={})

    def execute(code, seconds):
        calls.append("worker")
        val = 7 if case == "drift" and calls.count("worker") % 2 == 0 else 6
        return dict(ok=True, code=0, source=digest(code.encode()), output=dict(
            results={"half": val}, checks={"ok": case != "failed_check"}, limitations="derived", provenance="obs"))

    with closing(Store(root)) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        history = screening.enable(store, [])
        store.set("round-000/verdict", store.put_json(dict(synthetic=True)))
        folder = root / "round-000"
        folder.mkdir()

        def run(replay=False):
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.historical, ledger.replay = history, replay
            worker = SimpleNamespace(inputs=project, experiment=execute, compile=lambda tex, seconds: tex.encode())
            return recover(ledger, project, worker, folder, "round-000", parent, evidence, failure)

        if case != "fresh":
            with pytest.raises(RuntimeError, match="No successful"):
                run()
            before = verify_operations(store)
            assert inspect_run(project, root)["state"] == "evidence_exhausted"
            store.set(strengthen.ENABLED, True)
            strengthen.activate(store, before)
        else:
            store.set(strengthen.ENABLED, True)
            before = []
        if case in ("pass", "fresh", "indexed"):
            output = run()
            assert "half is 6." in output[0]
            saved = calls[:]
            assert run(True) == output and saved == calls
            store.set("round-000/revision", store.put_json(dict(evidence=store.put_json(output[2][1:]))))
            retained = list(coe._retained(store, verify_operations(store), 1))
            assert len(retained) == 1 and retained[0][1].endswith("/attempt-0")
        else:
            with pytest.raises(RuntimeError, match="No strengthened"):
                run()
            status = inspect_run(project, root)
            assert status["state"] == "evidence_exhausted" and status["strengthening_bound"]
            assert "draft_enhancer" not in calls
        rows = verify_operations(store)
        assert rows[:len(before)] == before
        with pytest.raises(IntegrityError):
            strengthen.activate(store, rows)
        with pytest.raises(IntegrityError):
            strengthen.validate_boundary(store, [dict(rows[0], tokens=500)] + rows[1:])

@pytest.mark.parametrize("selection", [[1], [0], [3], [-1], [1, 2]])
def test_only_catalogued_path_slots_can_change(selection):
    original = strengthen.Agenda(checks=[check(kind="archive", files=["input.json note"])])
    files = {"other": "b", "input.json": "a"}

    def ask(name, role, request, schema, validator):
        if name.endswith("/plan"):
            validator(original)
        else:
            result = strengthen.Selection(indices=selection)
            validator(result)
            return result

    args = (SimpleNamespace(ask=ask), "case", {}, ["one"], {"obs": {}}, files)
    if selection == [1]:
        amended = strengthen._agenda(*args)
        assert amended.checks[0].files == ["input.json"]
        assert amended.checks[0].question == original.checks[0].question
        assert original.checks[0].files == ["input.json note"]
    else:
        with pytest.raises(AgentOutputError):
            strengthen._agenda(*args)
    original.checks[0].issue_ids = [3]
    with pytest.raises(AgentOutputError):
        strengthen._agenda(*args)

@pytest.mark.parametrize("indices", [[1.5], ["1"], [True], [None], [], [1] * 101])
def test_inventory_requires_bounded_strict_integers(indices):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        strengthen.Selection(indices=indices)


@pytest.mark.parametrize("choice,expected", [(0, ["a"]), (1, ["a"]), (2, ["a", "b"])])
def test_repair_keeps_existing_sources_and_scope(choice, expected):
    original = strengthen.Agenda(checks=[check(kind="archive", files=["a", "b annotation"])])
    def ask(name, role, request, schema, validator):
        if name.endswith("/plan"):
            validator(original)
        assert request["slots"] == [dict(check=1, path="b annotation")]
        value = schema(indices=[choice])
        validator(value)
        return value
    plan = strengthen._agenda(SimpleNamespace(ask=ask), "case", {}, ["one"], {"obs": {}}, {"b": "", "a": ""})
    assert plan.checks[0].files == expected
    assert plan.checks[0].model_dump(exclude={"files"}) == original.checks[0].model_dump(exclude={"files"})
