from contextlib import closing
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


@pytest.mark.parametrize("case", ["pass", "claim", "source", "spec", "critic", "context"])
def test_derived_evidence_is_screened_verified_and_replayed(project, tmp_path, case):
    calls = []
    name = "round-000/reconcile/task-1"
    parent = project.tex
    failed = parent.replace("Initial missing evidence.", "Findings show 44.")
    failure = NumericalMismatch(["Missing scalar."], failed, failed.encode())
    evidence = [dict(id="original", valid=True, measured={"results": [2400]})]

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "rebuttal_planner":
            payload = dict(tasks=[dict(question="Half", design="Divide", files=[])], limitations="derived")
        elif role == "rebuttal_coder":
            assert inputs["verified_inputs"] == {"original": {"results": [2400]}}
            payload = dict(code="print(verified_inputs['original']['results'][0] / 2)",
                           rationale="derived", additional_files=[])
        elif role == "paper_rules":
            payload = dict(supported=True, reason="check", corrections=["invalid"] if case == "spec" else [])
        elif role == "experiment_critic":
            payload = dict(valid=case != "critic", explanation="Derived from original inputs")
        elif role == "draft_enhancer":
            text = "Derived half in units is 1,200." + " Details." * calls.count(role)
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
            if case == "claim":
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
        def run(replay=False):
            ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
            ledger.historical, ledger.replay = hist, replay
            return recover(ledger, project, SimpleNamespace(inputs=project, experiment=execute,
                           compile=lambda tex, seconds: tex.encode()), store.root, "round-000", parent,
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
            assert not (store.root / "reconcile/accepted.json").exists()
        assert not any(r.startswith("peer_") for r in calls)
