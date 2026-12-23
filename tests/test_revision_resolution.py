from types import SimpleNamespace

import pytest

from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.revision.numeric import Audit, Context, Link, discrepancies, literals, repair_inventory
from scientisttwo.revision.resolve import Diagnosis, validate


@pytest.mark.parametrize("kind", ["fix", "overlap", "drop", "different", "issue", "exempt"])
def test_inventory_repair_checks_full_multiset_and_never_loses_a_link(kind):
    lines = {1: "7 7", 3: "8"}
    measured = {"trial": {"a": 7, "b": 8}}
    a = Link(line=1, literal="7", pointer="/a", scale="identity", evidence_id="trial")
    b = Link(line=3, literal="8", pointer="/b", scale="identity", evidence_id="trial")
    context = Context(line=1, literals=["7"], explanation="index")
    before = Audit(links=[a, a, b], context_only=[context], issues=[])

    def ask(name, role, inputs, schema):
        assert role == "numerical_auditor" and len(inputs["lines"]) == 1
        assert inputs["lines"][0]["literals"] == ["7", "7"]
        fixed = Audit(links=[a, a], context_only=[], issues=[])
        if kind == "overlap":
            fixed.links.append(b)
        elif kind == "drop":
            fixed.links.pop()
        elif kind == "different":
            fixed.links[0] = b.model_copy(update={"line": 1, "literal": "7"})
        elif kind == "issue":
            fixed.issues.append("unsupported")
        elif kind == "exempt":
            fixed.links.pop()
            fixed.context_only.append(context)
        return fixed

    result = repair_inventory(SimpleNamespace(ask=ask), "audit", lines, measured, before, {}, "", "", literals)
    assert (not discrepancies(lines, measured, result)) == (kind == "fix")
    assert before.context_only and b in result.links


@pytest.mark.parametrize("case", ["ok", "missing", "duplicate", "unknown", "line", "unchecked", "operand"])
def test_numbered_findings_and_declared_sources(case):
    f = dict(issue=1, category="missing_evidence", lines=[1], action="derive")
    g = dict(issue=2, category="accounting", lines=[2], action="repair")
    check = dict(question="test", procedure="divide", kind="derivation", issue_ids=[1], files=[], operands=["source"])
    if case == "duplicate":
        g.update(issue=1)
    if case == "unknown":
        check.update(files=["missing"])
    if case == "operand":
        check.update(operands=["unknown"])
    if case == "line":
        g.update(lines=[0])
    p = Diagnosis(findings=[f] if case == "missing" else [f, g], checks=[] if case == "unchecked" else [check])
    if case == "ok":
        validate(p, 2, 4, {"source": {}}, {})
    else:
        with pytest.raises(AgentOutputError):
            validate(p, 2, 4, {"source": {}}, {})


def test_preserve_direct_gap_and_require_future_supervision(tmp_path):
    from contextlib import closing
    from scientisttwo.store import IntegrityError, Store
    from scientisttwo.revision.supervision import boundary, direct_prefix

    with closing(Store(tmp_path / "store")) as store:
        store.set("revision/input", "fixture")
        store.set("revision/schedule", "schedule")
        before = [{"key": "model/first/0"}]
        boundary(store, before, enable=True)
        versions = [store.put_json({"revision/supervision.py": "prior"}),
                    store.put_json({"revision/ledger.py": "direct"})]
        store.set("revision/versions", versions)
        rows = before + [{"key": "model/second/0"}]
        with pytest.raises(IntegrityError):
            direct_prefix(store, before + [{"key": "model/second/strategy/0"}], migrate=True)
        assert direct_prefix(store, rows, migrate=True) == 2
        store.set("revision/versions", versions + [store.put_json({"revision/supervision.py": "current"})])
        assert direct_prefix(store, rows + [{"key": "model/new/0"}]) == 2
        with pytest.raises(IntegrityError):
            direct_prefix(store, before + [{"key": "model/changed/0"}])


def test_layout_requires_three_overflows_and_identical_prefix(tmp_path):
    from contextlib import closing
    from scientisttwo.store import IntegrityError, Store, canonical, digest
    from scientisttwo.revision.resolve import layout_boundary, BOUND, FAILED

    with closing(Store(tmp_path / "store")) as store:
        stop = dict(phase="round-001/reconcile")
        prefix = stop["phase"] + "/resolution"
        rows = [dict(key=f"model/{prefix}/attempt-{i}/write/0") for i in range(3)]
        store.set(BOUND, "bound")
        store.set(FAILED, store.put_json(dict(boundary="bound", prefix=digest(canonical(rows)))))
        for i in range(3):
            assert not layout_boundary(store, rows, stop, 4)
            store.cache(f"{prefix}/attempt-{i}/build", {}, dict(problem="Compiled 5 pages, require 4. Rebalance the text."))
        assert not layout_boundary(store, rows, stop, 3)
        assert layout_boundary(store, rows, stop, 4, activate=True)
        assert layout_boundary(store, rows + [dict(key="model/new/0")], stop, 4)
        with pytest.raises(IntegrityError):
            layout_boundary(store, rows, stop, 4, activate=True)
        with pytest.raises(IntegrityError):
            layout_boundary(store, rows[::-1], stop, 4)
