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


@pytest.mark.parametrize("case", ["valid", "different", "screened", "critic", "superseded", "method", "archive"])
def test_historical_source_requires_exact_reexecution_and_applicability(tmp_path, monkeypatch, case):
    from contextlib import closing
    from scientisttwo.revision import prior
    from scientisttwo.revision.numeric import Audit, Link
    from scientisttwo.store import Store, IntegrityError, digest
    name = "round-000/task-1"
    code = "# archived execution"
    data = dict(results={"x": 3})
    first = dict(ok=True, source=digest(code.encode()), output=data)
    req = dict(code=code, task={"scope": "full"}, image="python")
    if case == "archive":
        req["materials"] = "different"
    monkeypatch.setattr(prior, "_retained", lambda *_: [(name, "operation", req, first)])

    def replay(*args):
        return dict(first, ok=case != "screened", output=data if case != "different" else {"other": 3})

    def critic(*args):
        return SimpleNamespace(valid=case != "critic", explanation="verified")
    monkeypatch.setattr(prior, "candidate", replay)
    with closing(Store(tmp_path / "store")) as store:
        evidence = [dict(id=name, measured=data, valid=True, superseded=case == "superseded")]
        revision = dict(evidence=store.put_json(evidence), method=case == "method")
        store.set("round-000/revision", store.put_json(revision))
        diagnosis = dict(original=[dict(issue=1, disposition="open", reason="missing")],
                         remaining=[dict(issue=1, original_ids=[1], kind="source", diagnosis="old",
                                         earlier_id=name, pointer="/results/x")])
        store.set(prior.KEY, store.put_json(dict(comparison=diagnosis)))
        ledger = SimpleNamespace(store=store, historical=set(), ask=critic, extension=None)
        inputs = SimpleNamespace(config=SimpleNamespace(python_image="python"))
        args = (ledger, inputs, None, tmp_path, "round-001", [], "paper", ["issue"], ["unverified"])
        if case in ("archive", "method", "superseded"):
            with pytest.raises(IntegrityError):
                prior.recover(*args)
            return
        extra = prior.recover(*args)
        assert bool(extra) == (case == "valid")
        if extra:
            audit = Audit(links=[], context_only=[], issues=[])
            assert prior.require_links(extra, audit)
            audit.links.append(Link(line=1, literal="3", pointer="/results/x", scale="identity", evidence_id=name))
            assert not prior.require_links(extra, audit)


def test_diagnosis_is_scoped_to_its_own_stop(tmp_path):
    from contextlib import closing
    from scientisttwo.store import IntegrityError, Store, canonical, digest
    from scientisttwo.revision.resolve import BOUND
    from scientisttwo.revision.prior import STOP
    from scientisttwo.revision.findings import prefix, FINAL_KEY

    with closing(Store(tmp_path / "store")) as store:
        store.set(BOUND, "bound")
        stop = dict(phase="round-001/reconcile")
        base = [dict(key="model/round-001/numbers-resolution-6/audit/0")]
        store.set(STOP, store.put_json(dict(boundary="bound", prefix=digest(canonical(base)))))
        rows = base + [dict(key="model/round-001/reconcile/resolution/diagnose-prior/0")]
        assert prefix(store, rows, stop, after_prior=True)[0] == base
        with pytest.raises(IntegrityError):
            prefix(store, rows, stop)
        with pytest.raises(IntegrityError):
            prefix(store, rows + [dict(key="model/round-001/peer/0")], stop, after_prior=True)
        data = dict(original=[], remaining=[])
        path = store.root / stop["phase"] / "resolution" / "comparison-prior.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(canonical(data))
        store.set(FINAL_KEY, store.put_json(dict(stop=store.get(STOP), comparison=data,
                                                 operations=digest(canonical(rows)))))
        assert prefix(store, rows, stop, after_prior=True)[0] == base
        path.write_bytes(b"{}")
        with pytest.raises(IntegrityError):
            prefix(store, rows, stop, after_prior=True)
