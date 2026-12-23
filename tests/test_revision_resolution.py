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
