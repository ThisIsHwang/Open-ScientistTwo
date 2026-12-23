"""An asset correction is distinct from a TeX amendment or an experiment."""
from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import audit_continuation, bibliography, coe, references, supervision, workflow
from scientisttwo.revision.ledger import verify_operations
from scientisttwo.revision.project import Inputs
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project


def archived(project):
    old = "@misc{p,\ntitle={An article},\nauthor={Old Name},\nyear={2021},\n}"
    (project.paper / "sources.bib").write_text(old)
    source = project.tex.replace("Initial missing evidence.", r"Work \cite{p}.\bibliography{sources}")
    (project.paper / "manuscript.tex").write_text(source)
    return Inputs(project.root / "project.json")


def source(*args):
    return dict(search="query", content_sha256="a" * 64, title="An article", year=2022,
                authors=["A Author"], doi="10.0000/abc", arxiv_id=None)


def test_selection_is_bound_to_active_entries_and_verified_identity(project):
    inputs = archived(project)
    old = references.bibliography(inputs, inputs.tex)["p"][0]
    data = source()
    assert not bibliography._replacement("q", old, data)
    assert not bibliography._replacement("p", old, dict(data, title="Unrelated"))
    assert not bibliography._replacement("p", old, dict(data, search=None))
    assert not bibliography._replacement("p", old + "\n@string{abc={text}}", data)
    assert not bibliography._replacement("p", old + "\n@misc{p,title={X}}", data)
    assert r"\input" not in bibliography._replacement("p", old, dict(data, authors=[r"X \input{bad}"]))
    for keys in (["absent"], ["p", "p"]):
        with pytest.raises(ValueError, match="verified"):
            bibliography.apply(inputs, {}, {"p": {}}, bibliography.Selection(keys=keys, justification="x"))


@pytest.mark.parametrize("allow", [True, False])
def test_asset_only_repair_rechecks_actual_file_and_seals_failure(project, tmp_path, monkeypatch, allow):
    inputs = archived(project)
    monkeypatch.setattr(references, "lookup", source)
    calls = []

    class Compiler:
        def __init__(self):
            self.inputs = inputs

        def compile(self, manuscript, seconds):
            assert manuscript == inputs.tex and self.inputs.paper != inputs.paper
            data = (self.inputs.paper / "sources.bib").read_text()
            assert "2022" in data and "2021" not in data
            calls.append("compile")
            return data.encode()

    def invoke(role, context, schema):
        calls.append(role)
        if role == "draft_enhancer":
            assert schema is bibliography.Selection
            payload = dict(keys=["p"] if allow else [], justification="index")
        else:
            fixed = "2022" in str(context.get("bibliography") or context["citations"].get("entries"))
            payload = dict(supported=fixed, corrections=[] if fixed else ["Year of p"], reason="year")
            if role == "paper_references":
                payload["checked_keys"] = ["p"]
            else:
                assert role == "paper_alignment"
                payload.update(other_numbers=[], score_claims=[])
                if fixed:
                    assert "bibliography" in context["binding"]
                    payload["resolutions"] = [dict(id=i["id"], status="resolved", reason="checked new entry")
                                              for i in context["previous_findings"]]
        return AgentResult(model=inputs.config.model, backend="test", synthetic=True, usage={}, payload=payload)

    def exhausted(*args):
        raise supervision.StrategiesExhausted("no strategy")

    monkeypatch.setattr(coe, "_proposal", exhausted)
    backend = SimpleNamespace(synthetic=True, invoke=invoke)
    with closing(Store(tmp_path / "out")) as store:
        workflow.bind(store, inputs, False)
        folder = store.root / "round-000"
        folder.mkdir()
        (folder / "manuscript.tex").write_text(inputs.tex)
        (folder / "manuscript.pdf").write_bytes(b"pdf")
        submission = dict(round=0, tex=digest(inputs.tex.encode()), pdf=digest(b"pdf"), meta="Refine")
        ref = store.put_json(dict(submission=submission, outcome="retained_incumbent"))
        store.set("revision/result", ref)
        store.set("compiled/" + submission["tex"], store.put(b"pdf", "pdf"))
        def audit():
            return coe.audit(store, inputs, backend, Compiler(), set())
        report = audit()
        assert report["coe_checks"]["reference_verification"] == ("pass" if allow else "fail")
        assert not report["result_stands"] and store.get("revision/result") == ref
        if not allow:
            assert report["stop_reason"] == "recovery_strategies_exhausted"
        assert report["audited"]["tex"] == submission["tex"]
        assert calls.count("compile") == int(allow)
        assert calls.count("paper_alignment") == calls.count("paper_references") == 1 + int(allow)
        assert (store.root / "coe.json").read_bytes() == canonical(report)
        inputs.check()
        audit_continuation.verify_files(store, "coe", report, 0)
        before, prior = verify_operations(store), calls.copy()
        assert audit() == report and calls == prior and before == verify_operations(store)
        if allow:
            path = store.root / "coe/corrected-assets/sources.bib"
            assert "2022" in path.read_text() and "2021" in (inputs.paper / "sources.bib").read_text()
            path.write_text("altered")
            with pytest.raises(IntegrityError, match="bibliography"):
                audit_continuation.verify_files(store, "coe", report, 0)


def test_only_persistent_open_items_trigger_stagnation():
    from scientisttwo.revision.corrections import OpenFindings
    tracking = OpenFindings()
    def report(*values):
        return dict(unresolved=[dict(kind="reference", issue=v) for v in values])
    assert not tracking.stuck(report("A"))
    assert not tracking.stuck(report("B"))
    assert not tracking.stuck(report("a", "B"))
    assert tracking.stuck(report("A", "B"))
    assert tracking.stuck(report(" A ", "b"))
    assert not tracking.stuck(report())


def test_fewer_open_items_are_progress_even_with_persistent_issue():
    from scientisttwo.revision.corrections import OpenFindings
    tracking = OpenFindings()
    for items in ("abc", "ab", "a"):
        assert not tracking.stuck(dict(unresolved=[dict(kind="method", issue=k) for k in items]))


def test_strategy_exhaustion_replays_without_an_extra_call(project, tmp_path):
    from scientisttwo.revision.ledger import Ledger
    calls = []
    def invoke(role, inputs, schema):
        assert role == "rebuttal_planner"
        action = inputs["allowed"][0]
        calls.append(action)
        payload = dict(action=action, instructions="Use checked evidence", diagnosis="No change",
                       file_ids=[], findings=[1])
        return AgentResult(model=project.config.model, backend="test", synthetic=True, usage={}, payload=payload)
    with closing(Store(tmp_path / "out")) as store:
        workflow.bind(store, project, False)
        supervision.boundary(store, [], enable=True)
        ledger = Ledger(store, project.config, SimpleNamespace(synthetic=True, invoke=invoke))
        def decide(i):
            return supervision.guide(ledger, f"coe/edit-{i}/writer", "draft_enhancer",
                                     dict(previous_build_failure=dict(problem="No body change")))
        for replay in (False, True):
            ledger.replay = replay
            for n in (2, 3):
                decide(n)
            with pytest.raises(supervision.StrategiesExhausted):
                decide(4)
            assert calls == list(supervision.STRATEGIES["compilation"])
            assert len(verify_operations(store)) == 2


def test_index_retry_identity_is_preserved_for_recorded_searches(tmp_path):
    from scientisttwo.research.scholarpeer.search import ScholarSearch
    with closing(Store(tmp_path)) as store:
        def config():
            return ScholarSearch(store, "2026-01-01", replay=True, allow_network=False, provider="openalex_s2").config
        original = config()
        store.set("research/literature/index_policy", "paced-v1")
        assert config().max_wait_seconds == 60 and config().retry_backoff_seconds == 3
        assert config() != original


@pytest.mark.parametrize("problem", ["Correct author of p.", "Byline for 10.0000/abc is disputed."])
def test_alignment_reaches_writer_even_if_reference_review_passed(project, problem):
    inputs = archived(project)
    citations = dict(review=dict(supported=True, corrections=[]), status="pass", verified={"p": source()})
    report = dict(citations=citations, alignment=dict(corrections=[problem]),
                  unresolved=[dict(kind="method", issue=problem)])
    issues = bibliography.findings(report)
    assert issues == [problem]
    choices = bibliography.options(inputs, inputs.tex, citations, {}, issues)
    assert list(choices) == ["p"]
    assert not bibliography.options(inputs, inputs.tex, citations, {}, ["Wrong key pp or 10.0000/abcd"])
    def ask(key, role, payload, schema):
        assert payload["citation_review"]["supported"] and payload["alignment_findings"] == [problem]
        assert payload["choices"]["p"]["record"] == source()
        return schema(keys=[], justification="Ambiguous byline")
    assert not bibliography.select(SimpleNamespace(ask=ask), "edit", choices, report, "prior", problems=issues).keys
