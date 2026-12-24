from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import linked, workflow, screening
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.source_map import Draft, Patch, bind, leaks, rebase, seed, update
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project


def data():
    return [dict(id="trial", valid=True, source="sha", measured=dict(
        results={"x": [.125, -.25], "not": True, "copy": .125, "a/b": 4}))]


def test_signed_units_multiplicity_and_escaping():
    text = "Rate 12.5 vs 12.5 on 4 tasks.\nChange −0.25. Table 1"
    refs = {1: ["p1/results/x/0", "p1/results/copy", "i1/results/a~1b"], 2: ["i1/results/x/1", "identifier"]}
    proof, audit = bind(text, refs, data())
    assert proof["verified"] and len(audit.links) == 4
    assert [p["ordinal"] for p in proof["positions"]] == [1, 2, 3, 1, 2]
    assert proof["positions"][1]["pointer"] != proof["positions"][0]["pointer"]
    assert rebase(text, text.replace("\n", " "), refs) == {1: refs[1] + refs[2]}
    with pytest.raises(ValueError):
        rebase(text, text.replace("12.5", "12.0"), refs)


@pytest.mark.parametrize("ref", ["i2/results/x/0", "?", "i1/results/not", "i1/results/x/00",
                                 "p1/results/x/1", "i1/results/a~2b", "i1/results/x/0", "unknown"])
def test_bad_selectors_do_not_compile(ref):
    assert bind("12.5", {1: [ref]}, data())[0]["errors"]


@pytest.mark.parametrize("s", ["extension/primary/output/의 파일", "index.csv와 draws/", "supplement/",
                               r"\texttt{postreview/}", r"\path{archive/runs/a.json}", "data.npy", "/src/jobs"])
def test_artifacts_are_not_manuscript_text(s):
    assert leaks("section\n" + s) == [2]


def test_formulas_urls_and_labels_are_not_artifacts():
    assert not leaks(r"1/2/3 한국/미국/일본 $a/b$ https://example.edu/archive/test.csv "
                     r"\includegraphics[width=1cm]{plot/figure/a.pdf} doi:10.1234/name/output")


def test_unreviewed_equal_values_not_linked_by_value():
    text = "4 vs 4"
    previous = dict(binding=dict(manuscript=digest(text.encode())), audit=dict(links=[
        dict(line=1, literal="4", evidence_id="trial", pointer=p, scale="identity")
        for p in ("/a", "/b")]))
    assert seed(text, data(), previous) == {1: ["?", "?"]}
    with pytest.raises(IntegrityError):
        seed(text + " ", data(), previous)
    assert not bind(text, {1: ["i1/results/a~1b"]}, data())[0]["verified"]


def test_author_cannot_reuse_unconfirmed_or_changed_selectors():
    tex = "\\begin{document}\n4 vs 4\n\\end{document}\n"
    patch = Patch(line=2, text="5 vs 4", refs=["=", "="])
    proposal = Draft(changes=[patch], evidence_used=["trial"], rationale="test", confirm_retained=True)
    _, refs = update(tex, {2: ["protocol", "protocol"]}, proposal, data(), correction=True)
    assert refs == {2: ["?", "?"]}
    proposal.confirm_retained = False
    with pytest.raises(ValueError):
        update(tex, {}, proposal, data(), correction=True)


@pytest.mark.parametrize("fail", ["ok", "semantic", "empty", "path"])
def test_source_linked_draft_and_replay(project, tmp_path, fail):
    text = project.tex
    code = "print('deterministic')"
    calls, compiled = [], []

    def invoke(role, inputs, schema):
        calls.append(role)
        if role == "draft_enhancer":
            claim = "We measured a response rate of 12.5 percent in the full study."
            if fail == "path":
                claim += " See table.csv."
            payload = dict(changes=[dict(line=5, text=claim, refs=[] if fail == "empty" else ["p1/results/x/0"])],
                           evidence_used=["round-000/task-1"], rationale="test", confirm_retained=True)
        else:
            assert role == "numerical_auditor"
            payload = dict(checked_lines=inputs["expected_lines"], issues=[], unsupported_context=[],
                           retained_adverse_results=True, preserves_scope=fail != "semantic",
                           reader_facing=True, explanation="scope")
        return AgentResult(model=project.config.model, backend="test", synthetic=True, payload=payload, usage={})

    def compile_paper(tex, seconds):
        compiled.append(tex)
        return tex.encode()

    fake = SimpleNamespace(invoke=invoke, synthetic=True)
    worker = SimpleNamespace(compile=compile_paper, experiment=lambda code, seconds: dict(
        ok=True, source=digest(code.encode()), output=data()[0]["measured"]))
    with closing(Store(tmp_path / "out")) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        linked.start(store)
        screening.enable(store, [])
        ledger = Ledger(store, project.config, fake)
        item = dict(data()[0], id="round-000/task-1", source=digest(code.encode()))
        ledger.experiment("round-000/task-1/attempt-0", worker, code, {"design": "fixed"})
        args = (ledger, project, worker, store.root, "round-000", text, text, [item], {})
        if fail == "ok":
            result = linked.write(*args)
            assert len(compiled) == 1 and "p1/results" not in compiled[0]
            before = calls[:]
            ledger.replay = True
            assert linked.write(*args) == result and calls == before
            with pytest.raises(IntegrityError):
                linked.verified_records(store, [dict(item, measured={"fake": 2})], verify_operations(store))
        else:
            with pytest.raises(RuntimeError, match="exhausted"):
                linked.write(*args)
            assert bool(compiled) == (fail == "semantic")
            assert not (store.root / "source-linked/accepted.json").exists()
        assert not any(role.startswith("peer_") for role in calls)


def test_separate_appendix_preserves_both_documents_and_replays(project, tmp_path):
    from scientisttwo.revision import appendix
    project.config.pages = 10
    code = "print('detail')"
    text = project.tex.replace("Initial missing evidence.",
                               "\\section{Results}\nInitial missing evidence.\nInitial detail.")
    detail = "A separate breakdown of secondary outcomes has a rate of 12.5 percent."
    item = dict(data()[0], id="round-000/task-1", source=digest(code.encode()))
    calls = []

    def invoke(role, inputs, schema):
        calls.append(schema.__name__)
        if schema is Draft:
            payload = dict(changes=[
                dict(line=6, text="There were 4 units in the study with full results reported here.",
                     refs=["i1/results/a~1b"]),
                dict(line=7, text=detail, refs=["p1/results/x/0"])],
                evidence_used=[item["id"]], rationale="test", confirm_retained=True)
        elif schema is appendix.RankedPlan:
            payload = dict(title="Supplement", moves=[dict(line=7, heading="Breakdown", bridge="")])
        else:
            assert schema is linked.JointReview and detail not in inputs["manuscript"]
            assert detail in inputs["appendix"]["manuscript"]
            payload = dict(checked_lines=[6], checked_appendix_lines=[6], issues=[],
                           unsupported_context=[], preserves_scope=True, retained_adverse_results=True,
                           reader_facing=True, explanation="standalone")
        return AgentResult(model=project.config.model, backend="test", synthetic=True, payload=payload, usage={})

    class Worker:
        inputs = project

        def compile(self, tex, seconds):
            assert (detail in tex) == (self.inputs.config.pages is None)
            return tex.encode()

        def experiment(self, program, seconds):
            return dict(ok=True, source=item["source"], output=item["measured"])

    worker = Worker()
    with closing(Store(tmp_path / "out")) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        linked.start(store)
        appendix.enable(store, [])
        screening.enable(store, [])
        ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
        ledger.experiment("round-000/task-1/attempt-0", worker, code, {"design": "fixed"})
        args = (ledger, project, worker, store.root, "round-000", text, text, [item], {})
        result = linked.write(*args)
        assert detail not in result[0] and project.config.pages == 10
        assert detail in (store.root / "source-linked/linked-0-appendix-0.tex").read_text()
        ledger.replay = True
        assert linked.write(*args) == result and calls == ["Draft", "RankedPlan", "JointReview"]


@pytest.mark.parametrize("bridge", ["Fake result 100", r"\input{foo}", "x\nmore", "data/foo.csv"])
def test_appendix_rejects_injected_claims(bridge):
    from scientisttwo.revision import appendix
    move = appendix.Move(line=3, heading="More", bridge=bridge)
    with pytest.raises(ValueError):
        appendix.split("\\begin{document}\n\\section{Main}\n" + "Details " * 16 + "\n\\end{document}",
                       {}, "Appendix", [move])


def test_appendix_boundary_preserves_ledger(tmp_path):
    from scientisttwo.revision import appendix
    with closing(Store(tmp_path / "bound")) as store:
        linked.start(store)
        rows = [dict(key="model/round-001/linked-3/writer/0", status="success")]
        with pytest.raises(IntegrityError):
            appendix.enable(store, [dict(rows[0], status="running")])
        appendix.enable(store, rows)
        assert appendix.boundary(store, rows) == "round-001/linked-3"
        with pytest.raises(IntegrityError):
            appendix.boundary(store, [])


def test_appendix_planner_accounts_for_failed_prefixes_and_bridge_length():
    from scientisttwo.revision.appendix import Move, RankedPlan, sizing
    options = {i: "d" * 300 for i in range(100)}
    prior = RankedPlan(title="Detail", moves=[Move(line=i, heading="Aside", bridge="x" * 50)
                                             for i in range(28)])
    first = sizing("a" * 40000, 10, options, None, [])
    later = sizing("a" * 40000, 10, options, prior, [dict(reason="Compiled 11 pages, require 10.")])
    assert later["previous"]["net_characters"] == 7000
    assert later["candidate_pool_characters"] > first["candidate_pool_characters"]
    assert len(later["eligible_lengths"]) == 100


def test_transfer_keeps_final_historical_measurement_in_primary():
    from scientisttwo.revision.appendix import protect, RankedPlan, Move
    plan = RankedPlan(title="Appendix", moves=[Move(line=i, heading="Extra", bridge="") for i in (1, 2, 3)])
    sources = [dict(required_pointers=["/results/rate"])]
    refs = {1: ["p1/results/rate"], 2: ["i1/results/rate"], 3: ["protocol"]}
    assert [m.line for m in protect(plan, refs, sources)] == [1, 3]
    assert [m.line for m in plan.moves] == [1, 2, 3]


def test_layout_recovery_cannot_reopen_audit_or_reset_stop(tmp_path):
    from scientisttwo.revision import appendix
    from scientisttwo.store import canonical
    with closing(Store(tmp_path / "layout")) as store:
        linked.start(store)
        appendix.enable(store, [])
        key = "model/round-000/linked-6/appendix/1/0"
        rows = [dict(key=key, status="success")]
        store.set("request/" + key, store.put_json(dict(inputs={})))
        stop = dict(phase="round-000", mode=store.get(linked.MODE), prefix=digest(canonical(rows)))
        store.set(linked.STOP, store.put_json(stop))
        with pytest.raises(IntegrityError):
            appendix.recover(store, rows + [dict(key="model/round-000/numbers-linked-6/scope/0",
                                                status="success")], activate=True)
        appendix.recover(store, rows, activate=True)
        with pytest.raises(IntegrityError):
            appendix.recover(store, rows, activate=True)
        assert linked.validate(store, rows + [{"later": True}])
        with pytest.raises(IntegrityError):
            linked.validate(store, [dict(rows[0], status="failed")])
        assert store.json(store.get(linked.STOP)) == stop
