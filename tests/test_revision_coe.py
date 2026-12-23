"""Independent post-hoc audit, with offline replay and preserved peer evidence."""
from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import coe, references, screening, workflow
from scientisttwo.revision.dispatch import confirm_interruption, confirmed_interruption
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.revision.numeric import verify_draft
from scientisttwo.revision.project import Inputs
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project


def test_interrupted_call_is_operator_confirmed_and_hash_bound(tmp_path):
    diag = dict(diagnostic_categories=["unknown"], event_error_codes=[],
                stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    message = "Codex exited with status 1; response discarded; " + json.dumps(diag, sort_keys=True)
    failure = dict(retry=False, usage=None, reason_sha256=digest(message.encode()))
    with closing(Store(tmp_path / "output")) as store:
        row = dict(kind="model", key="model/task/0", status="failed", result_ref=store.put_json(failure))
        assert not confirmed_interruption(store, row, failure)
        path = tmp_path / "receipt.json"
        for bad in [dict(diag, stdout_sha256="c" * 64), dict(diag, diagnostic_categories=["auth"])]:
            path.write_text(json.dumps(dict(operation=row["key"], diagnostic=bad)))
            with pytest.raises(IntegrityError):
                confirm_interruption(store, [row], path)
        path.write_text(json.dumps(dict(operation=row["key"], diagnostic=diag)))
        confirm_interruption(store, [row], path)
        assert confirmed_interruption(store, row, failure)
        for changed in [dict(row, key="model/task/3"), dict(row, status="running"), dict(row, kind="experiment")]:
            path.write_text(json.dumps(dict(operation=changed["key"], diagnostic=diag)))
            with pytest.raises(IntegrityError):
                confirm_interruption(store, [changed], path)


def test_rules_reject_before_promotion_without_rewriting_execution(project, tmp_path):
    worker = SimpleNamespace(inputs=project, experiment=lambda code, seconds: dict(
        source=digest(code.encode()), ok=True, output=dict(results=[1])))
    def invoke(role, inputs, schema):
        assert role == "paper_rules"
        return AgentResult(model=project.config.model, backend="test", synthetic=True, usage={},
                           payload=dict(supported=True, reason="Violation", corrections=["Remove leakage"]))
    with closing(Store(tmp_path / "store")) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
        ledger.historical = screening.enable(store, [])
        for phase in ("task-1/attempt-0", "method/refinement-1/ablation"):
            result = screening.candidate(ledger, "round-000/" + phase, worker, "# trial", {})
            assert not result["ok"] and "output" not in result
            row = verify_operations(store)[-2]
            assert store.json(row["result_ref"])["ok"]
        with pytest.raises(IntegrityError):
            _tamper(store)


def _tamper(store):
    store.set(screening.BOUNDARY, store.put_json(dict(count=0, prefix="bad")))
    screening.enable(store, verify_operations(store))


def test_no_draft_gate_by_default_even_with_supplied_protocol(project, tmp_path):
    (project.data / "verify_revision.py").write_text("raise AssertionError()")
    project = Inputs(project.root / "project.json")
    with closing(Store(tmp_path / "store")) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace(synthetic=True))
        verify_draft(ledger, project, None, store.root, "round-000", 0, "a", "b 22", b"pdf", [])
        assert not verify_operations(store)
        assert not list(store.root.glob("numbers-*.json"))


def test_score_binding_drift_incomplete_and_missing_replay(tmp_path):
    with closing(Store(tmp_path / "store")) as store:
        tex = "\\begin{document}5, 5\\end{document}"
        claim = dict(observation_id="trial", metric="/results/score", field="aggregate", percent=False, positions=[0])
        decision = dict(score_claims=[claim], other_numbers=[])
        data = {"trial": dict(output=dict(results=dict(score=5)))}
        checks = {"trial": dict(reproduced=True, replay="record")}
        def status():
            return coe._scores(store, tex, decision, data, checks)["status"]
        assert status() == "unverified"
        claim["positions"].append(1)
        assert status() == "pass"
        data["trial"]["output"]["results"]["score"] = 7
        assert status() == "fail"
        checks["trial"]["reproduced"] = False
        data["trial"]["output"]["results"]["score"] = 5
        assert status() == "fail"


@pytest.mark.parametrize(("match", "edits"), [(True, 1), (True, 2), (True, 5), (False, 1)])
def test_verified_reference_correction_and_replay(project, tmp_path, monkeypatch, match, edits):
    tex = project.tex.replace("Initial missing evidence.", (
        "Wrong method measured 5 units. " + r"\cite{paper}" + "\n" +
        r"\begin{thebibliography}{A}\bibitem{paper}Author.\newblock \href{link}{A grounded study}."
        r"\end{thebibliography}"))
    (project.paper / "manuscript.tex").write_text(tex)
    (project.data / "reproduce.py").write_text("print('[5]')")
    project = Inputs(project.root / "project.json")
    calls = []
    def retrieve(cache, config, query, local, **kwargs):
        assert config.providers == ["openalex_s2"] and query == "A grounded study before:2026-09-18"
        if kwargs["replay_only"]:
            assert cache.get("query") == query
        else:
            cache.set("query", query)
        return dict(provenance=dict(operation_key="frozen"), sources=[dict(
            scholarly=True, metadata_status="verified", title="A grounded study" if match else "Unrelated",
            year=2025, authors=["Author"], doi="10.0000/fixture", arxiv_id=None, url="link",
            content_sha256="a" * 64, passages=[dict(text="Test")])])
    monkeypatch.setattr(references, "retrieve_literature", retrieve)
    def invoke(role, inputs, schema):
        calls.append(role)
        payload = dict(supported=True, reason="Evidence", corrections=[])
        if role == "paper_alignment":
            fixed = "Actual method" in inputs["manuscript"]
            if "previous_findings" in inputs:
                payload["resolutions"] = [
                    dict(id=i["id"], status="resolved", reason="Verified corrected method in line 5")
                    for i in inputs["previous_findings"]]
            payload.update(supported=fixed, corrections=[] if fixed else [f"Fix method {len(calls)}"], other_numbers=[],
                           score_claims=[dict(observation_id="project", metric="/results/0", field="aggregate",
                                              percent=False, positions=[0])])
        elif role == "paper_references":
            payload.update(checked_keys=["paper"])
        elif role == "draft_enhancer":
            name = "Actual method" if calls.count(role) >= edits else "New method" + " revised" * calls.count(role)
            payload = dict(evidence_used=["references", "alignment"], response_to_review="Fixed",
                           edits=[dict(start_line=5, end_line=5, replacement=tex.splitlines()[4].replace(
                               "Wrong method", name))])
        else:
            assert role == "paper_rules"
        return AgentResult(model=project.config.model, backend="test", synthetic=True, usage={}, payload=payload)
    def experiment(code, seconds):
        calls.append("experiment")
        return dict(source=digest(code.encode()), ok=True, output=dict(results=[5], checks=dict(executed=True)))
    backend = SimpleNamespace(invoke=invoke, synthetic=True)
    worker = SimpleNamespace(inputs=project, experiment=experiment, compile=lambda text, seconds: text.encode())
    with closing(Store(tmp_path / "store")) as store:
        workflow.bind(store, project, False)
        folder = store.root / "round-000"
        folder.mkdir()
        (folder / "manuscript.tex").write_text(tex)
        (folder / "manuscript.pdf").write_bytes(b"pdf")
        submission = dict(round=0, tex=digest(tex.encode()), pdf=digest(b"pdf"), meta="Accept")
        ref = store.put_json(dict(submission=submission, outcome="meta_accepted"))
        store.set("revision/result", ref)
        if edits == 2:
            # Simulate a sealed legacy single-edit audit on the disposable fixture.
            from scientisttwo.revision import audit_continuation as extension
            with monkeypatch.context() as patch:
                patch.setattr(coe, "count", lambda start: range(start, 2))
                legacy = coe.audit(store, project, backend, worker, set())
            del legacy["correction_history"]
            old = store.put_json(legacy)
            store.set("revision/coe", old)
            (store.root / "coe.json").write_bytes(canonical(legacy))
            before = verify_operations(store)
            assert not legacy["result_stands"]
            assert coe.audit(store, project, backend, worker, set()) == legacy
            assert verify_operations(store) == before
            backend.cached_literature_only = True
            with pytest.raises(IntegrityError, match="threshold"):
                coe.audit(store, project, backend, worker, set(), continue_edits=True, correction_threshold=1)
            assert not store.get(extension.marker("coe"))
            report = coe.audit(store, project, backend, worker, set(), continue_edits=True,
                               correction_threshold=10_000_000)
            assert project.config.token_stop_threshold == 9_000_000
            assert store.get("revision/coe") == report["previous_audit"] == old
            assert (store.root / "coe.json").read_bytes() == canonical(legacy)
            assert (store.root / "coe-continued.json").read_bytes() == canonical(report)
            after = verify_operations(store)
            assert after[:len(before)] == before and len(after) == len(before) + 3
            binding = extension.validate(store, "coe", after, project.config)
            assert binding["token_stop_threshold"] == 10_000_000 and binding["operations"] == len(before)
            with pytest.raises(IntegrityError, match="boundary"):
                extension.validate(store, "coe", [dict(after[0], tokens=99)] + after[1:], project.config)
            with pytest.raises(IntegrityError, match="pinned"):
                coe.audit(store, project, backend, worker, set(), continue_edits=True, correction_threshold=12_000_000)
            extension.verify_files(store, "coe", report, 0)
            broken = dict(report, correction_history=report["correction_history"] + [dict(applied=False)])
            extension.verify_files(store, "coe", broken, 0)
            with pytest.raises(IntegrityError, match="history"):
                extension.verify_files(store, "coe", dict(report, correction_history=[]), 0)
        else:
            report = coe.audit(store, project, backend, worker, set())
        assert report["result_stands"] is match
        if match:
            assert report["correction"] == dict(applied=True, reviewed_by_peer=False)
            assert len(report["coe_report_refs"]) == edits + 1
            assert (store.root / "coe" / ("corrected" + (f"-{edits}" if edits > 1 else "") + ".tex")).is_file()
        else:
            assert not report["correction"]["applied"] and report["coe_checks"]["reference_verification"] != "pass"
        assert report["audited"]["tex"] != submission["tex"] and store.get("revision/result") == ref
        assert (folder / "manuscript.tex").read_text() == tex
        assert coe.audit(store, project, backend, worker, set()) == report
        expected = ["experiment", "paper_rules", "paper_references", "paper_alignment"]
        expected += ["draft_enhancer", "paper_references", "paper_alignment"] * edits
        assert calls == expected + ([] if match else ["draft_enhancer"] * 3)


def test_title_query_preserves_cache_and_checks_full_title(monkeypatch):
    from scientisttwo.research.scholarpeer.search import _terms

    queries = []
    def retrieve(cache, config, query, local, **kwargs):
        queries.append(query)
        _terms(query.split(" before:")[0])
        return dict(provenance={"operation_key": "cached"}, sources=[dict(
            title="Learning policies", scholarly=True, metadata_status="verified", doi="10.1/x",
            year=2025, authors=["A"], arxiv_id=None, url="link", content_sha256="a" * 64, passages=[])])
    monkeypatch.setattr(references, "retrieve_literature", retrieve)
    ledger = SimpleNamespace(config=SimpleNamespace(free_index_only=True, cutoff_date="2026-01-31"), replay=True)
    assert references.lookup(ledger, None, "Learning policies: A survey") is None
    assert queries == ["Learning policies A survey before:2026-02-01"]
    assert references.lookup(ledger, None, "Learning policies")["search"] == "cached"
    assert references._title_query("Title (v2), revised!") == "Title (v2), revised!"
    long_title = "An extended discussion: " + "measurement " * 40
    assert references.lookup(ledger, None, long_title) is None
    assert len(queries[-1].split(" before:")[0]) <= 240
    for value in ("", ":", "test@example.com", "Title: https://example.org", "Before:2020",
                  "/private/example", r"C:\file", "abc\nxyz", "A: " + "x" * 61):
        assert references.lookup(ledger, None, value) is None
    assert len(queries) == 3
