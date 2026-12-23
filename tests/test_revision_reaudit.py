from contextlib import closing
from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import authority, coverage, reaudit
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project


def test_coverage_reports_gaps_and_all_mismatches():
    tex = r"\begin{document}1{,}000 1,000 2--5 .1683 4.1\% 3 8\end{document}"
    assert [s["literal"] for s in coverage.spans(tex)] == [
        "1{,}000", "1,000", "2", "5", ".1683", r"4.1\%", "3", "8"]
    assert coverage.compare(r"4.1\%", Decimal("0.041"), "aggregate", True)
    with pytest.raises(ValueError):
        coverage.compare(r"4.1\%", Decimal("4.1"), "aggregate", False)
    with pytest.raises(ValueError):
        coverage.compare(r"4.1\%", Decimal("4.1"), "aggregate_percent", True)
    alignment = dict(score_claims=[
        dict(observation_id="a", metric="/results/v", field="aggregate", percent=False, positions=[0, 4]),
        dict(observation_id="a", metric="/results/p", field="aggregate_percent", percent=False, positions=[5])],
        other_numbers=[dict(kind="derived", reason="no evidence", positions=[1], observation_ids=[]),
                       dict(kind="arithmetic", reason="math", positions=[2, 3, 6, 6], observation_ids=[])])
    result = coverage.verify(SimpleNamespace(put_json=lambda x: x), tex, alignment,
                             {"a": dict(output=dict(results=dict(v=.168249835, p=4.1)))},
                             {"a": dict(reproduced=True, replay="receipt")})
    assert result["status"] == "fail" and result["conflicts"] == 2
    assert result["details"]["missing"] == [1, 6, 7]
    assert result["problems"] == 2


def test_authorities_are_exact_and_bounded():
    for value in ("https://localhost/", "https://arxiv.org/abs/1234.12345?x=a",
                  "https://huggingface.co/../etc", "10.1234/../foo"):
        with pytest.raises(ValueError):
            authority.endpoint(value)
    raw = b'<meta name="citation_title" content="Sample"><meta name="citation_author" content="Author">'
    uri = "https://arxiv.org/abs/1234.12345"
    assert authority.parse(uri, "Different", raw) is None
    assert authority.parse(uri, "Sample", raw)["authors"] == ["Author"]
    with pytest.raises(ValueError):
        authority.resolve(None, uri, "Sample", "unknown")


def test_frozen_reaudit_is_separate_and_replays(project, tmp_path):
    root = project.root
    tex = project.tex.replace("Initial missing evidence.", "Result 4.")
    (project.paper / "manuscript.tex").write_text(tex)
    pdf = b"%PDF-1.6\n%%EOF"
    (project.paper / "manuscript.pdf").write_bytes(pdf)
    bundle = root / "bundle"
    bundle.mkdir()
    (bundle / "run.py").write_text("run")
    plan = dict(tex=digest(tex.encode()), pdf=digest(pdf), trials=dict(
        a=dict(task=dict(goal="replay"), program="run.py", archive="materials")))
    (bundle / "audit.json").write_text(json.dumps(plan))
    inputs = reaudit.Frozen(root / "project.json")
    calls = []

    def invoke(role, inputs, schema):
        calls.append(role)
        answer = dict(supported=True, corrections=[], reason="ok")
        if role == "paper_rules":
            assert "individual program" in inputs["instruction"]
        else:
            assert role == "paper_alignment"
            answer.update(score_claims=[dict(observation_id="a", metric="/results/v", percent=False,
                                             field="aggregate", positions=[0])], other_numbers=[])
        return AgentResult(model=project.config.model, backend="test", synthetic=True, usage={}, payload=answer)

    def execute(code, seconds):
        calls.append("run")
        return dict(ok=True, source=digest(code.encode()), output=dict(results=dict(v=4), checks=dict(ok=True)))

    def worker(inputs):
        return SimpleNamespace(experiment=execute)

    backend = SimpleNamespace(invoke=invoke, synthetic=True)
    with closing(Store(tmp_path / "run")) as store:
        result = reaudit.run(store, inputs, backend, worker=worker)
        assert not result["result_stands"]  # no bibliography
        assert result["scores"]["status"] == "pass"
        assert result == reaudit.run(store, inputs, backend, worker=worker)
        assert calls == ["run", "run", "paper_rules", "paper_alignment"]
        (bundle / "run.py").write_text("changed")
        with pytest.raises(IntegrityError):
            reaudit.run(store, reaudit.Frozen(root / "project.json"), backend, worker=worker)
        (project.paper / "manuscript.pdf").write_bytes(pdf + b"\n")
        with pytest.raises(IntegrityError):
            reaudit.Frozen(root / "project.json")


def test_large_review_sends_all_sources_then_all_results(project, tmp_path):
    from scientisttwo.revision.coe import _review
    from scientisttwo.revision.workflow import bind

    calls = []
    source = "#" * 850_000
    data = dict(a=dict(code=source, task=dict(dependencies={"dep": "code"}), output=dict(results=[8])))
    with closing(Store(tmp_path / "ledger")) as store:
        bind(store, project, False)

        def ask(key, role, payload, schema):
            calls.append(key)
            decision = dict(supported=True, corrections=[], reason="ok")
            if key.endswith("/method"):
                assert payload["artifacts"] == data
                decision.update(supported=False, corrections=["Missing implementation"])
            else:
                assert "code" not in payload["artifacts"]["a"]
                assert payload["artifacts"]["a"]["output"] == data["a"]["output"]
                decision.update(other_numbers=[], score_claims=[
                    dict(observation_id="a", metric="/results/0", field="aggregate", percent=False, positions=[0])])
            return schema.model_validate(decision)

        tex = project.tex.replace("Initial missing evidence.", "Result 8.")
        result = _review(SimpleNamespace(store=store, ask=ask), project, store.root, "test", tex, b"pdf",
                         data, dict(a=dict(reproduced=True, replay="receipt")))
        assert not result["alignment"]["supported"]
        assert result["scores"]["status"] == "pass"
        assert calls == ["test/method", "test/alignment"]


def test_partition_covers_all_programs_and_keeps_negative_findings(tmp_path):
    from scientisttwo.revision import partitions
    from scientisttwo.revision.workflow import sources

    inputs = dict(manuscript="the whole paper", instruction="audit", checks={},
                  artifacts={k: dict(code=k * 500000, output=k) for k in "abc"})
    seen = []

    def ask(key, role, payload, schema):
        assert payload["manuscript"] == inputs["manuscript"]
        bad = "b" in payload.get("artifacts", {})
        seen.extend(payload.get("artifacts", {}))
        return schema(supported=not bad, corrections=["one conflict"] if bad else [], reason="compared")

    with closing(Store(tmp_path / "run")) as store:
        store.set("revision/versions", [store.put_json(sources())])
        ledger = SimpleNamespace(store=store, ask=ask)
        result = partitions.compare(ledger, "reaudit", inputs)
        assert seen == list("abc")
        assert not result["supported"] and "one conflict" in result["corrections"]
        inputs["artifacts"]["big"] = dict(code="z" * 1000000)
        assert partitions.compare(ledger, "reaudit", inputs) is None
        assert seen == list("abc")


def test_only_matching_large_discard_can_partition(project, tmp_path):
    from scientisttwo.backends import BackendError
    from scientisttwo.revision import partitions, workflow
    from scientisttwo.revision.ledger import Ledger, verify_operations
    from scientisttwo.research.paper import Finding

    diag = dict(diagnostic_categories=["unknown"], event_error_codes=[],
                stdout_sha256="a" * 64, stderr_sha256="b" * 64)
    inputs = dict(instruction="audit", artifacts=dict(a="a" * 500000, b="b" * 500000))

    def invoke(*args):
        raise BackendError("Codex exited with status 1; response discarded; " + json.dumps(diag, sort_keys=True))

    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))
        with pytest.raises(BackendError):
            ledger.ask("reaudit/method", "paper_alignment", inputs, Finding)
        rows = verify_operations(store)
        proof = tmp_path / "discard.json"
        for sha in ("c" * 64, "a" * 64):
            proof.write_text(json.dumps(dict(operation=partitions.OPERATION, diagnostic=dict(diag, stdout_sha256=sha))))
            if sha.startswith("c"):
                with pytest.raises(IntegrityError):
                    partitions.confirm(store, rows, proof)
            else:
                partitions.confirm(store, rows, proof)
        assert partitions.partitioned(ledger, "reaudit", inputs)
        with pytest.raises(IntegrityError):
            partitions.partitioned(ledger, "reaudit", dict(inputs, instruction="changed"))
