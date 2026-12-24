from contextlib import closing
import json
from types import SimpleNamespace
import zipfile

import pytest
from typer.testing import CliRunner

from scientisttwo.models import AgentResult
from scientisttwo.revision import audit_revision, grounding, linking, reaudit, reconnect
from scientisttwo.revision.cli import app
from scientisttwo.store import IntegrityError, Store, digest
from test_existing_revision import project as project


def test_remap_repeated_literals_and_conflicts():
    parent = "\\begin{document}\nFirst & .3 & .3\nSecond & .3 & .3\n\\end{document}"
    draft = parent.replace("First", "Results 1 and 2\nFirst").replace("Second & .3", "Second & .4")
    bindings = [dict(positions=[2, 3])]
    mismatch = [dict(position=2, recorded="0.4", field="aggregate", percent=False)]
    assert linking.remap(parent, draft, bindings, mismatch) == [dict(positions=[4, 5])]
    with pytest.raises(ValueError):
        linking.remap(parent, parent, bindings, mismatch)
    with pytest.raises(ValueError):
        linking.remap(parent, draft.replace("Second", "Changed"), bindings, mismatch)
    assert [(a, b) for a, b, _ in linking.windows(draft, 4)] == [(0, 4), (4, 6)]


def test_inventory_uses_only_regular_named_sources(tmp_path):
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as z:
        for name in ("../secret.csv", ".hidden.csv", "out/1.csv", "out/2.csv", "ignore.key"):
            z.writestr(name, "value")
    arc = SimpleNamespace(data=tmp_path, files={"data.zip": "frozen"})
    inputs = SimpleNamespace(archives={"data": arc})
    records = grounding.catalogue(inputs)
    assert records == [["data", "data.zip", None, 1], ["data", "data.zip", "out/1.csv", 2]]
    task = grounding.Probe(archive="data", objective="read", files=[-1, 1, 99])
    assert grounding.previews(inputs, records, task)["1"]["excerpt"] == "value"
    assert not (tmp_path / "out").exists()


def test_cli_refuses_implicit_archive_disclosure(tmp_path):
    result = CliRunner().invoke(app, ["refine-coe", "project", "audit", "next",
                                     "--allow-live", "--allow-experiments", "--allow-literature-network"])
    assert result.exit_code == 2


def test_end_to_end_writer_replay_and_old_ledger_protection(project, tmp_path):
    root = project.root
    tex = project.tex.replace("Initial missing evidence.", "Measured 3.")
    (project.paper / "manuscript.tex").write_text(tex)
    pdf = b"%PDF-1.6\n%%EOF"
    (project.paper / "manuscript.pdf").write_bytes(pdf)
    bundle = root / "bundle"
    bundle.mkdir()
    (bundle / "run.py").write_text("trial")
    claim = dict(observation_id="a", metric="/results/v", field="aggregate", percent=False, positions=[0])
    plan = dict(tex=digest(tex.encode()), pdf=digest(pdf), trials=dict(
        a=dict(task=dict(goal="replay"), program="run.py", archive="materials")), bindings=[claim])
    (bundle / "audit.json").write_text(json.dumps(plan))
    inputs = reaudit.Frozen(root / "project.json")
    calls = []

    def invoke(role, inputs, schema):
        calls.append(role)
        answer = dict(supported=True, corrections=[], reason="ok")
        if role == "paper_alignment" and "score_claims" in schema.model_fields:
            answer.update(score_claims=[claim], other_numbers=[])
        elif role == "rebuttal_planner":
            answer = dict(tasks=[dict(archive="materials", objective="Check", files=[0])], limitations="")
        elif role == "rebuttal_coder":
            answer = dict(code="print('independent check')", rationale="check", additional_files=[])
        elif role == "draft_enhancer":
            assert "support-0" in inputs["additional_results"]
            answer = dict(edits=[dict(start_line=5, end_line=5, replacement="Measured 4.")],
                          evidence_used=inputs["evidence_ids"], response_to_review="Corrected")
        return AgentResult(model=project.config.model, backend="test", synthetic=True, usage={}, payload=answer)

    def execute(code, seconds):
        calls.append("experiment")
        return dict(ok=True, source=digest(code.encode()), output=dict(results=dict(v=4), checks=dict(ok=True)))

    def worker(inputs):
        return SimpleNamespace(experiment=execute, compile=lambda text, seconds: pdf)

    backend = SimpleNamespace(invoke=invoke, synthetic=True)
    original = tmp_path / "original"
    with closing(Store(original)) as store:
        result = reaudit.run(store, inputs, backend, worker=worker)
        assert result["scores"]["status"] == "fail"
    old = (original / "coe.json").read_bytes()
    calls.clear()
    with closing(Store(tmp_path / "fresh")) as store:
        final = audit_revision.run(store, inputs, original, backend, worker=worker)
        assert final["scores"]["status"] == "pass"
        assert calls.count("experiment") == 3 and calls.count("draft_enhancer") == 1
        assert final["original"]["tex"] != final["audited"]["tex"]
        assert (original / "coe.json").read_bytes() == old
        assert (project.paper / "manuscript.tex").read_text() == tex
        calls.clear()
        assert final == audit_revision.run(store, inputs, original, backend, worker=worker)
        assert not calls
        with closing(Store(tmp_path / "reconnected")) as follow:
            fresh = reconnect.run(follow, inputs, tmp_path / "fresh", backend, worker=worker)
            assert fresh["audited"] == final["audited"]
            assert fresh["scores"]["status"] == "pass"
            assert calls.count("experiment") == 4 and "draft_enhancer" not in calls
            calls.clear()
            assert fresh == reconnect.run(follow, inputs, tmp_path / "fresh", backend, worker=worker)
            assert not calls
            with pytest.raises(IntegrityError):
                reconnect.run(follow, inputs, tmp_path / "fresh", backend, worker=worker,
                              evidence_executions=6)
            with closing(Store(tmp_path / "continued")) as follow_again:
                replay = reconnect.run(follow_again, inputs, tmp_path / "fresh", backend, worker=worker,
                                       prior_evidence=tmp_path / "reconnected", evidence_executions=2)
                assert replay["audited"] == final["audited"]
                assert set(replay["executions"]) == {"a", "support-0", "discovery-0", "followup-0"}
                assert replay["scores"]["status"] == "pass"
                assert "draft_enhancer" not in calls
                calls.clear()
                assert replay == reconnect.run(follow_again, inputs, tmp_path / "fresh", backend, worker=worker,
                                               prior_evidence=tmp_path / "reconnected", evidence_executions=2)
                assert not calls
            (tmp_path / "fresh" / "manuscript.pdf").write_bytes(pdf + b" ")
            with pytest.raises(IntegrityError, match="manuscript changed"):
                reconnect.run(follow, inputs, tmp_path / "fresh", backend, worker=worker)
        (original / "coe.json").write_bytes(old + b" ")
        with pytest.raises(IntegrityError):
            audit_revision.run(store, inputs, original, backend, worker=worker)


def test_range_repair_retains_columns_and_checks_both_endpoints():
    from scientisttwo.revision import linking
    from scientisttwo.revision.audit_revision import range_guidance

    source = "\\begin{document}\nLow .05--.12 and .01--.07.\n\\end{document}"
    refs = [dict(position=i, field="aggregate", percent=False, recorded=x)
            for i, x in enumerate([".05", ".12", ".01", ".07"])]
    assert range_guidance(source, refs, [])["range_lines"] == [2]
    draft = source.replace("--", " to ")
    with pytest.raises(ValueError):
        linking.remap(source, draft, [], refs)
    assert linking.remap(source, draft, [], refs, explicit_ranges=True) == []
    for bad in (draft.replace(".12", "-.12"), draft.replace(".07", ".02"),
                draft.replace("Low", "High"), draft.replace(" to ", "-+")):
        with pytest.raises(ValueError):
            linking.remap(source, bad, [], refs, explicit_ranges=True)
    assert range_guidance(draft, refs, []) is None


def test_only_bound_rejections_can_replay_without_compiled_output():
    from types import SimpleNamespace
    from scientisttwo.revision.stages import prior_compile_rejection
    from scientisttwo.store import IntegrityError, canonical, digest
    proposal = SimpleNamespace(model_dump=lambda: {"edits": ["failed"]})
    note = dict(previous=proposal.model_dump(), issue="Compilation failed: overfull")
    request = dict(role="draft_enhancer", inputs=dict(feedback=note))
    row = {"request_hash": digest(canonical(request))}
    db = SimpleNamespace(execute=lambda *args: SimpleNamespace(fetchone=lambda: row))
    store = SimpleNamespace(db=db, get=lambda k: k if k.startswith("request/") else None,
                            json=lambda ref: request)
    ledger = SimpleNamespace(replay=True, store=store)
    with pytest.raises(ValueError, match="Compilation failed"):
        prior_compile_rejection(ledger, "x", proposal, "next", feedback="feedback")
    ledger.replay = False
    prior_compile_rejection(ledger, "x", proposal, "next", feedback="feedback")
    ledger.replay = True
    note["issue"] += " changed"
    with pytest.raises(IntegrityError):
        prior_compile_rejection(ledger, "x", proposal, "next", feedback="feedback")
