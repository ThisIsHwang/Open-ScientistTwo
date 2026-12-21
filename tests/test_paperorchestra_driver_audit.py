"""Exercise the official driver offline and reject changed attempt and replay records."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scientisttwo.integrations.paperorchestra import controller_writer as bridge
from scientisttwo.integrations.paperorchestra.manuscript_binding import (
    verify_bound_manifest,
    verify_runtime_attempt,
)
from scientisttwo.research.manuscript import build_evidence_ledger
from scientisttwo.store import IntegrityError, canonical, digest

from test_paperbanana_writer import hybrid as hybrid, writing as writing
from test_paperorchestra_controller_writer import context as context
from test_paperorchestra_pdf import FakeContainer, IMAGE


@pytest.fixture
def draft(hybrid, context):
    controller, prepare, _, calls, _ = hybrid
    _, initial, inputs = context
    store = controller.store
    controller.config.workflow.paperorchestra_reflections = 3
    plan = prepare()
    evidence = [store.json(o["observation_ref"]) for o in initial["observations"].values()]
    ledger = build_evidence_ledger(store, evidence, controller.sources)
    inputs = dict(inputs, sources=controller.sources, paperorchestra_literature_ref=plan)
    pdf = bridge.ContainerPdfTools(IMAGE, executor=FakeContainer())

    def write():
        return bridge.write_controller_manuscript(
            controller, "draft", inputs, ledger, pdf_tools=pdf
        )

    result = write()
    return SimpleNamespace(
        store=store,
        write=write,
        report=store.json(result.evidence_ref),
        ref=result.evidence_ref,
        manifest=store.json(result.rendered.manifest_ref),
        count=lambda: (len(calls), len(pdf.receipts), len(controller.budget.summary())),
    )


def reseal(draft, report, path, data):
    """Retain a valid file digest so only the independent source contract catches the edit."""
    attempt = draft.store.json(report["attempt_ref"])
    attempt["files"][path] = {
        "sha256": digest(data),
        "bytes": len(data),
        "ref": draft.store.put(data, "bin"),
    }
    report["attempt_ref"] = draft.store.put_json(attempt)


def test_driver_requires_the_original_function_stages_and_retry_owner(draft):
    for field in (
        "entrypoint",
        "path",
        "sha256",
        "branches",
        "timing_scope",
        "retry_owner",
        "missing",
        "disguised",
        "stages",
        "template",
    ):
        report = deepcopy(draft.report)
        if field in ("missing", "disguised"):
            del report["driver"]
            if field == "disguised":
                del report["literature"]["parallel_synthesis"]
        elif field == "template":
            report["template_compatibility"]["staged_path"] = "latex_writeup/template.tex"
        elif field == "stages":
            report["stages"].reverse()
        else:
            report["driver"][field] = "substituted"
        native = {
            k: v
            for k, v in report.items()
            if k not in {"attempt_ref", "controller_identity", "controller_pdf_receipts"}
        }
        reseal(draft, report, "runtime-report.json", canonical(native))
        with pytest.raises(IntegrityError, match="driver"):
            verify_runtime_attempt(draft.store, report)


def test_driver_checks_timeline_and_handoffs_even_with_valid_hashes(draft):
    for path in (
        "time_breakdown.json",
        "plotting_results.json",
        "outline.json",
        "driver_template/template.tex",
        "latex_writeup/template.tex",
        "latex_writeup/references.bib",
        "latex_writeup/raw_draft_paper.tex",
    ):
        report = deepcopy(draft.report)
        reseal(draft, report, path, b"{}")
        with pytest.raises(IntegrityError, match="driver"):
            verify_runtime_attempt(draft.store, report)


def test_runtime_report_cannot_be_changed_at_manifest_tool_audit_or_resume(draft, monkeypatch):
    before = draft.count()
    original = draft.store.json
    altered = deepcopy(draft.report)
    altered["driver"]["entrypoint"] = "other"
    monkeypatch.setattr(
        draft.store, "json", lambda ref: altered if ref == draft.ref else original(ref)
    )
    with pytest.raises(IntegrityError, match="sealed attempt"):
        verify_bound_manifest(draft.store, draft.manifest)
    with pytest.raises(IntegrityError, match="sealed attempt"):
        bridge.verify_writer_tool_routes(draft.store)
    with pytest.raises(IntegrityError, match="sealed attempt"):
        draft.write()
    assert draft.count() == before


def test_partial_resume_verifies_attempt_before_restoring_files(draft, monkeypatch):
    store = draft.store
    before = draft.count()
    checkpoint = store.db.execute(
        "SELECT output_ref FROM calls WHERE key='paperorchestra/runtime/draft'"
    ).fetchone()
    saved = store.json(checkpoint[0])
    with store.db:
        store.db.execute("DELETE FROM calls WHERE key='paperorchestra/controller/draft'")
    timing = Path(saved["output_directory"]) / "time_breakdown.json"
    expected = json.loads(timing.read_bytes())
    timing.unlink()
    original = store.json
    altered = deepcopy(draft.report)
    altered["controller_identity"]["model"] = "substituted"
    with monkeypatch.context() as patch:
        patch.setattr(store, "json", lambda ref: altered if ref == draft.ref else original(ref))
        with pytest.raises(IntegrityError, match="sealed attempt"):
            draft.write()
    assert not timing.exists() and draft.count() == before
    assert draft.write().evidence_ref == draft.ref
    assert json.loads(timing.read_bytes()) == expected and draft.count() == before


def test_driver_requires_both_committed_branches_before_any_writer_call(
    hybrid, context, monkeypatch
):
    controller, prepare, _, calls, _ = hybrid
    _, initial, inputs = context
    store = controller.store
    controller.config.workflow.paperorchestra_reflections = 3
    plan_ref = prepare()
    evidence = [store.json(o["observation_ref"]) for o in initial["observations"].values()]
    ledger = build_evidence_ledger(store, evidence, controller.sources)
    pdf = bridge.ContainerPdfTools(IMAGE, executor=FakeContainer())
    before = len(calls)
    original = store.json
    for field in ("plotting_ref", "synthesis", "both", "plan"):
        plan = original(plan_ref)
        if field in ("plotting_ref", "both"):
            del plan["plotting_ref"]
        if field in ("synthesis", "both"):
            del plan["synthesis"]
        with monkeypatch.context() as patch:
            patch.setattr(store, "json", lambda ref: plan if ref == plan_ref else original(ref))
            request = dict(inputs, sources=controller.sources)
            if field != "plan":
                request["paperorchestra_literature_ref"] = plan_ref
            with pytest.raises(IntegrityError, match="driver"):
                bridge.write_controller_manuscript(
                    controller, "draft", request, ledger, pdf_tools=pdf
                )
    assert not pdf.receipts and len(calls) == before


def test_driver_rejects_rehashed_replay_logs_and_impossible_timing(draft):
    entries = draft.store.json(draft.report["attempt_ref"])["files"]
    for path in ("model_calls/001.json", "model_calls/002.json", "time_breakdown.json"):
        data = draft.store.json(entries[path]["ref"])
        if path == "time_breakdown.json":
            data["OutlineAgent"] = data["Total_Time_Span"] + 1
        else:
            data["prompt"] += "different"
        report = deepcopy(draft.report)
        reseal(draft, report, path, canonical(data))
        with pytest.raises(IntegrityError, match="driver (replay|timing)"):
            verify_runtime_attempt(draft.store, report)


def test_receipt_replay_never_waits_for_its_own_thread():
    from scientisttwo.integrations.paperorchestra.upstream import _ReceiptReplay

    def run_literature_agent():
        return "literature"

    def run_plotting_agent():
        return "plotting"

    with _ReceiptReplay(2) as executor:
        literature = executor.submit(run_literature_agent)
        with pytest.raises(IntegrityError, match="Both writing branches"):
            literature.result(timeout=0.01)
        plots = executor.submit(run_plotting_agent)
        assert (literature.result(), plots.result()) == ("literature", "plotting")
        with pytest.raises(IntegrityError, match="Unexpected"):
            executor.submit(run_plotting_agent)


def test_official_driver_forwards_failure_once_to_the_durable_attempt_loop(tmp_path):
    from scientisttwo.integrations.paperorchestra.runtime import bundled_upstream_root
    from scientisttwo.integrations.paperorchestra.upstream import write_paper

    calls = []

    class Outline:
        def __init__(self, **options):
            pass

        def run(self, **inputs):
            calls.append(inputs)
            raise ValueError("outline failure")

    runtime = SimpleNamespace(
        root=bundled_upstream_root(), output=tmp_path, config=SimpleNamespace(model_name="local"),
        load=lambda module: SimpleNamespace(
            OutlineAgent=Outline, SectionWritingAgent=object, ContentRefinementAgent=object,
        ),
    )
    materials = tmp_path / "raw_materials"
    materials.mkdir()
    for name in ["experimental_log.md", "idea_sparse.md"]:
        (materials / name).write_text("evidence")
    report = {"stages": []}
    with pytest.raises(ValueError, match="outline failure"):
        write_paper(runtime, runtime.root / "templates/iclr2025", {"cutoff": "2026-01-01"}, None, report)
    assert len(calls) == 1
    assert report["driver"]["retry_owner"] == "controller"
