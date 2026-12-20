"""Section 3.2 uses an external aggregate for full-data comparison, with no invented pair."""

from copy import deepcopy

import pytest

from scientisttwo.integrations.paperorchestra import controller_writer as bridge
from scientisttwo.integrations.paperorchestra.evidence import export_evidence_bundle
from scientisttwo.integrations.paperorchestra.manuscript_binding import (
    bind_paperorchestra_manuscript, binding_prompt_context, fixture_bindings, verify_bound_manifest,
)
from scientisttwo.research.diagnostics import DiagnosticInputs, DiagnosticRequest, run_diagnostic
from scientisttwo.research.manuscript import (
    PUBLISHED_TARGET, LedgerClaim, build_evidence_ledger, derive_comparison,
    fixture_manuscript, paper_comparison_context, validate_manuscript, verify_evidence_ledger,
)
from scientisttwo.research.policy import PAPER_PROFILE, PaperProblem
from scientisttwo.research.writer_comparisons import register_writer_comparisons
from scientisttwo.store import IntegrityError

from test_paperorchestra_controller_writer import context as context
from test_paperorchestra_pdf import FakeContainer, IMAGE
from test_research_manuscript import observation, sources, store as store


PROBLEM = PaperProblem(
    title="Synthetic results", url="https://example.org/paper", problem="Fixture comparison",
    table="Table 2", metric="accuracy", direction="maximize", reported_value=0.735,
)


def references(store):
    subset = observation(store, "baseline/subset", (.54, .59, .61), phase="subset")
    selected = observation(store, "best/full", (.72, .78, .84))
    store.set("paper/baseline", store.put_json({
        "published": PROBLEM.model_dump(), "reproduced": {"subset": subset.model_dump()},
    }))
    target = paper_comparison_context(PROBLEM, {"subset": subset}, {"result": selected.model_dump()})
    return subset, selected, target


def test_external_target_is_not_a_seed_measurement_or_a_pair(store, tmp_path):
    subset, selected, target = references(store)
    ledger = build_evidence_ledger(store, [subset, selected], paper_comparison=target)
    ledger, comparison = register_writer_comparisons(store, ledger, {"subset": subset})
    assert comparison["baseline_observation_ids"] == {"subset": subset.id}
    assert comparison["entries"] == []
    assert set(ledger["observations"]) == {subset.id, selected.id}
    assert bridge.authoritative_evidence_inventory(ledger)["counts_by_kind"] == {
        "measured": 2, "published": 1,
    }
    published = ledger["entries"][PUBLISHED_TARGET]
    assert published["value"] == PROBLEM.reported_value
    assert published["url"] == PROBLEM.url and published["table"] == PROBLEM.table
    assert not {"per_seed", "protocol_hash", "observation_ref"} & published.keys()
    full_key, subset_key = published["selected_full_id"], published["reproduced_subset_id"]
    assert ledger["entries"][full_key]["observation_id"] == selected.id
    assert ledger["entries"][subset_key]["observation_id"] == subset.id
    for reference in (PUBLISHED_TARGET, subset_key):
        with pytest.raises(ValueError, match="matching"):
            derive_comparison(ledger, full_key, reference)
    bundle = tmp_path / "bundle"
    export_evidence_bundle(store, bundle, ledger=ledger, title="Fixture", hypothesis="Fixture",
                           upstream_revision="a" * 40)
    log = (bundle / "experimental_log.md").read_text()
    assert "No full baseline was reproduced" in log
    assert "All numerical values below are committed observations" not in log
    assert "0.735" in log and PROBLEM.url in log


@pytest.mark.parametrize("fault", ["target", "paper", "subset", "selected", "seed", "kind"])
def test_rebuilding_ledger_requires_original_paper_and_observation_roles(store, fault):
    subset, selected, target = references(store)
    ledger = build_evidence_ledger(store, [subset, selected], paper_comparison=target)
    entry = ledger["entries"][PUBLISHED_TARGET]
    if fault == "target":
        entry["value"] = subset.value
    elif fault == "paper":
        store.set("live_spec_ref", store.put_json({"workflow": {"paper": PROBLEM.model_dump()}}))
        baseline = store.json(store.get("paper/baseline"))
        baseline["published"]["reported_value"] = entry["value"] = .12
        store.set("paper/baseline", store.put_json(baseline))
    elif fault == "subset":
        entry["reproduced_subset_id"] = entry["selected_full_id"]
    elif fault == "selected":
        entry["selected_full_id"] = entry["reproduced_subset_id"]
    elif fault == "seed":
        entry["per_seed"] = [{"seed": 0, "value": entry["value"]}]
    else:
        entry["kind"] = "measured"
    with pytest.raises(IntegrityError):
        verify_evidence_ledger(store, ledger)


def test_source_binding_matches_only_the_published_aggregate(store):
    subset, selected, target = references(store)
    ledger = build_evidence_ledger(store, [subset, selected], paper_comparison=target)
    latex = (r"\title{Synthetic results}\begin{document} \section{Measurement}"
             r"Published target 0.735 and measured full result 0.78 \end{document}")
    cases = binding_prompt_context(latex, ledger)["numeric_candidate_groups"].values()
    reported = next(group for group in cases if group["numeric_text"] == "0.735")
    assert reported["matching_candidates"] == [
        {"evidence_id": PUBLISHED_TARGET, "location": "value", "seed_index": None}]
    bindings = fixture_bindings(latex, ledger)
    bind_paperorchestra_manuscript(bindings, latex, ledger, synthetic_agents=True)
    bindings.numeric_values[0].location = "per_seed_value"
    bindings.numeric_values[0].seed_index = 0
    with pytest.raises(ValueError, match="seed index"):
        bind_paperorchestra_manuscript(bindings, latex, ledger, synthetic_agents=True)

    manuscript = fixture_manuscript(ledger)
    claim = LedgerClaim(id="external", kind="published", evidence_ids=[PUBLISHED_TARGET],
                        text="The published aggregate was 0.735", value=.735)
    manuscript.results.claim_ids.append(claim.id)
    manuscript.claims.append(claim)
    assert validate_manuscript(manuscript, ledger).status == "pass"
    claim.kind = "measured"
    assert validate_manuscript(manuscript, ledger).status == "fail"


def test_only_recorded_matched_diagnostics_can_support_paired_statistics(store):
    subset, selected, target = references(store)
    matched = observation(store, "matched", phase="rebuttal")
    control = observation(store, "control", (.67, .73, .79), phase="rebuttal")
    observations = [subset, selected, matched, control]
    pair = run_diagnostic(store, DiagnosticRequest(
        id="real-pair", kind="paired_interval", metric="accuracy", expected_seeds=[0, 1, 2]),
        DiagnosticInputs(observation_refs=[store.put_json(matched), store.put_json(control)],
                         declared_kinds=["paired_interval"]))
    assert pair.status == "success"
    ledger = build_evidence_ledger(store, observations, diagnostics=[pair], paper_comparison=target)
    verify_evidence_ledger(store, ledger)
    for refs in ([], [PUBLISHED_TARGET, store.put_json(selected)],
                 [store.put_json(subset), store.put_json(selected)],
                 [store.put_json(control), store.put_json(matched)]):
        altered = deepcopy(store.json(pair.artifact_ref))
        altered["input_refs"] = refs
        with pytest.raises(IntegrityError, match="Paired statistics"):
            build_evidence_ledger(store, observations, diagnostics=[
                {**altered, "artifact_ref": store.put_json(altered)}], paper_comparison=target)


@pytest.mark.parametrize("full_reference", [False, True])
def test_writer_distinguishes_published_target_and_measured_full_baseline(context, monkeypatch, full_reference):
    controller, _, inputs = context
    store = controller.store
    controller.config.workflow.profile = PAPER_PROFILE
    controller.config.workflow.paper = PROBLEM
    store.set("paper/current_attribution", store.put_json({"status": "fixture"}))
    subset, selected, _ = references(store)
    baselines = {"subset": subset}
    if full_reference:
        baselines["full"] = observation(store, "baseline/full")
    target = paper_comparison_context(PROBLEM, baselines, {"result": selected.model_dump()})
    ledger = build_evidence_ledger(store, [*baselines.values(), selected], sources(), paper_comparison=target)
    original = bridge.fixture_model_response
    writing = []

    def capture(request):
        if request["upstream_role"] in {"section_writing", "content_refinement"}:
            writing.append(request)
        return original(request)

    monkeypatch.setattr(bridge, "fixture_model_response", capture)
    result = bridge.write_controller_manuscript(controller, "draft", inputs, ledger,
                                               pdf_tools=bridge.ContainerPdfTools(IMAGE, executor=FakeContainer()))
    latex = store.read(result.rendered.latex_ref).decode()
    manifest = store.json(result.rendered.manifest_ref)
    verify_bound_manifest(store, manifest, expected_image_digest=IMAGE)
    assert {request["upstream_role"] for request in writing} == {"section_writing", "content_refinement"}
    if full_reference:
        assert PUBLISHED_TARGET not in ledger["entries"]
        assert all("full reproduced baseline" in request["instruction"] for request in writing)
        assert "Published target &" not in latex
        return
    for request in writing:
        assert "published target" in request["instruction"]
        assert "full reproduced baseline" not in request["instruction"]
        assert request["paper_contract"]["comparison"][PUBLISHED_TARGET] == target
    main = latex.split("longtable}")[1]
    assert "Published target & 0.735" in main and "Selected full measurement & 0.78" in main
    assert "Reproduced subset baseline" not in main
    assert "Reproduced subset baseline" in latex
    bound = store.json(manifest["writer"]["bindings_ref"])["numeric_values"]
    assert [value["evidence_id"] for value in bound[:3]] == [
        PUBLISHED_TARGET, target["selected_full_id"], target["reproduced_subset_id"]]
