"""One score-blind design repair after an unsuccessful §3.4 refinement."""

from pydantic import Field

from ..live.output_contracts import AgentOutputError
from ..models import Record
from ..store import IntegrityError, canonical
from .contracts import SelectedAblation


class IsolationPlan(SelectedAblation):
    addresses: str = Field(min_length=1, description="Prior diagnostic plan ID")
    isolation: str = Field(min_length=1, description="Which competing cause is held fixed and how")
    limitations: list[str] = Field(description="Limits on interpretation outside this comparison")


class IsolationBatch(Record):
    reason: str = Field(min_length=1)
    plans: list[IsolationPlan] = Field(max_length=3)


def edit_evidence(store, ids):
    """Present bounded changed fragments, never scores or coder rationales."""
    from .audit import _agent

    result = {}
    for identifier in sorted(ids):
        key = identifier.removesuffix("/control") + "/code"
        request, patch = _agent(store, key)
        row = store.db.execute("SELECT output_ref FROM calls WHERE key=?", ("parent-edit/" + key,)).fetchone()
        if (request["role"] != "ablation_coder" or not row
                or store.json(store.json(row[0])["patch_ref"]) != patch):
            raise IntegrityError("Isolation evidence differs from executed patch")
        edits = [{k: edit[k] for k in ("path", "before", "after")} for edit in patch["edits"]]
        result[identifier] = (edits if len(canonical(edits)) <= 8000 else
                              {"omitted": "Large patch. Do not infer isolation from the plan alone."})
    return result


def repair_inputs(store, best, diagnostics, problem):
    # No removal losses or critic text. The trigger depends on missing identification,
    # never on the magnitude or direction of any measured control effect.
    return {
        "incumbent": best,
        "problem": problem,
        "diagnostic_edits": edit_evidence(store, diagnostics),
        "diagnostic_plans": [diagnostics[k]["design"]["plan"] for k in sorted(diagnostics)],
        "design_goal": (
            "All compliant removals were confounded. Design up to three NEW matched controls "
            "of the unchanged incumbent. For each, name a prior plan in addresses. Test one "
            "narrow intervention. Specify the exact switch or matched replacement and fix "
            "independent choices, resources, data, seeds, tuning and evaluator. Distinguish "
            "the net effect of the switch from explanations of its downstream consequences. "
            "Record external validity and precision limits in limitations. Keep every remaining "
            "alternative cause in known_confounds. Never rename, repeat or relabel an old arm "
            "to clear its confounds. Leave design_review null. Return no plans and explain why "
            "if no new matched contrast is defensible. Every proposed arm will be executed."
        ),
    }


def validate_batch(batch, prior):
    ids = {p["id"] for p in prior}
    seen = set(ids)
    for plan in batch.plans:
        if plan.addresses not in ids or plan.id in seen or not plan.isolation.strip():
            raise AgentOutputError("Isolation repair needs a fresh ID and a specific prior diagnostic")
        seen.add(plan.id)


def review_context(store, controls):
    return {
        "executed_edits": edit_evidence(store, [row["id"] for row in controls if row["status"] == "success"]),
        "review_scope": (
            "Assess each new intervention against the original confounded edits. Exclude cosmetic "
            "variants, unresolved alternative causes and claims wider than the tested contrast. "
            "Require Good for attribution. Retain negative results and report this as an adaptive "
            "development follow-up, with the stated limitations and no independent confirmation."
        ),
    }


def duplicate_confounds(store, control, previous):
    # Proposal descriptions and plan IDs do not identify executed source bytes.
    bundle = store.json(control.source_tree_ref)["bundle_ref"]
    for row in previous:
        if row.get("source_tree_ref") and store.json(row["source_tree_ref"])["bundle_ref"] == bundle:
            return ["Repeated executed control: " + row["id"]]
    return []


def recover(controller, stage, best, controls):
    """Only the retained incumbent after a failed Refine is eligible, never a Reject."""
    if controller.config.workflow.version != 2:
        return []
    record = controller.store.json(controller.store.get("paper/attribution/" + stage))
    diagnostics = record.get("diagnostic_controls", {})
    if (record["judgment"]["decision"] != "Refine" or record["measured_controls"]
            or not diagnostics or record["candidate_id"] != best["id"]):
        return []
    key = stage + "/isolation"
    extra = controller.research_ablations(key, best, isolation=diagnostics)
    if not extra:
        return []
    verdict = controller.paper_ablation(key, best, [*controls, *extra])
    return extra if verdict.decision == "Good" and verdict.supporting_control_ids else []
