"""Post-hoc score verification with no model calls or protected grading."""
from dataclasses import dataclass

from ..live.adapters import implementation_identity, load_development
from ..live.models import LiveSpec
from ..live.runtime import Budget, DevelopmentRunner, LiveBudgetExhausted
from ..store import IntegrityError, canonical
from . import coe, score_replay
from .paper import PaperStages
from .policy import PAPER_PROFILE


@dataclass
class _Verifier(PaperStages):
    store: object
    config: LiveSpec
    runner: DevelopmentRunner

    def admit_block(self, key, *, model_calls, experiments, closing):
        if model_calls or not closing:
            raise IntegrityError("Score verification cannot dispatch models")
        used = sum(r["kind"] == "experiment" for r in self.runner.budget.summary())
        if used + experiments > self.config.max_experiments:
            raise LiveBudgetExhausted("Insufficient remaining experiment slots for score verification")


def verify_scores(controller):
    """Reuse committed checks. Verification never rewrites a research decision."""
    store, config = controller.store, controller.config
    state = store.get("live_state", {})
    result = store.get("paper/result")
    if (config.workflow.profile != PAPER_PROFILE or state.get("status") != "complete"
            or state.get("outcome") != "development_improvement" or not result
            or store.get("live_frozen") or store.get("live_final")
            or result["bundle_ref"] != store.get("research_final_bundle")
            or result["integrity_ref"] != store.get("paper/current_integrity")
            or store.verify()):
        raise IntegrityError("A complete ScientistTwo submission is required for score verification")
    from .paper_audit import verify_paper
    verify_paper(store, config)
    verifier = _Verifier(store, config, controller.runner)
    store.set("paper/posthoc-status", "running")
    try:
        score_replay.run(verifier, result)
        ref = store.get("paper/score_replay")
        checks = store.json(ref)["checks"]
    except Exception:
        store.set("paper/posthoc-status", "failed")
        raise
    store.set("paper/posthoc-complete", ref)
    store.set("paper/posthoc-status", "pass")
    return {"status": "pass", "verified_score_replays": len(checks), "score_replay_ref": ref,
            **coe.assess(store, len(checks))}


def run_posthoc(store):
    """Run under the campaign lock, respecting the original execution budget."""
    config = LiveSpec.model_validate(store.json(store.get("live_spec_ref")))
    if (config.workflow.profile != PAPER_PROFILE or config.implementation != implementation_identity()
            or canonical(config) != canonical(store.json(store.get("live_spec_ref")))
            or store.get("live_backend", {}).get("synthetic") is not False
            or store.get("study_plan_ref") or store.get("suite_owner") or not store.get("paper/result")):
        raise IntegrityError("Use the original implementation and a completed local ScientistTwo run")
    from ..live.benchmark_grid import require_paper_grid
    require_paper_grid(config)
    adapter = load_development(config.native, config.development)
    if store.get("live_adapter_identity") != adapter.identity():
        raise IntegrityError("Benchmark adapter changed")
    budget = Budget(store, config)
    runner = DevelopmentRunner(store, config, adapter, budget)
    if not store.get("paper/score_replay"):
        runner.preflight()
    from ..live.reporting import write_report
    try:
        return verify_scores(_Verifier(store, config, runner))
    finally:
        write_report(store, config, synthetic=False)
