"""Explicit, checkpoint-bound operating approval for a single revision ledger."""
import math
import time

from ..live.runtime import Budget
from ..store import IntegrityError, canonical, digest

KEY = "revision/open-budget-v2"
LEGACY = "revision/authorized-open-budget-v1"
RENEWAL = "revision/authorized-focused-continuation"
PREVIOUS = ("revision/goal-window-v1", RENEWAL, "revision/study-budget", "revision/address-final",
            "revision/goal-budget-v1")
LIMITS = dict(calls=None, experiments=None, tokens=None, elapsed=None,
              model_seconds=None, experiment_seconds=None)
LEGACY_GUIDANCE = ("The author removed all time and spend ceilings. Supersede any historical wall-clock "
            "budgets mentioned here. Preserve every experiment, verification and resource isolation rule.")


GUIDANCE = ("No local operation or elapsed-time ceiling applies. Keep the original scientific "
            "protocol, independent checks, isolation, external service limits and permissions.")


def _record(store, rows, approved, version):
    project, deadline = store.get("revision/input"), store.get("live_deadline")
    if (not project or not rows or type(approved) is not int or approved <= 0
            or type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline <= 0
            or any(r["status"] not in ("success", "failed") or not r["result_ref"] for r in rows)):
        raise IntegrityError("Open budget requires a settled revision checkpoint")
    keys = PREVIOUS if version == 1 else (*PREVIOUS, LEGACY, "revision/experiment-time-policy")
    return dict(version=version, project=project, previous={k: store.get(k) for k in keys},
                prior_deadline=deadline, count=len(rows), prefix=digest(canonical(rows)),
                approved=approved, limits=LIMITS)


def _verify(store, rows, key, version):
    ref = store.get(key)
    if ref is None:
        return None
    data = store.json(ref)
    n = data.get("count") if isinstance(data, dict) else None
    if (type(n) is not int or not 0 < n <= len(rows)
            or ref != "artifacts/" + digest(canonical(data)) + ".json"
            or canonical(data) != canonical(_record(store, rows[:n], data.get("approved"), version))):
        raise IntegrityError("Changed launch history or open-budget approval")
    return ref


def verify(store, rows):
    """A verified release follows this exact ledger across restarts and upgrades."""
    legacy = _verify(store, rows, LEGACY, 1)
    current = _verify(store, rows, KEY, 2)
    return current or legacy


def authorize(store, rows):
    """Called by the operator under the campaign lock after operation verification."""
    ref = verify(store, rows)
    if ref and store.get(KEY):
        return ref
    if store.get(RENEWAL + "-stop"):
        raise IntegrityError("A scientific stop requires separate review")
    entry = _record(store, rows, int(time.time()), 2)
    ref = store.put_json(entry, "operating-approval")
    store.set(KEY, ref)
    return ref


def live(budget):
    return bool(getattr(budget, "open_approval", None))


def coding_inputs(store, key, inputs, enabled, original_seconds):
    # Retries keep the full first request, even across a change of controller.
    first = store.get(f"request/model/{key}/0")
    if first:
        text = store.json(first)["inputs"].get("execution_budget")
        if text == LEGACY_GUIDANCE and store.get(LEGACY):
            return dict(inputs, execution_budget=text)
        enabled = text == GUIDANCE and enabled
    if not enabled:
        return inputs
    updated = dict(inputs)
    for field in ("seconds", "shared_seconds", "time_limit_seconds"):
        if original_seconds is not None and updated.get(field) == original_seconds:
            del updated[field]
    if isinstance(updated.get("instruction"), str):
        for unit in (" seconds", "s"):
            updated["instruction"] = updated["instruction"].replace(
                f" Time limit {original_seconds}{unit}.", "")
    return dict(updated, execution_budget=GUIDANCE)


def open_plan(ledger, saved):
    """Keep previously issued plans and completed phases byte-for-byte on replay."""
    if not live(getattr(ledger, "budget", None)):
        return False
    if saved:
        return ledger.store.json(saved)["inputs"].get("slots", 0) is None
    return not ledger.replay


def report(store, rows, state):
    ref = verify(store, rows)
    if ref:
        state.update(open_approval=ref, prior_deadline=store.get("live_deadline"), deadline=None,
                     token_stop_threshold=None, max_calls=None, max_experiments=None,
                     model_seconds=None, experiment_seconds=None)


class RevisionBudget(Budget):
    """Keep original config and accounting. Only waive local reservation ceilings."""

    def __init__(self, store, config):
        super().__init__(store, config)
        self.open_approval = verify(store, self.summary())

    def remaining(self):
        if self.open_approval != (self.store.get(KEY) or self.store.get(LEGACY)):
            raise IntegrityError("Operating policy changed during dispatch")
        if not self.open_approval:
            return super().remaining()
        if (self.shared is not None or self.store.get(RENEWAL + "-stop")
                or verify(self.store, self.summary()) != self.open_approval):
            raise IntegrityError("Changed approval or stopped scientific review")
        # Internal arithmetic only. Reports and planner requests use JSON null.
        return math.inf

    def _check_limits(self, kind):
        if not self.open_approval:
            super()._check_limits(kind)
