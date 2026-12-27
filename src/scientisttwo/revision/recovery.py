"""Read-only recovery diagnostics for existing-paper runs."""
import fcntl
import json
import time
from pathlib import Path

from ..integrations.paperorchestra.cli import readonly_campaign
from ..store import IntegrityError, canonical
from .coe import audit_key
from . import audit_continuation as continuation
from .numeric import OPT_IN
from .reconcile import AMENDMENTS, STOP as RECONCILIATION_STOP, rejection_receipt
from .resolve import BOUND as RESOLUTION, FAILED, FINAL, FIT, LAYOUT_FAILED, boundary, layout_boundary
from .screening import BOUNDARY
from .strengthen import BOUND, validate_boundary
from ..research.coe import DIMENSIONS, result_stands
from .paths import method_name, result_name, verify_resolution
from .dispatch import can_edit, can_split, discarded_rewrite, high_start, discard_action
from .ledger import retry_allowed, terminated_timeout, verify_operations
from .extension import verify_extension
from .workflow import SCHEDULE, sources


def existing(output: Path):
    database = output / "campaign.sqlite"
    lock = output / ".campaign.lock"
    if (output.is_symlink() or database.is_symlink() or not database.is_file()
            or lock.is_symlink() or (output / "artifacts").is_symlink()):
        raise ValueError("Expected an existing local revision directory")


def _check_searches(root):
    for path in [*root.glob("round-*/search"), *root.glob("coe*/search")]:
        if path.is_symlink() or path.parent.is_symlink():
            raise IntegrityError("Invalid revision search directory")
        with readonly_campaign(path) as cache:
            if cache.verify():
                raise IntegrityError("Damaged search cache")
            pending = cache.db.execute("""
                SELECT value FROM metadata WHERE key GLOB 'research/literature/request/*'
                AND NOT EXISTS (SELECT 1 FROM calls WHERE calls.key = metadata.key)""")
            if any("retry_ready" not in json.loads(row["value"]) for row in pending):
                raise IntegrityError("Unresolved literature request. Refusing duplicate search")


def _outcome(store, terminal, count, schedule):
    last = f"round-{count - 1:03d}"
    ref = store.get(last + "/verdict")
    path = store.root / (result_name(store) + ".json")
    if (not ref or not schedule or terminal["schedule"] != schedule or terminal["verdict"] != ref
            or path.is_symlink() or path.read_bytes() != canonical(terminal)):
        raise IntegrityError("Invalid terminal outcome")
    submission = terminal["submission"]
    verdict = store.json(ref)
    meta = verdict["meta"]["decision"]
    method = store.get(last + "/" + method_name(store, last))
    if (submission["round"] != count - 1 or submission["meta_for_decision"] is not True
            or submission["score"] != verdict["review"]["score"] or submission["meta"] != meta
            or terminal["synthetic"] != verdict["synthetic"] or terminal["refinement"] != method
            or any(submission[k] != v for k, v in verdict["binding"].items())):
        raise IntegrityError("Terminal result does not match the last review")
    if meta == "Accept" and not method:
        expected = "meta_accepted"
    elif meta == "Refine" and method and store.json(method)["promoted"] is False:
        expected = "retained_incumbent"
    elif meta == "Refine" and not method and submission["method_round"] == SCHEDULE["meta_rounds"]:
        expected = "refinement_limit"
    else:
        raise IntegrityError("Unconfirmed final decision")
    if terminal["outcome"] != expected:
        raise IntegrityError("Outcome conflicts with the meta-review")
    return expected


def inspect_run(inputs, output):
    """Do not start the clock, reserve work, call a provider, or acquire a writer lock."""
    existing(output)
    lock = output / ".campaign.lock"
    if lock.exists():
        with lock.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"state": "busy", "action": "wait"}
    with readonly_campaign(output) as store:
        store.db.execute("BEGIN")
        ref = store.get("revision/input")
        if not ref or store.verify():
            raise IntegrityError("Invalid revision store")
        if store.json(ref) != dict(protocol="existing-paper-v1", project=inputs.identity, threshold=8):
            raise IntegrityError("Project, protocol or budget changed on resume")
        rows = verify_operations(store)
        extension = verify_extension(store, inputs, rows)
        _check_searches(store.root)
        versions = store.get("revision/versions", [])
        changed = bool(versions and store.json(versions[-1]) != sources())
        deadline = store.get("live_deadline")
        counts = {kind: sum(row["kind"] == kind for row in rows) for kind in ("model", "experiment")}
        tokens = sum(row["tokens"] for row in rows)
        failed = [r for r in rows if r["status"] == "failed"]
        optional = {}
        state, action = "stopped", "resume"
        if changed:
            action = "review_source_change"
        from . import open_budget
        approval = open_budget.verify(store, rows)
        if not approval and ((deadline is not None and deadline <= time.time())
                or counts["model"] >= inputs.config.max_calls
                or counts["experiment"] >= inputs.config.max_experiments
                or (inputs.config.token_stop_threshold is not None and tokens >= inputs.config.token_stop_threshold)):
            state, action = "budget_reached", "inspect_budget"
        if rows and rows[-1]["kind"] == "model" and rows[-1]["status"] == "failed":
            last = rows[-1]
            result = store.json(last["result_ref"])
            config = inputs.identity["config"]
            request = store.json(store.get("request/" + last["key"]))
            discarded = (extension and extension["operation"] == last["key"]) or discard_action(
                store, last, request, result, config)
            if state != "budget_reached" and not discarded and (last["key"].endswith("/3")
                    or not retry_allowed(store, last, result, config)):
                state, action = "blocked", "inspect_failed_call"
                if discarded_rewrite(last, request, result, config, include_optional=False):
                    action = "confirm_discarded_rewrite"
                elif terminated_timeout(last, result, config):
                    action = "confirm_local_termination"
                    if can_split(store, last, request):
                        optional["can_split_next"] = True
                    elif can_edit(store, last, request):
                        optional["can_edit_next"] = True
        from . import linked
        linked_mode = linked.validate(store, rows)
        forked = bool(linked_mode and linked_mode.get("start"))
        verdicts = store.db.execute(
            "SELECT count(*) FROM metadata WHERE key GLOB 'round-*/verdict'").fetchone()[0]
        # A peer score of eight closes a peer cycle, not the campaign. Only
        # workflow replay can establish the underlying scientific decision.
        schedule = store.get("revision/schedule")
        if schedule and store.json(schedule)["policy"] != SCHEDULE:
            raise IntegrityError("Revision schedule changed")
        verify_resolution(store, inputs)
        result = store.get("revision/" + result_name(store))
        mode = store.get(OPT_IN)
        info = {"verify_numbers": store.json(mode)["enabled"]} if mode else {}
        if linked_mode:
            info["source_linked"] = True
            if forked:
                info["inherited_operations"] = linked_mode["start"]
        stop = store.get("revision/evidence-stop")
        original_stop = validate_boundary(store, rows)
        if original_stop:
            info["strengthening_bound"] = True
        if stop and (not original_stop or stop != store.json(store.get(BOUND))["stop"]):
            bound = store.json(stop)
            stage = bound["stage"]
            last = f"round-{verdicts - 1:03d}"
            phases = {last, last + "/reconcile"}
            if original_stop:
                phases.add(original_stop["stage"] + "/strengthen")
            if (result or stage not in phases
                    or store.get(last + "/revision") or bound["operations"] != len(rows)):
                raise IntegrityError("Invalid evidence stop")
            evidence = store.json(bound["evidence"])
            path = store.root / stage / "evidence.json"
            if (not evidence or any(item["valid"] is not False for item in evidence)
                    or (store.root / last).is_symlink() or path.parent.is_symlink()
                    or path.is_symlink() or path.read_bytes() != canonical(evidence)):
                raise IntegrityError("Invalid rejected evidence")
            state, action = "evidence_exhausted", "inspect_evidence"
            info.update(phase=stage, unverified_tasks=len(evidence))
        rejected = store.get(RECONCILIATION_STOP)
        bound = boundary(store, rows)
        if bound:
            info["resolution_bound"] = True
            from .findings import KEY as COMPARISON, prefix
            from . import prior
            marker = LAYOUT_FAILED if store.get(FIT) else FAILED
            history = prior.split(store, rows, bound)
            frozen = prefix(store, history, bound)[0] if store.get(marker) else rows
            eligible = layout_boundary(store, frozen, bound, inputs.config.pages)
            if store.get(FIT):
                info["resolution_layout_bound"] = True
            elif eligible:
                info["can_fit_resolution"] = True
            if store.get(marker):
                if store.get(COMPARISON):
                    info["comparison_recorded"] = True
                if store.get(prior.PRIOR):
                    info["prior_measurements_bound"] = True
                elif store.get(COMPARISON) and store.get(FIT):
                    report = store.json(store.get(COMPARISON))["comparison"]
                    if any(v["earlier_id"] for v in report["remaining"]):
                        info["can_recover_prior"] = True
                if store.get(prior.STOP):
                    from .findings import FINAL_KEY
                    if not store.get(prior.PRIOR):
                        raise IntegrityError("Missing prior evidence boundary")
                    prefix(store, rows[:linked_mode["start"]] if forked else rows, bound, after_prior=True)
                    info["prior_comparison_recorded"] = bool(store.get(FINAL_KEY))
                if not forked and (not store.get(prior.PRIOR) or store.get(prior.STOP)):
                    if result or store.get(bound["phase"].split("/")[0] + "/revision"):
                        raise IntegrityError("Invalid resolution stop")
                    state, action = "numeric_resolution_exhausted", "inspect_amendments"
                    info.update(phase=bound["phase"] + "/resolution")
        if rejected and (not bound or rejected != store.json(store.get(RESOLUTION))["stop"]):
            last = f"round-{verdicts - 1:03d}"
            if (not verdicts or result or state == "evidence_exhausted"
                    or store.json(rejected) != rejection_receipt(store, rows, last, store.root / last / "reconcile")):
                raise IntegrityError("Invalid reconciliation stop")
            state, action = "reconciliation_exhausted", "inspect_amendments"
            info.update(phase=last + "/reconcile", amendments=AMENDMENTS)
            if not bound and FINAL in store.json(rejected)["files"] and info.get("verify_numbers"):
                final = json.loads((store.root / last / "reconcile" / FINAL).read_bytes())
                if final["passed"] is False and final["issues"]:
                    info.update(can_resolve_numbers=True, findings=len(final["issues"]))
        from .appendix import RECOVER, EXHAUSTED
        if store.get(RECOVER):
            info.update(appendix_layout_recovery=True)
        from . import focused
        if store.get(focused.BOUND):
            info.update(focused_findings=True)
            if store.get(focused.LAYOUT):
                info.update(focused_layout=True)
            if store.get(focused.FINISHED if store.get(focused.LAYOUT) else focused.HALT):
                if result:
                    raise IntegrityError("Conflicting focused stop")
                state, action = "focused_findings_exhausted", "inspect_finding_decisions"
        elif store.get(linked.STOP) and (not store.get(RECOVER) or store.get(EXHAUSTED)):
            if not linked_mode or result:
                raise IntegrityError("Conflicting linked stop")
            state, action = "source_linked_exhausted", "inspect_source_map"
            info.update(phase=store.json(store.get(linked.STOP))["phase"])
        if result:
            terminal = store.json(result)
            outcome = _outcome(store, terminal, verdicts, schedule)
            key = audit_key(store)
            audit = store.get("revision/" + key)
            if audit:
                report = store.json(audit)
                path = store.root / (key + ".json")
                checks = report["coe_checks"]
                if (report["terminal"] != result or report["submission"] != terminal["submission"]
                        or set(checks) != set(DIMENSIONS) or report["result_stands"] != result_stands(checks)
                        or path.is_symlink() or path.read_bytes() != canonical(report)):
                    raise IntegrityError("Invalid terminal audit")
                continuation.verify_files(store, key, report, verdicts - 1)
                if report.get("stop_reason"):
                    info["stop_reason"] = report["stop_reason"]
                if "correction_history" not in report and (report.get("correction") or {}).get("applied"):
                    info["legacy_correction"] = True
                handoff = continuation.validate(store, key, rows, inputs.config)
                extended = store.get("revision/" + key + "-continued")
                if extended and not handoff:
                    raise IntegrityError("Unbound extended audit")
                if handoff:
                    info.update(correction_threshold=handoff["token_stop_threshold"],
                                continuation_pending=not bool(extended))
                    if extended:
                        report = store.json(extended)
                        path = store.root / (key + "-continued.json")
                        checks = report["coe_checks"]
                        if (report["previous_audit"] != audit or report["terminal"] != result
                                or report["submission"] != terminal["submission"]
                                or report["continuation"] != store.get(continuation.marker(key))
                                or set(checks) != set(DIMENSIONS)
                                or report["result_stands"] != result_stands(checks)
                                or path.is_symlink() or path.read_bytes() != canonical(report)):
                            raise IntegrityError("Invalid extended audit")
                        continuation.verify_files(store, key, report, verdicts - 1)
                        info.pop("legacy_correction", None)
                        if report.get("stop_reason"):
                            info["stop_reason"] = report["stop_reason"]
                info.update(coe_checks=checks, result_stands=report["result_stands"], audited=report["audited"])
            if info.get("continuation_pending"):
                if state != "blocked":
                    if not approval and (deadline <= time.time() or (info["correction_threshold"] is not None
                            and tokens >= info["correction_threshold"])
                            or counts["model"] >= inputs.config.max_calls):
                        state, action = "budget_reached", "inspect_budget"
                    else:
                        state, action = "coe_pending", "review_source_change" if changed else "resume"
            elif audit or not store.get(BOUNDARY):
                state, action = outcome, "inspect_result"
            else:
                info.update(outcome=outcome, coe_pending=True)
                if state == "stopped":
                    state = "coe_pending"
        if approval:
            optional.update(open_approval=approval, prior_deadline=deadline, token_stop_threshold=None)
            deadline = None
        return dict(**info, state=state, action=action, source_changed=changed, deadline=deadline,
                    verdicts=verdicts, **optional,
                    operations=counts, failed_operations=len(failed), observed_tokens=tokens,
                    unknown_usage=sum(r["kind"] == "model" for r in failed),
                    **({"future_effort": "high"} if high_start(store, rows) is not None else {}),
                    **({"operation": rows[-1]["key"]} if action in (
                        "confirm_local_termination", "inspect_failed_call", "confirm_discarded_rewrite") else {}))
