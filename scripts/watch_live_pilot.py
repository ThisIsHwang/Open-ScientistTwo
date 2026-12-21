#!/usr/bin/env python3
"""Watch a direct Codex pilot and resume only at verified operation boundaries."""

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
import fcntl
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from scientisttwo.live.models import LiveSpec
from scientisttwo.research import codex_retry, controller_resume
from scientisttwo.research.live_pilot import (
    LocalPaperPolicy, _validated_dispatches, _verify_prepared_sources, paper_dispatches,
)
from scientisttwo.store import Store
from scientisttwo.studies import media_relay as relay


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    calls: int = 0
    operations: int = 0


class Checkpoint(Store):
    """Read the locked database snapshot without initializing a new campaign."""

    def __init__(self, root, db):
        self.root, self.db = root, db


def receipts(root):
    """Validate each existing response without making a model request."""
    for path in (root / "model-ledger/claims").iterdir():
        if path.is_symlink() or not path.is_dir():
            raise ValueError("Unexpected ledger entry")
        claim = relay.read_json(path / "claim.json", relay.REQUEST_LIMIT + 4096)
        if path.name != claim["request"]["request_id"]:
            raise ValueError("Claim identity differs")
        yield (claim, relay.read_json(path / "dispatch.json", 16384),
               relay.read_json(path / "response.json", relay.RESPONSE_LIMIT))


def diagnose(root, db, *, paper=False):
    def saved(key):
        row = db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    state = saved("live_state") or {}
    if state.get("status") == "complete":
        return Decision("done", "campaign_complete")
    if saved("live_final") or saved("live_frozen"):
        return Decision("hold", "final_evaluation_boundary")
    if paper:
        if not saved("paper/protocol") or saved("live_pilot_launch_ref"):
            return Decision("hold", "requires_native_paper_protocol")
        pending = db.execute(
            "SELECT 1 FROM metadata m WHERE m.key LIKE 'research/literature/request/%' "
            "AND NOT EXISTS (SELECT 1 FROM calls c WHERE c.key=m.key) LIMIT 1"
        ).fetchone()
        if pending:
            return Decision("hold", "literature_request_uncommitted")
    if saved("inherited_model_accounting_ref") or (not paper and not saved("live_pilot_launch_ref")):
        return Decision("hold", "requires_original_direct_pilot")
    backend = saved("live_backend") or {}
    if backend.get("backend") != "codex" or backend.get("synthetic") is not False:
        return Decision("hold", "requires_direct_codex")
    deadline = saved("live_deadline")
    if not deadline or time.time() >= deadline:
        return Decision("hold", "deadline_reached")
    if db.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone():
        return Decision("hold", "uncommitted_job")
    active = db.execute("SELECT kind FROM live_operations WHERE status='running' LIMIT 1").fetchone()
    if active:
        reason = "model_outcome_uncommitted" if active[0] == "model" else "uncommitted_operation"
        return Decision("hold", reason)
    status = state.get("status")
    direct = False
    if paper:
        # The live controller decides which service exceptions are recoverable.
        # Never reclassify its blocked result, cancellation or exhausted retries.
        if status != "running":
            return Decision("hold", "paper_controller_stopped")
        if controller_resume.resume_count(db) >= controller_resume.MAX_RESUMES:
            return Decision("hold", "paper_controller_restart_limit")
        if not (spec := saved("live_spec_ref")):
            return Decision("hold", "missing_live_spec")
        store = Checkpoint(root, db)
        config = LiveSpec.model_validate_json(store.read(spec))
        direct = codex_retry.enabled(store, config)
        if direct:
            allow_timeouts = store.get("paper/cli_timeout_recovery", True) is True
            if not controller_resume.settled(store, allow_timeout_retries=allow_timeouts):
                return Decision("hold", "unsettled_paper_checkpoint")
            _verify_prepared_sources(store, config)
            paper_dispatches(store, config, allow_timeout_retries=allow_timeouts)
    if not direct and db.execute(
        "SELECT 1 FROM live_operations WHERE kind='model' AND status!='success'"
    ).fetchone():
        return Decision("hold", "failed_model_call")
    if status == "blocked":
        outcome = state.get("outcome")
        if outcome in ("invalid_agent_output", "manuscript_revision_limit", "baseline_alignment_failed",
                       "context_protocol_failed", "budget_exhausted"):
            return Decision("hold", outcome)
        reason = str(state.get("reason", "")).lower()
        if not any(text in reason for text in ("cannot connect to the docker daemon", "connection refused",
                                               "temporarily unavailable", "connection reset")):
            return Decision("hold", "controller_blocked")
        cause = "transient_service_failure"
    elif status in ("running", "interrupted"):
        cause = "controller_interrupted" if status == "interrupted" else "runner_exited_between_operations"
    else:
        return Decision("hold", "unrecognized_state")

    policy_type = LocalPaperPolicy if paper else relay.RelayPolicy
    policy = policy_type.from_mapping(relay.read_json(root / "model-ledger/policy.json", 4096))
    if policy.expires_at != deadline or policy.model != backend.get("model"):
        return Decision("hold", "policy_mismatch")
    calls, tokens = db.execute(
        "SELECT count(*), coalesce(sum(tokens),0) FROM live_operations WHERE kind='model'"
    ).fetchone()
    if ref := saved("seed_prefix_ref"):
        from scientisttwo.research.seed_checkpoint import check_prefix
        history=check_prefix(db,root,ref)
        if (policy.max_calls!=history["max_new_calls"] or policy.token_stop_threshold!=history["stop_after_new_tokens"]
                or policy.expires_at!=history["deadline"]):
            return Decision("hold","seed_policy_mismatch")
        calls -= history["replayed_calls"]
        tokens -= history["recorded_tokens"]
    if not direct:
        totals = _validated_dispatches(receipts(root), policy, paper_harness=paper)
        if calls != totals["calls"] or tokens != totals["tokens"]:
            return Decision("hold", "usage_mismatch", calls)
    if calls >= policy.max_calls:
        return Decision("hold", "call_budget_reached", calls)
    if policy.token_stop_threshold is not None and tokens >= policy.token_stop_threshold:
        return Decision("hold", "token_threshold_reached", calls)
    operations = db.execute("SELECT count(*) FROM live_operations").fetchone()[0]
    return Decision("resume", cause, calls, operations)


def inspect(root, *, paper=False, reserve=None):
    stop = root / ".no-auto-resume"
    if stop.exists() or stop.is_symlink():
        return Decision("hold", "operator_stop")
    write = paper and reserve is not None
    try:
        with (root / ".campaign.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
            except BlockingIOError:
                return Decision("active", "controller_holds_lock")
            uri = (root / "campaign.sqlite").as_uri() + ("?mode=rw" if write else "?mode=ro")
            with closing(sqlite3.connect(uri, uri=True)) as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                decision = diagnose(root, db, paper=paper)
                if write and decision.action == "resume" and reserve == decision:
                    if stop.exists() or stop.is_symlink():
                        return Decision("hold", "operator_stop")
                    store = Checkpoint(root, db)
                    if time.time() >= store.get("live_deadline"):
                        return Decision("hold", "deadline_reached")
                    controller_resume.record(store, "process exit")
                return decision
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RuntimeError) as error:
        # Stored payloads and exception messages can contain private research inputs.
        return Decision("hold", "checkpoint_unverified_" + type(error).__name__)


def report(decision, **extra):
    print(json.dumps({"time": time.time(), **asdict(decision), **extra}), flush=True)


def supervise(root, command, *, delay=5, paper=False):
    def current():
        return inspect(root, paper=True) if paper else inspect(root)

    previous, attempts, last_action = None, 0, None
    while True:
        decision = current()
        if decision.action != last_action:
            report(decision)
        last_action = decision.action
        if decision.action == "active":
            time.sleep(delay)
            continue
        if decision.action != "resume":
            return 0 if decision.action == "done" else 2
        checkpoint = decision.calls, decision.operations
        attempts = attempts + 1 if checkpoint == previous else 1
        previous = checkpoint
        if attempts > 3:
            report(Decision("hold", "no_progress_after_three_attempts", *checkpoint))
            return 2
        # Let a manual restart acquire the lock first. The runner checks it again.
        time.sleep(delay * 2 ** (attempts - 1))
        if (inspect(root, paper=True, reserve=decision) if paper else current()) != decision:
            continue
        report(decision, attempt=attempts)
        try:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, check=False)
        except OSError as error:
            report(Decision("hold", "launcher_" + type(error).__name__))
            return 2
        report(Decision("exited", "runner_signal" if result.returncode < 0 else "runner_exit"),
               returncode=result.returncode)
        if paper and result.returncode:
            return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--allow-live", action="store_true", help="Stay attached and resume safe checkpoints")
    parser.add_argument("--resume-launcher", type=Path, help="Trusted campaign-specific executable accepting --allow-live")
    parser.add_argument("--paper", action="store_true", help="Native ScientistTwo Codex max campaign")
    parser.add_argument("--allow-literature-network", action="store_true")
    args = parser.parse_args()
    if args.paper and args.allow_live and (not args.allow_literature_network or args.resume_launcher):
        parser.error("--paper requires --allow-literature-network and the original native resume command")
    root = args.campaign.resolve(strict=True)
    if not args.allow_live:
        report(inspect(root, paper=args.paper))
        return 0
    if args.paper:
        command = [str(Path(sys.executable).with_name("scientisttwo")), "live", "resume",
                   str(root), "--allow-live", "--allow-literature-network"]
    elif args.resume_launcher:
        command = [str(args.resume_launcher.resolve(strict=True)), "--allow-live"]
    else:
        command = [str(Path(sys.executable).with_name("scientisttwo")), "live-pilot", "resume",
                   str(root), "--allow-live"]
    with (root / ".auto-resume.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report(Decision("active", "watcher_already_attached"))
            return 0
        return supervise(root, command, paper=args.paper)


if __name__ == "__main__":
    raise SystemExit(main())
