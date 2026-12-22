"""Read-only recovery diagnostics for existing-paper runs."""
import fcntl
import json
import time
from pathlib import Path

from ..integrations.paperorchestra.cli import readonly_campaign
from ..store import IntegrityError
from .ledger import retry_allowed, terminated_timeout, verify_operations
from .workflow import sources


def existing(output: Path):
    database = output / "campaign.sqlite"
    lock = output / ".campaign.lock"
    if (output.is_symlink() or database.is_symlink() or not database.is_file()
            or lock.is_symlink() or (output / "artifacts").is_symlink()):
        raise ValueError("Expected an existing local revision directory")


def _check_searches(root):
    for path in root.glob("round-*/search"):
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
        _check_searches(store.root)
        versions = store.get("revision/versions", [])
        changed = bool(versions and store.json(versions[-1]) != sources())
        deadline = store.get("live_deadline")
        counts = {kind: sum(row["kind"] == kind for row in rows) for kind in ("model", "experiment")}
        tokens = sum(row["tokens"] for row in rows)
        failed = [r for r in rows if r["status"] == "failed"]
        state, action = "stopped", "resume"
        if changed:
            action = "review_source_change"
        if ((deadline is not None and deadline <= time.time())
                or counts["model"] >= inputs.config.max_calls
                or counts["experiment"] >= inputs.config.max_experiments
                or tokens >= inputs.config.token_stop_threshold):
            state, action = "budget_reached", "inspect_budget"
        if rows and rows[-1]["kind"] == "model" and rows[-1]["status"] == "failed":
            last = rows[-1]
            result = store.json(last["result_ref"])
            config = inputs.identity["config"]
            if state != "budget_reached" and (last["key"].endswith("/3")
                    or not retry_allowed(store, last, result, config)):
                state, action = "blocked", "inspect_failed_call"
                if terminated_timeout(last, result, config):
                    action = "confirm_local_termination"
        verdicts = store.db.execute(
            "SELECT value FROM metadata WHERE key GLOB 'round-*/verdict'").fetchall()
        # This is a progress hint. Only the workflow can replay and validate the verdict.
        if any(store.json(json.loads(row["value"]))["review"]["score"] >= 8 for row in verdicts):
            state, action = "threshold_recorded", "inspect_scores"
        return dict(state=state, action=action, source_changed=changed, deadline=deadline,
                    verdicts=len(verdicts),
                    operations=counts, failed_operations=len(failed), observed_tokens=tokens,
                    unknown_usage=sum(r["kind"] == "model" for r in failed),
                    **({"operation": rows[-1]["key"]} if action == "confirm_local_termination" else {}))
