"""Read-only campaign status independent of the detailed receipt auditor."""

import json
from pathlib import Path
import sqlite3
import time


def snapshot(root, *, alive):
    """Read one SQLite snapshot and never report a dead controller as running."""
    path = Path(root).resolve() / "campaign.sqlite"
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)
    try:
        db.execute("BEGIN")
        row = db.execute("SELECT value FROM metadata WHERE key='live_state'").fetchone()
        state = json.loads(row[0]) if row else {}
        counts = {}
        for status, count in db.execute(
            "SELECT status,count(*) FROM live_operations WHERE kind='model' GROUP BY status"
        ):
            counts[status] = count
        known, unknown = db.execute(
            "SELECT coalesce(sum(tokens),0),count(*)-count(tokens) FROM live_operations "
            "WHERE kind='model' AND status!='running'"
        ).fetchone()
        status = state.get("status", "starting")
        if not alive and status in ("starting", "running"):
            status = "controller_exited"
        return dict(state=status, stage=state.get("stage"), outcome=state.get("outcome"),
                    controller=alive, counts=counts, known_tokens=known, unknown_calls=unknown)
    finally:
        db.close()


def observe(root, alive, audit, publish, *, interval=12, sleep=time.sleep):
    """Report degraded health immediately. Retry reads, never a paid operation.

    The owning supervisor supplies liveness. Publish only exception types on
    failure because exception text can include private inputs or credentials.
    """
    failures = 0
    while True:
        running = alive()
        try:
            data = snapshot(root, alive=running)
        except Exception as error:
            data = dict(controller=running, state="unavailable", snapshot_error=type(error).__name__)
        try:
            if "snapshot_error" not in data:
                data["audit"] = audit()
        except Exception as error:
            data["audit_error"] = type(error).__name__
        try:
            publish(data)
            failed = "audit_error" in data or "snapshot_error" in data
        except OSError:
            failed = True
        failures = failures + 1 if failed else 0
        if not running and (not failed or failures >= 4):
            return data
        sleep(min(interval, 2 ** min(failures - 1, 2)) if failed else interval)
