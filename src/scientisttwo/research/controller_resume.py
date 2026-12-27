"""Restart a direct local controller only between fully accounted operations."""

import errno
import time

from ..store import IntegrityError
from .codex_retry import MAX_RETRIES


MAX_RESUMES = 3
EVENT_PREFIX = "live/auto-resume/"


def interruption_code(error):
    """Only a typed, unchained OS failure qualifies. Never interpret model text."""
    if error.__cause__ is not None or error.__context__ is not None:
        return None
    if type(error) in (TimeoutError, ConnectionRefusedError, ConnectionResetError,
                       ConnectionAbortedError, BrokenPipeError):
        return type(error).__name__
    if type(error) in (OSError, BlockingIOError) and error.errno in {
        errno.EAGAIN, errno.EBUSY, errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH,
    }:
        return errno.errorcode[error.errno]
    return None


def resume_count(db):
    keys = [row[0] for row in db.execute(
        "SELECT key FROM events WHERE key GLOB ? ORDER BY key", (EVENT_PREFIX + "*",)
    )]
    if keys != [EVENT_PREFIX + str(i + 1) for i in range(len(keys))] or len(keys) > MAX_RESUMES:
        raise IntegrityError("Unexpected local controller restart history")
    return len(keys)


def record(store, code):
    """The owning process holds the campaign lock during admission."""
    attempt = resume_count(store.db) + 1
    if attempt > MAX_RESUMES:
        raise IntegrityError("Local controller restart limit reached")
    stage = store.get("live_state", {}).get("stage", "created")
    store.event(EVENT_PREFIX + str(attempt), stage,
                f"Restarting local controller after {code} (attempt {attempt}/{MAX_RESUMES})")


def _replayable(store, row, allow_timeout_retries):
    if row["status"] == "success":
        return True
    # A paid but invalid domain response is never repeated. The controller
    # revalidates it before using the existing correction slot on resume.
    if row["status"] == "failed":
        from .output_recovery import PREFIX
        key = row["key"].removeprefix("model/").rsplit("/", 1)[0]
        if store.db.execute("SELECT 1 FROM calls WHERE key=?", (PREFIX + key,)).fetchone():
            return True
    # A retry can be interrupted between a verified failure and the next
    # reservation. Only the original loop can spend its remaining allowance.
    # paper_dispatches independently verifies the failure against the wire.
    ordinal = row["key"].rpartition("/")[2]
    if row["status"] != "failed" or not ordinal.isdecimal() or int(ordinal) >= MAX_RETRIES:
        return False
    result = store.json(row["result_ref"])
    return (result.get("retryable") is True and result.get("usage_known") is True
            and (result.get("timeout") is False or allow_timeout_retries))


def settled(store, *, allow_timeout_retries, summary=None):
    """Require paper_dispatches verification as well before every admission."""
    db = store.db
    if (db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone()
            or db.execute(
                "SELECT 1 FROM metadata m WHERE m.key GLOB 'research/literature/request/*' "
                "AND NOT EXISTS (SELECT 1 FROM calls c WHERE c.key=m.key) LIMIT 1"
            ).fetchone()):
        return False
    last = {}
    calls = tokens = 0
    for row in db.execute("SELECT * FROM live_operations ORDER BY rowid"):
        if (not row["result_ref"] or row["tokens"] is None
                or row["status"] not in {"success", "execution_failed", "invalid", "timeout", "failed"}):
            return False
        if row["kind"] == "model":
            last[row["key"].rsplit("/", 1)[0]] = row
            calls += 1
            tokens += row["tokens"]
        elif row["kind"] not in {"experiment", "probe"}:
            return False
    if summary is not None and (
        not summary["usage_complete"] or summary["unknown_calls"]
        or calls != summary["claimed_calls"] or calls != summary["completed_receipts"]
        or tokens != summary["known_observed_tokens"]
    ):
        return False
    return all(_replayable(store, row, allow_timeout_retries) for row in last.values())


def admit(store, config, summary, code, *, verify, allow_timeout_retries):
    """Wait under the caller's campaign lock and recheck before recording a restart."""
    stop = store.root / ".no-auto-resume"
    attempt = resume_count(store.db) + 1
    deadline = summary["policy"]["expires_at"]
    delay = 2 ** (attempt - 1)
    state = store.get("live_state", {})
    spec = store.get("live_spec_ref")
    status = state.get("status")
    if (attempt > MAX_RESUMES or stop.exists() or stop.is_symlink()
            or not (status in (None, "running")
                    or (status == "blocked" and state.get("outcome") == "blocked"))
            or not spec or store.get("live_final") or store.get("live_frozen")
            or store.get("live_deadline") != deadline
            or deadline <= time.time() + delay
            or summary["claimed_calls"] >= config.max_calls
            or (config.token_stop_threshold is not None and summary["known_observed_tokens"] >= config.token_stop_threshold)
            or not settled(store, summary=summary, allow_timeout_retries=allow_timeout_retries)):
        return False
    time.sleep(delay)
    verify()
    if (stop.exists() or stop.is_symlink() or time.time() >= deadline
            or store.get("live_state", {}) != state or store.get("live_spec_ref") != spec
            or store.get("live_final") or store.get("live_frozen")
            or store.get("live_deadline") != deadline
            or not settled(store, summary=summary, allow_timeout_retries=allow_timeout_retries)):
        return False
    record(store, code)
    return True
