"""Observe local response-only Codex turns. Silence alone is never a failure."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import time

from ..backends import strict_json_loads
from ..research.codex_retry import known_startup_warning, transport_notice_counts
from ..store import digest

ACTIVE = ContextVar("revision_call_progress", default=None)
GRACE = 180


@contextmanager
def watching(root, operation):
    token = ACTIVE.set((Path(root), operation))
    try:
        yield
    finally:
        ACTIVE.reset(token)


def clean_startup(stderr):
    """Only an exact, complete advisory is harmless. Unknown or truncated text is never ignored."""
    return stderr in ("", "Reading prompt from stdin...\n") or known_startup_warning(stderr)


def notices(data):
    """Only a complete, empty stream with strict reconnect events is eligible."""
    if not data or not data.endswith(b"\n"):
        return 0
    try:
        text = data.decode()
        events = [strict_json_loads(line) for line in text.splitlines()]
        if len(events) < 3 or events[1] != {"type": "turn.started"}:
            return 0
        first = events[0]
        if (first.get("type") != "thread.started" or set(first) - {"type", "thread_id"}
                or "thread_id" in first and not re.fullmatch(
                    r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", first["thread_id"], re.I)):
            return 0
        if any(set(e) != {"type", "message"} or e["type"] != "error" for e in events[2:]):
            return 0
        count = transport_notice_counts(text)["recognized"]
        return count if count == len(events) - 2 else 0
    except (AttributeError, TypeError, ValueError, RecursionError):
        return 0


class Watch:
    def __init__(self, root, operation, response):
        self.operation = operation
        self.file = root / ("progress-" + digest(operation.encode())[:20] + ".json")
        self.response = response
        self.start = self.changed = self.next_report = time.monotonic()
        self.counts = None
        self.disconnects = 0

    def __call__(self, counts, stdout, stderr):
        now = time.monotonic()
        if self.counts != counts:
            self.counts = counts
            self.changed = now
            clean = stderr is not None and clean_startup(stderr.decode(errors="replace"))
            self.disconnects = notices(stdout) if clean else 0
        quiet = now - self.changed
        if now >= self.next_report:
            from .ledger import write
            self.next_report = now + 20
            try:
                write(self.file, dict(operation=self.operation, checked=time.time(), elapsed=now-self.start,
                                      stdout_bytes=counts[0], stderr_bytes=counts[1], quiet_seconds=quiet,
                                      transport_notices=self.disconnects))
            except (OSError, RuntimeError, ValueError):
                pass  # A failed status display cannot interrupt a paid call.
        if self.disconnects >= 2 and quiet >= GRACE:
            try:
                self.response.lstat()
            except FileNotFoundError:
                return True
            except OSError:
                pass
        return False
