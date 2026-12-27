"""Recover only a lost local CoE replay of an already admitted, frozen program."""
import json
import math
import time
from pathlib import Path

from ..live.runtime import Budget
from ..process import run_process
from ..research.live_pilot_cli import locked_store
from ..store import IntegrityError, canonical, digest
from . import open_budget
from .control import operations
from .sandbox import Worker

LOST = "Local verification interrupted without a completion receipt"
MAX_RETRIES = 3


def _quiescent(inputs):
    """The previous lease must be gone and no live local worker may mount this archive."""
    worker = Worker(inputs)
    worker.check_local()

    def query(*args):
        result = run_process(worker.docker + list(args), 30)
        if result.code or result.timed_out or result.stdout_truncated or result.limit_exceeded:
            raise IntegrityError("Cannot establish local Docker worker state")
        return result.stdout

    ids = query("ps", "--no-trunc", "--filter", "name=scientisttwo-", "--quiet").split()
    for cid in ids:
        mounts = json.loads(query("inspect", "--format", "{{json .Mounts}}", cid))
        if any(m.get("Destination") == "/src" and (
                m.get("Type") != "bind" or Path(m["Source"]).resolve() == inputs.data.resolve()) for m in mounts):
            return False
    worker.check()
    return True


def lost(request, key):
    return dict(ok=False, error=LOST, source=digest(request["code"].encode()),
                interrupted_replay=key, request_hash=digest(canonical(request)))


def next_attempt(store, operation, request):
    """Keep each lost reservation and charge a distinct retry. Never retry a measured failure."""
    base = operation
    for index in range(MAX_RETRIES + 1):
        row = store.db.execute("SELECT * FROM live_operations WHERE key=?", (operation,)).fetchone()
        if not row or row["status"] != "failed" or not row["result_ref"]:
            return operation
        receipt = store.json(row["result_ref"])
        if "interrupted_replay" not in receipt:
            return operation
        if (not base.startswith("experiment/coe/replay/") or row["kind"] != "experiment"
                or row["request_hash"] != digest(canonical(request))
                or store.json(store.get("request/" + operation)) != request
                or receipt != lost(request, operation) or index == MAX_RETRIES):
            raise IntegrityError("Changed or exhausted local replay recovery")
        operation = f"{base}/recovery-{index + 1}"


def recover(job, control):
    """Called under the controller lease. Never resolve model calls, other jobs or live workers."""
    from .coe import _retained
    from .ledger import verify_operations
    if job.mode.value != "revision" or job.native_volumes:
        return False
    inputs = job.inputs()
    with locked_store(job.output) as store:
        rows = operations(store)
        if not rows or control.inspect()["unfinished"] != 1:
            return False
        row = rows[-1]
        key = row["key"]
        if (row["kind"] != "experiment" or not key.startswith("experiment/coe/replay/")
                or row["status"] != "running" or row["result_ref"] or row["tokens"] or row["seconds"]
                or not store.get("revision/result") or store.get("revision/coe")
                or not (open_budget.verify(store, rows) or job.open_budget and job.upgrade)):
            return False
        if store.verify() or store.json(store.get("revision/input")) != job.identity(inputs):
            raise IntegrityError("Changed project or ledger before local replay recovery")
        verify_operations(store, pending_replay=row)
        status = json.loads((store.root / "status.json").read_bytes())
        terminal = store.json(store.get("revision/result"))
        request = store.json(store.get("request/" + key))
        if (terminal["synthetic"] or canonical(terminal) != (store.root / "result.json").read_bytes()
                or set(request) != {"code", "task", "image"} or request["image"] != inputs.config.python_image
                or digest(canonical(request)) != row["request_hash"]
                or status["stage"] != "experiment" or status["operation"] != key
                or status["operations"] != len(rows) or status["source"] != digest(request["code"].encode())
                or not math.isfinite(status["time"]) or not 0 < status["time"] <= time.time()):
            return False
        candidates = _retained(store, rows[:-1], terminal["submission"]["round"])
        bases = ["experiment/coe/replay/" + name for name, _, req, _ in candidates
                 if canonical(req) == canonical(request) and next_attempt(
                     store, "experiment/coe/replay/" + name, request) == key]
        if len(bases) != 1 or key == f"{bases[0]}/recovery-{MAX_RETRIES}":
            return False
        inputs.check()
        if not _quiescent(inputs):
            return False
        # Timestamp measures the reservation, including interruption, never scientific runtime.
        Budget(store, inputs.config).finish(key, "failed", lost(request, key), time.time() - status["time"])
        verify_operations(store)
        control.emit("replay_interrupted", operation=key, **control.inspect())
        return True
