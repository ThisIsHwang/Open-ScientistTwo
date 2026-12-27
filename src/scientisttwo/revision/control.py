"""Handoff at accounted boundaries. Never interrupt another controller or edit a live database."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
import uuid

from ..integrations.paperorchestra.cli import readonly_campaign
from ..research.harness import latest
from ..store import IntegrityError, canonical, digest
from .ledger import write
from . import open_budget
from .recovery import existing
from .workflow import sources


class YieldCampaign(RuntimeError):
    pass


def locked(root):
    path = root / ".campaign.lock"
    if path.is_symlink():
        raise IntegrityError("Unsafe campaign lock")
    if not path.exists():
        return False
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def operations(store):
    if not store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_operations'").fetchone():
        return []
    return list(map(dict, store.db.execute("SELECT * FROM live_operations ORDER BY rowid")))


def snapshot(root, anchor=None):
    """Check a completed prefix plus an optional single in-flight request, without taking ownership."""
    existing(root)
    with readonly_campaign(root) as store:
        store.db.execute("BEGIN")
        rows = operations(store)
        deadline = store.get("live_deadline")
        identity = store.get("revision/input") or store.get("live_spec_ref")
        unresolved = [r for r in rows if r["status"] == "running" or not r["result_ref"]]
        if not identity or (rows and not deadline):
            raise IntegrityError("Missing launch identity or campaign deadline")
        if len(unresolved) > 1 or unresolved and unresolved[0] != rows[-1]:
            raise IntegrityError("Ambiguous live operations")
        if anchor is None:
            n = len(rows) - len(unresolved)
            anchor = dict(input=identity, deadline=deadline, count=n, prefix=digest(canonical(rows[:n])),
                          pending=[(r["key"], r["request_hash"]) for r in unresolved])
        else:
            n = anchor["count"]
            if (identity != anchor["input"] or anchor["deadline"] is not None and deadline != anchor["deadline"]
                    or n + len(anchor["pending"]) > len(rows)
                    or digest(canonical(rows[:n])) != anchor["prefix"]
                    or any((rows[n]["key"], rows[n]["request_hash"]) != tuple(item) for item in anchor["pending"])):
                raise IntegrityError("Handoff no longer matches the original ledger")
        if deadline is not None and anchor["deadline"] is None:
            anchor = dict(anchor, deadline=deadline)
        values = dict(study=latest(store), operations=len(rows), observed_tokens=sum(r["tokens"] or 0 for r in rows),
                      unknown_usage=sum(r["kind"] == "model" and r["status"] == "failed" for r in rows),
                      last=rows[-1]["key"] if rows else None,
                      last_status=rows[-1]["status"] if rows else None, deadline=deadline,
                      unfinished=len(unresolved), completed_original=len(rows)-len(unresolved) >=
                      anchor["count"] + len(anchor["pending"]))
        if store.get("revision/input"):
            cfg = store.json(identity)["project"]["config"]
            limit = cfg["token_stop_threshold"]
            for key in ("coe", "coe-resolved"):
                if receipt := store.get("revision/" + key + "-continuation"):
                    limit = store.json(receipt)["token_stop_threshold"]
            values.update(token_stop_threshold=limit, max_calls=cfg["max_calls"],
                          max_experiments=cfg["max_experiments"],
                          calls=sum(r["kind"] == "model" for r in rows),
                          experiments=sum(r["kind"] == "experiment" for r in rows),
                          model=cfg["model"])
            open_budget.report(store, rows, values)
        return anchor, values


def control_dir(root):
    return root.parent / ("." + root.name + ".scientisttwo")


def read(path):
    if path.is_symlink():
        raise IntegrityError("Unsafe supervisor file")
    return json.loads(path.read_bytes()) if path.exists() else {}


class Control:
    def __init__(self, root, mode, *, version=None):
        self.root = Path(root)
        self.folder = control_dir(root)
        self.owner = uuid.uuid4().hex
        self.engine = digest(canonical(sources()))
        self.meta = dict(controller=os.getpid(), owner=self.owner, mode=mode, implementation=self.engine,
                         version=version, started=time.time())
        self.anchor = None

    def emit(self, phase, **changes):
        data = dict(self.meta, phase=phase, checked=time.time(), **changes)
        write(self.folder / "status.json", data)
        return data

    @contextmanager
    def lease(self):
        if self.folder.is_symlink():
            raise IntegrityError("Unsafe supervisor directory")
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = self.folder / "controller.lock"
        if lock.is_symlink():
            raise IntegrityError("Unsafe supervisor lock")
        with lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def inspect(self):
        self.anchor, data = snapshot(self.root, self.anchor)
        return data

    def wait(self, interval, *, opening=False):
        while True:
            state = self.inspect()
            if not locked(self.root):
                return state
            if not opening and state["deadline"] and time.time() >= state["deadline"]:
                return state
            self.emit("waiting_for_release" if state["completed_original"] else "waiting_for_operation", **state)
            time.sleep(interval)

    def checkpoint(self, operation):
        request = read(self.folder / "handoff.json")
        if (request.get("owner") == self.owner and request.get("until", 0) > time.time()
                and request.get("input") == self.anchor["input"]):
            raise YieldCampaign("A verified replacement requested the next safe checkpoint")
        self.emit("executing", next_operation=operation, **self.inspect())

    def request_yield(self, interval, *, opening=False):
        """A second approved version may request a cooperative handoff, never a process signal."""
        if self.folder.is_symlink():
            raise IntegrityError("Unsafe supervisor directory")
        active = read(self.folder / "status.json")
        if not active.get("owner") or active["mode"] != self.meta["mode"]:
            raise IntegrityError("No matching active supervisor")
        if active["implementation"] == self.engine:
            raise BlockingIOError("An identical supervisor is already active")
        anchor, state = snapshot(self.root)
        if not opening and state["deadline"] and state["deadline"] <= time.time():
            raise IntegrityError("Expired handoff request")
        write(self.folder / "handoff.json", dict(owner=active["owner"], input=anchor["input"],
              replacement=self.engine, until=time.time() + max(60, interval*4)))
        self.anchor = anchor
