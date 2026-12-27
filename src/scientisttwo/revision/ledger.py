"""Durable, role-bound dispatch with a common campaign budget."""
from copy import copy
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from ..backends import BackendError, CodexBackend, failure_diagnostic, jsonl_lines, strict_json_loads
from ..live.output_contracts import AgentOutputError
from ..models import AgentResult
from ..process import UNBOUNDED_OPERATION, run_process
from ..research.codex_retry import timeout_evidence
from ..research.literature import public_transport
from ..research.writer_models import codex_effort, codex_model
from ..store import IntegrityError, canonical, digest
from . import open_budget, progress
from .dispatch import DiscardedProgram, confirmed_interruption, confirmed_limit, high_start, discard_action
from .extension import ArchiveTransition


def write(path, content):
    if not isinstance(content, bytes):
        content = json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    if path.is_symlink():
        raise IntegrityError("Unsafe output path")
    temp = path.with_name("." + path.name + ".tmp")
    temp.unlink(missing_ok=True)
    with temp.open("xb") as stream:
        stream.write(content)
    os.replace(temp, path)


def publish(path, content):
    if path.exists():
        if path.is_symlink() or path.read_bytes() != content:
            raise IntegrityError("Published output changed: " + path.name)
    else:
        write(path, content)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def check_allowance():
    """Require remaining free daily allowance and no draws on prepaid funds."""
    try:
        key = quote(os.environ["OPENALEX_API_KEY"], safe="")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        with opener.open("https://api.openalex.org/rate-limit?api_key=" + key, timeout=20) as response:
            limits = json.load(response)["rate_limit"]
        available = min(1.0 - float(limits["daily_used_usd"]), float(limits["daily_remaining_usd"]))
        if float(limits["prepaid_balance_usd"]) == 0 and available >= 0.03:
            return
    except Exception:
        pass
    raise RuntimeError("Cannot verify remaining free OpenAlex allowance. Resume after reset.") from None


def _preflight(url):
    if url.startswith("https://api.openalex.org/"):
        check_allowance()


def guarded_transport(url, **kwargs):
    return public_transport(url, **kwargs)


guarded_transport.preflight = _preflight


def _model_tokens(result):
    counts = [result.usage.get(key, 0 if result.synthetic else None)
              for key in ("input_tokens", "output_tokens")]
    if any(type(n) is not int or n < 0 for n in counts):
        raise IntegrityError("Invalid model token accounting")
    return sum(counts)


class _CancelledTurn(BackendError):
    def __init__(self, pgid):
        self.pgid = pgid
        super().__init__(f"Verified cancellation of empty local Codex turn (group {pgid})")


def _empty_turn(raw, reaped, output, *, deadline=False):
    """Accept only an empty, response-only turn killed and reaped by our local runner."""
    if (len(reaped) != 1 or type(reaped[0]) is not int or reaped[0] <= 0
            or not progress.clean_startup(raw.stderr)):
        return False
    try:
        output.lstat()  # Includes symlinks and partial or empty response files.
    except FileNotFoundError:
        pass
    except OSError:
        return False
    else:
        return False
    try:
        if raw.stderr:
            # An advisory alone cannot establish a disconnect. At a real deadline,
            # the kill/reap callback and complete empty stream establish cancellation.
            if (not deadline and raw.stderr != "Reading prompt from stdin...\n"
                    and progress.notices(raw.stdout.encode()) < 2):
                return False
            raw = copy(raw)
            raw.stderr = ""
        marker = timeout_evidence(raw, reaped, failure_diagnostic(raw.stdout, raw.stderr),
                                  tools=False, response_only=True)
        if not marker or marker["observed_tokens"] is not None:
            return False
        if "response_only_notices" in marker:
            return True  # Strictly recognized transport notices on one empty turn.
        events = list(map(strict_json_loads, jsonl_lines(raw.stdout)))
        if len(events) == 2:
            start = events.pop(0)
            if (start.get("type") != "thread.started" or set(start) - {"type", "thread_id"}
                    or "thread_id" in start and not re.fullmatch(
                        r"[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}", start["thread_id"], re.I)):
                return False
        return events == [{"type": "turn.started"}]
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
        return False


def _local_execution(argv, timeout, *, stdin):
    reaped = []
    watch = progress.ACTIVE.get()
    options = {}
    if watch and "--output-last-message" in argv:
        options["stall_check"] = progress.Watch(*watch, Path(argv[argv.index("--output-last-message") + 1]))
    raw = run_process(argv, timeout, stdin=stdin, on_timeout_reaped=reaped.append, **options)
    if (raw.timed_out and "--output-last-message" in argv
            and _empty_turn(raw, reaped, Path(argv[argv.index("--output-last-message") + 1]),
                            deadline=timeout is not UNBOUNDED_OPERATION and raw.seconds >= timeout)):
        raise _CancelledTurn(reaped[0])
    return raw


def _check_model(request, row, result, config, legacy, high):
    role, inputs, model = request["role"], request["inputs"], request["model"]
    if (not isinstance(role, str) or not role or not isinstance(inputs, dict)
            or not isinstance(model, str) or not model or not isinstance(request["schema"], dict)):
        raise IntegrityError("Invalid recorded model request")
    base = config.get("model", model)
    effort = "high" if high else codex_effort(base, role, inputs)
    old_writer = legacy and not high and "reasoning_effort" not in request and effort != "max"
    if (model != codex_model(base, role, inputs, legacy=old_writer)
            or not old_writer and request.get("reasoning_effort", "max") != effort):
        raise IntegrityError("Recorded model or effort changed")
    if row["status"] == "failed":
        fields = {"retry", "usage", "reason_sha256"}
        if "cancelled_group" in result:
            fields.add("cancelled_group")
            pgid = result["cancelled_group"]
            if (type(pgid) is not int or pgid <= 0 or result["retry"] is not True
                    or result["reason_sha256"] != digest(str(_CancelledTurn(pgid)).encode())):
                raise IntegrityError("Invalid cancellation receipt")
        if (set(result) != fields
                or type(result["retry"]) is not bool or result["usage"] is not None
                or not re.fullmatch(r"[a-f0-9]{64}", result["reason_sha256"]) or row["tokens"]):
            raise IntegrityError("Invalid recorded model failure")
    else:
        response = AgentResult.model_validate(result, strict=True)
        if role == "rebuttal_coder" and inputs.get("workload_repair") is True and not response.synthetic:
            from .workload_tools import verify
            verify(response.payload, response.usage.get("workspace"))
        if response.model != model or _model_tokens(response) != row["tokens"]:
            raise IntegrityError("Recorded model result or token count changed")


def _check_experiment(request, row, result, config):
    if (not isinstance(request["task"], dict) or not isinstance(request["code"], str)
            or not isinstance(request["image"], str) or not request["image"]
            or request["image"] != config.get("python_image", request["image"])
            or result["source"] != digest(request["code"].encode()) or row["tokens"]
            or result["ok"] is not (row["status"] == "success")):
        raise IntegrityError("Experiment receipt differs from the recorded operation")
    if result["ok"] and (not isinstance(result.get("output"), dict) or not result["output"]
                         or result.get("code") or result.get("timeout") or result.get("truncated")):
        raise IntegrityError("Invalid successful experiment receipt")


def _recorded(store, row, ref, config, *, legacy=False, high=False):
    operation, kind = row["key"], row["kind"]
    if row["status"] == "running" or not row["result_ref"]:
        raise IntegrityError("Unknown completion, refusing duplicate dispatch: " + operation)
    if (not ref or kind not in ("model", "experiment") or not operation.startswith(kind + "/")
            or row["status"] not in ("success", "failed")
            or type(row["tokens"]) is not int or row["tokens"] < 0
            or not math.isfinite(row["seconds"]) or row["seconds"] < 0):
        raise IntegrityError("Invalid revision operation: " + operation)
    request, result = store.json(ref), store.json(row["result_ref"])
    if (not isinstance(request, dict) or not isinstance(result, dict)
            or digest(canonical(request)) != row["request_hash"]):
        raise IntegrityError("Recorded request or result changed: " + operation)
    if kind == "model":
        _check_model(request, row, result, config, legacy, high)
    else:
        _check_experiment(request, row, result, config)
    return request, result


def terminated_timeout(row, result, config):
    """A discarded direct Codex timeout. The operator must still confirm local termination."""
    return (row["kind"] == "model" and row["status"] == "failed"
            and row["key"].split("/")[-1] in ("0", "1", "2")
            and row["seconds"] >= config.get("model_seconds", math.inf)
            and result == dict(retry=False, usage=None, reason_sha256=digest(
                b"Codex invocation timed out. Response discarded.")))


def retry_allowed(store, row, result, config):
    if result["retry"]:
        return True
    if not terminated_timeout(row, result, config):
        return confirmed_limit(store, row, result) or confirmed_interruption(store, row, result)
    decision = store.cached("revision/confirmed-timeout/" + row["key"], row)
    if decision is None:
        return False
    if decision != {"local_termination_confirmed": True}:
        raise IntegrityError("Invalid timeout confirmation")
    return True


def confirm_timeout(store, operation):
    """While holding the campaign lock, bind an explicit confirmation to one failed call."""
    rows = verify_operations(store)
    config = store.json(store.get("revision/input"))["project"]["config"]
    if (not rows or rows[-1]["key"] != operation
            or not terminated_timeout(rows[-1], store.json(rows[-1]["result_ref"]), config)):
        raise IntegrityError("Expected the most recent terminated model timeout with attempts remaining")
    store.cache("revision/confirmed-timeout/" + operation, rows[-1], {"local_termination_confirmed": True})


def verify_operations(store, *, pending_replay=None):
    """Inspect completed reservations without creating a budget, deadline or operation."""
    try:
        present = store.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='live_operations'"
        ).fetchone()
        rows = [dict(row) for row in store.db.execute(
            "SELECT * FROM live_operations ORDER BY rowid"
        )] if present else []
        requests = {r["key"].removeprefix("request/") for r in store.db.execute(
            "SELECT key FROM metadata WHERE key GLOB 'request/*'")}
        if requests - {row["key"] for row in rows}:
            raise IntegrityError("Unknown completion for a request without a reservation")
        if pending_replay is not None:
            if (not rows or rows[-1] != pending_replay or pending_replay["kind"] != "experiment"
                    or pending_replay["status"] != "running" or pending_replay["result_ref"]
                    or not pending_replay["key"].startswith("experiment/coe/replay/")):
                raise IntegrityError("Unexpected pending replay")
            rows = rows[:-1]
        boundary = high_start(store, rows)
        open_budget.verify(store, rows)
        if not rows:
            return []
        deadline = store.get("live_deadline")
        if type(deadline) not in (float, int) or not math.isfinite(deadline) or deadline <= 0:
            raise IntegrityError("Missing or invalid revision deadline")
        frozen = store.get("revision/input")
        config = store.json(frozen)["project"]["config"] if frozen else {}
        versions = store.get("revision/versions", [])
        # An older revision can be inspected but cannot authorize a different live edit.
        first = store.json(versions[0]) if versions else {}
        legacy = "research/writer_models.py" in first and "research/writer_effort.py" not in first
        attempts = {}
        for index, row in enumerate(rows):
            high = boundary is not None and index >= boundary
            key = row["key"]
            request, result = _recorded(store, row, store.get("request/" + key), config, legacy=legacy, high=high)
            if row["kind"] == "model":
                prefix, _, attempt = key.rpartition("/")
                expected, prior = attempts.get(prefix, (0, None))
                # Effort is checked per operation above. All other fields must
                # match across retries, even when they straddle a policy change.
                signature = digest(canonical({k: v for k, v in request.items() if k != "reasoning_effort"}))
                if (attempt != str(expected) or expected >= 4 or prior not in (None, signature)):
                    raise IntegrityError("Inconsistent revision model attempts: " + key)
                retry = row["status"] != "failed" or retry_allowed(store, row, result, config)
                attempts[prefix] = (expected + 1 if retry else 4, signature)
        return rows
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError, sqlite3.Error) as exc:
        raise IntegrityError("Malformed revision operation ledger") from exc


class Ledger:
    def __init__(self, store, config, backend):
        rows = verify_operations(store)
        boundary = high_start(store, rows)
        self.high = boundary is not None
        self.prior = {row["key"] for row in rows[:boundary]} if self.high else set()
        self.store = store
        self.config = config
        self.backend = backend
        if type(backend) is CodexBackend and backend.executor is run_process and not backend.paper_harness:
            # Do not change other users of this backend, including relays or tool runs.
            self.backend = copy(backend)
            self.backend.executor = _local_execution
        if self.high and isinstance(backend, CodexBackend):
            self.backend = copy(self.backend)
            self.backend.effort_for_request = lambda role, inputs: "high"
        self.replay = False
        self.extension = None
        self.historical = None
        self.budget = open_budget.RevisionBudget(store, config)
        from .supervision import boundary, direct_prefix
        self.supervised = boundary(store, rows)
        before = direct_prefix(store, rows) or (self.supervised["operations"] if self.supervised else 0)
        self.before_supervision = {r["key"] for r in rows[:before]}
        self.source_inputs = getattr(backend, "revision_inputs", None)

    def _claim(self, operation, kind, request):
        """Reconcile both sides of a checkpoint before allowing any new reservation."""
        row = self.store.db.execute("SELECT * FROM live_operations WHERE key=?", (operation,)).fetchone()
        missing = object()
        ref = self.store.get("request/" + operation, missing)
        if row is not None:
            try:
                saved, result = _recorded(self.store, row, None if ref is missing else ref,
                                          vars(self.config), high=self.high and operation not in self.prior)
            except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
                raise IntegrityError("Malformed revision operation: " + operation) from exc
            if kind == "model" and request["reasoning_effort"] == "max" and "reasoning_effort" not in saved:
                # Historical nonwriting calls always used max.
                saved = dict(saved, reasoning_effort="max")
            if row["kind"] != kind or canonical(saved) != canonical(request):
                raise IntegrityError("Recorded request changed on resume: " + operation)
            if row["status"] == "failed" and kind == "model":
                if self.extension and operation == self.extension["operation"]:
                    raise ArchiveTransition(operation)
                action = discard_action(self.store, dict(row), saved, result, vars(self.config))
                if action:
                    raise DiscardedProgram(operation, action)
                if not retry_allowed(self.store, dict(row), result, vars(self.config)):
                    raise BackendError("Blocked Codex dispatch: " + operation)
            return row["status"], result
        if ref is not missing:
            raise IntegrityError("Unknown completion for a request without a reservation: " + operation)
        if self.replay:
            raise IntegrityError("No recorded invocation for offline replay: " + operation)
        # An interrupt can also be caught by a caller that keeps this Ledger alive.
        if self.store.db.execute(
            "SELECT 1 FROM live_operations WHERE status='running' OR result_ref IS NULL LIMIT 1"
        ).fetchone():
            raise IntegrityError("Unknown completion, refusing further dispatch")
        checkpoint = getattr(self.backend, "before_reserve", None)
        if checkpoint is not None:
            checkpoint(operation)
        if self.budget.reserve(operation, kind, request) is not None:
            raise IntegrityError("Concurrent revision reservation: " + operation)
        self.store.set("request/" + operation, self.store.put_json(request))
        return None

    def status(self, stage, **fields):
        ops = self.budget.summary()
        report = dict(stage=stage, time=time.time(), operations=len(ops),
                      observed_tokens=sum(o["tokens"] or 0 for o in ops),
                      unknown_usage=sum(o["status"] == "failed" and o["kind"] == "model" for o in ops),
                      **fields)
        open_budget.report(self.store, ops, report)
        write(Path(self.store.root) / "status.json", report)
        print(json.dumps(report), flush=True)

    def ask(self, key, role, inputs, schema, *, validator=None):
        if self.supervised:
            from .supervision import guide
            inputs = guide(self, key, role, inputs)
        if role in ("rebuttal_coder", "full_set_engineer"):
            inputs = open_budget.coding_inputs(self.store, key, inputs, open_budget.live(self.budget),
                                               getattr(self.config, "experiment_seconds", None))
        model = codex_model(self.config.model, role, inputs)
        default = codex_effort(self.config.model, role, inputs)
        original = dict(role=role, inputs=inputs, schema=schema.model_json_schema(),
                        model=model, reasoning_effort=default)
        if len(canonical(original)) > 1_500_000:
            raise ValueError("Reduce the submitted context")
        for attempt in range(4):
            operation = f"model/{key}/{attempt}"
            effort = "high" if self.high and operation not in self.prior else default
            previous = self._claim(operation, "model", dict(original, reasoning_effort=effort))
            if previous:
                status, payload = previous
                if status == "failed":
                    continue
                result = AgentResult.model_validate(payload)
            else:
                self.status("model", operation=operation, role=role, model=model, effort=effort)
                seconds = self.config.model_seconds
                if self.supervised and role in ("rebuttal_coder", "full_set_engineer"):
                    seconds = self.supervised["coding_seconds"] or seconds
                self.backend.timeout = (UNBOUNDED_OPERATION if open_budget.live(self.budget)
                                        else min(seconds, self.budget.remaining()))
                started = time.monotonic()
                try:
                    if (role == "rebuttal_coder" and inputs.get("workload_repair") is True
                            and type(self.backend) is CodexBackend and self.backend.executor is _local_execution):
                        from .workload_tools import invoke
                        result = invoke(self.backend, role, inputs, schema)
                    else:
                        with progress.watching(self.store.root, operation):
                            result = self.backend.invoke(role, inputs, schema)
                except BackendError as exc:
                    message = str(exc)
                    # Only explicit, terminated process failures. Never retry a lost claim.
                    retry = message.startswith(("Codex reported a failed turn", "Missing or invalid structured"))
                    retry = retry and not any(x in message for x in (
                        "rate_or_usage_limit", "model_unavailable", '"auth"', "tools_or_sandbox"))
                    network = None
                    if self.supervised and type(self.backend) is CodexBackend and self.backend.executor is _local_execution:
                        from .dispatch import network_diagnostic
                        network = network_diagnostic(message)
                        retry = retry or bool(network)
                    receipt = dict(retry=retry, usage=None, reason_sha256=digest(message.encode()))
                    if isinstance(exc, _CancelledTurn):
                        # Historical error hashes alone never establish successful cancellation.
                        retry = True
                        receipt.update(retry=True, cancelled_group=exc.pgid)
                    self.budget.finish(operation, "failed", receipt, time.monotonic() - started)
                    if network and attempt == 3:
                        from .dispatch import recover_network
                        action = recover_network(self.store, operation, network)
                        if action:
                            raise DiscardedProgram(operation, action) from exc
                    if not retry or attempt == 3:
                        raise
                    time.sleep(3 * (attempt + 1))
                    continue
                tokens = _model_tokens(result)
                self.budget.finish(operation, "success", result, time.monotonic() - started, tokens)
            if result.model != model or result.synthetic != self.backend.synthetic:
                raise IntegrityError("Response provenance mismatch")
            value = schema.model_validate(result.payload)
            if validator:
                try:
                    validator(value)
                except AgentOutputError:
                    if attempt == 3:
                        raise
                    continue
            return value
        raise BackendError("Dispatch attempts exhausted for " + key)

    def experiment(self, key, worker, code, task):
        request = dict(task=task, code=code, image=self.config.python_image)
        if self.extension and hasattr(getattr(worker, "inputs", None), "supplement"):
            request["materials"] = self.extension["materials"]
        operation = "experiment/" + key
        if operation.startswith("experiment/coe/replay/"):
            from .replay_recovery import next_attempt
            operation = next_attempt(self.store, operation, request)
        previous = self._claim(operation, "experiment", request)
        if previous:
            return previous[1]
        self.status("experiment", operation=operation, source=digest(code.encode()))
        started = time.monotonic()
        seconds = (UNBOUNDED_OPERATION if open_budget.live(self.budget)
                   else min(self.config.experiment_seconds, self.budget.remaining()))
        result = worker.experiment(code, seconds)
        status = "success" if result["ok"] else "failed"
        _check_experiment(request, dict(status=status, tokens=0), result, vars(self.config))
        self.budget.finish(operation, status, result, time.monotonic() - started)
        return result
