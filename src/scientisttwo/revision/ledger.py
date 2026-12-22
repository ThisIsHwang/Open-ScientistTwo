"""Durable, role-bound dispatch with a common campaign budget."""
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from ..backends import BackendError
from ..live.output_contracts import AgentOutputError
from ..live.runtime import Budget
from ..models import AgentResult
from ..research.literature import public_transport
from ..research.writer_models import codex_effort, codex_model
from ..store import IntegrityError, canonical, digest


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


def guarded_transport(url, **kwargs):
    if url.startswith("https://api.openalex.org/"):
        check_allowance()
    return public_transport(url, **kwargs)


class Ledger:
    def __init__(self, store, config, backend):
        self.store = store
        self.config = config
        self.backend = backend
        self.replay = False
        self.budget = Budget(store, config)

    def status(self, stage, **fields):
        ops = self.budget.summary()
        report = dict(stage=stage, time=time.time(), operations=len(ops),
                      observed_tokens=sum(o["tokens"] or 0 for o in ops),
                      unknown_usage=sum(o["status"] == "failed" and o["kind"] == "model" for o in ops),
                      **fields)
        write(Path(self.store.root) / "status.json", report)
        print(json.dumps(report), flush=True)

    def ask(self, key, role, inputs, schema, *, validator=None):
        model = codex_model(self.config.model, role, inputs)
        effort = codex_effort(self.config.model, role, inputs)
        original = dict(role=role, inputs=inputs, schema=schema.model_json_schema(),
                        model=model, reasoning_effort=effort)
        if len(canonical(original)) > 1_500_000:
            raise ValueError("Reduce the submitted context")
        for attempt in range(4):
            operation = f"model/{key}/{attempt}"
            ref = self.store.get("request/" + operation)
            if self.replay and not ref:
                raise IntegrityError("No recorded invocation for offline replay")
            request = original
            if ref:
                saved = self.store.json(ref)
                # Historical nonwriting calls always used max. Reuse their exact
                # request hash without accepting an old manuscript edit as high.
                if effort == "max" and "reasoning_effort" not in saved:
                    request = {k: v for k, v in original.items() if k != "reasoning_effort"}
                if canonical(saved) != canonical(request):
                    raise IntegrityError("Recorded model request changed on resume")
            previous = self.budget.reserve(operation, "model", request)
            if previous:
                if not previous["result_ref"]:
                    raise IntegrityError("Unknown completion, refusing duplicate dispatch: " + operation)
                if previous["status"] == "failed":
                    failure = self.store.json(previous["result_ref"])
                    if failure["retry"]:
                        continue
                    raise BackendError("Blocked Codex dispatch: " + operation)
                result = AgentResult.model_validate(self.store.json(previous["result_ref"]))
            else:
                if self.replay:
                    raise IntegrityError("Missing operation during offline replay")
                self.store.set("request/" + operation, self.store.put_json(original))
                self.status("model", operation=operation, role=role, model=model, effort=effort)
                self.backend.timeout = min(self.config.model_seconds, self.budget.remaining())
                started = time.monotonic()
                try:
                    result = self.backend.invoke(role, inputs, schema)
                except BackendError as exc:
                    message = str(exc)
                    # Only explicit, terminated process failures. Never retry a lost claim.
                    retry = message.startswith(("Codex reported a failed turn", "Missing or invalid structured"))
                    retry = retry and not any(x in message for x in (
                        "rate_or_usage_limit", "model_unavailable", '"auth"', "tools_or_sandbox"))
                    self.budget.finish(operation, "failed", dict(retry=retry, usage=None,
                                       reason_sha256=digest(message.encode())), time.monotonic() - started)
                    if not retry or attempt == 3:
                        raise
                    time.sleep(3 * (attempt + 1))
                    continue
                tokens = sum(result.usage.get(k, 0) for k in ("input_tokens", "output_tokens"))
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
        operation = "experiment/" + key
        previous = self.budget.reserve(operation, "experiment", request)
        if previous:
            if not previous["result_ref"]:
                raise IntegrityError("Experiment completion unknown")
            return self.store.json(previous["result_ref"])
        self.store.set("request/" + operation, self.store.put_json(request))
        self.status("experiment", operation=operation, source=digest(code.encode()))
        started = time.monotonic()
        result = worker.experiment(code, min(self.config.experiment_seconds, self.budget.remaining()))
        self.budget.finish(operation, "success" if result["ok"] else "failed",
                           result, time.monotonic() - started)
        return result
