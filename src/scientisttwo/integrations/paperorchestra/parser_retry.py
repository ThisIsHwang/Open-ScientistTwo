"""Regenerate a rejected revision JSON slot without changing its model request.

The paid model operation was successful. Keep its cache and event history and
bind a separate parser rejection to the next invocation of that same slot.
"""

from ...backends import StructuredOutputCodec, jsonl_lines, strict_json_loads
from ...live.output_contracts import AgentOutputError
from ...research import codex_retry as retry, diagram, paper_tools
from ...store import IntegrityError, canonical, digest
from ...studies import media_relay as relay
from .runtime import SOURCE_HASHES, _parse_json
from .upstream import PARSERS


PREFIX = "paperorchestra/parser-rejection/"
SUFFIX = "/writer-retry/"
_BINDINGS = ("paperorchestra-evidence-inventory/", "paperorchestra-writer-context/")


def _require(condition, message):
    if not condition:
        raise IntegrityError("PaperOrchestra revision JSON: " + message)


def step_key(base, number):
    return base if not number else f"{base}{SUFFIX}{number}"


def split_key(key):
    base, marker, number = key.partition(SUFFIX)
    if marker:
        _require(base and number in {"1", "2", "3"} and "/output-correction/" not in key,
                 "invalid regeneration key")
    return base, int(number) if marker else 0


def _structured(request):
    inputs = request["inputs"]
    return (request["role"] == "paperorchestra_model" and inputs.get("response_kind") == "json"
            and "response_size_policy" not in inputs and "output_correction" not in inputs
            and not paper_tools.enabled(request["role"], inputs)
            and not diagram.enabled(request["role"], inputs))


def _rejected(output):
    # Use the very same pinned parser, including its official recovery steps.
    # A source/provenance error is never an invitation to spend another call.
    try:
        _parse_json(output)
    except ValueError:
        return True
    return False


def dispatch_eligible(request, dispatch, response):
    """Allow a strictly completed response-only turn, including a figure image."""
    if not _structured(request):
        return False
    info, process, output = dispatch["cli_diagnostics"], response["process"], response["response"]
    raw = info["original_process"]
    diagnostic = strict_json_loads(process["stderr"])
    startup = any(diagnostic.get("stderr_sha256") == digest(text.encode())
                  and raw["stderr_bytes"] == len(text.encode()) for text in retry._STARTUP_WARNINGS)
    empty = diagnostic.get("stderr_sha256") == digest(b"") and raw["stderr_bytes"] == 0
    images = [(m["sha256"], m["mime_type"]) for m in request["inputs"].get("media", [])
              if m["mime_type"] != "application/pdf"]
    if (not output or raw["code"] != 0 or process["code"] != 0 or dispatch["synthetic"] is not False
            or any(raw[k] or process[k] for k in ("timed_out", "stdout_truncated", "stderr_truncated",
                                                   "limit_exceeded"))
            or dispatch["usage_status"] != "known" or dispatch["observed_tokens"] <= 0
            or diagnostic["diagnostic_categories"] != ["unknown"] or diagnostic["event_error_codes"]
            or not (empty or startup)
            or images != [(m["sha256"], m["mime_type"]) for m in dispatch.get("media", [])]
            or ("validation_recovery_blocked" in info and not (startup and images))
            or {"paper_execution", "paper_harness", "paper_diagram", "experiment_wait_seconds",
                "writer_parser_recovery_blocked", "paper_timeout", "paper_transient",
                "structured_response_overflow", "transient_blocked"}.intersection(info)):
        return False
    events = list(map(strict_json_loads, jsonl_lines(process["stdout"])))
    tokens, log = relay.usage_diagnostic(process["stdout"])
    return (tokens == dispatch["observed_tokens"] and log == info["jsonl"]
            and [e["type"] for e in events] ==
            ["thread.started", "turn.started", "item.completed", "turn.completed"]
            and events[2]["item"] == {"type": "agent_message"}
            and info["agent_messages"] == relay.structured_message_diagnostic(
                canonical({"type": "item.completed", "item": {
                    "type": "agent_message", "text": output.strip(),
                }}).decode()))


def _receipt(store, key, request):
    """Rederive each rejection from the immutable successful call, even on replay."""
    from .controller_writer import PaperOrchestraResponse

    base, number = split_key(key)
    rows = retry._attempt_rows(store, key)
    _require(rows and rows[-1]["status"] == "success", "missing paid response")
    row = rows[-1]
    proof = retry._check_rows(store, request, rows, output_ref=row["result_ref"])
    result = store.cached("live-agent/" + key, request)
    _require(result == store.json(row["result_ref"]) and request["schema"] == PaperOrchestraResponse.model_json_schema(),
             "changed response or schema")
    folder = store.root / "model-ledger" / "claims" / proof["request_id"]
    _require(folder.is_dir() and not folder.is_symlink(), "missing dispatch")
    records = {}
    for name, limit in (("claim", relay.REQUEST_LIMIT + 4096), ("dispatch", 16384), ("response", relay.RESPONSE_LIMIT)):
        records[name] = relay.read_json(folder / (name + ".json"), limit)
        _require(digest(canonical(records[name])) == proof[name + "_sha256"], "dispatch evidence changed")
    claim, dispatch, response = records["claim"], records["dispatch"], records["response"]
    relay.validate_response(response, claim["request"])
    _require(dispatch_eligible(request, dispatch, response), "unverified or ineligible completed turn")
    payload = StructuredOutputCodec(request["schema"]).decode_json(response["response"])
    _require(payload == result["payload"] and _rejected(PaperOrchestraResponse.model_validate(payload).output),
             "cannot reject a valid response")
    bindings = {kind: store.get(kind + key) for kind in _BINDINGS}
    _require(all(bindings.values()) and all(ref == store.get(kind + base) for kind, ref in bindings.items()),
             "lost evidence or writer context")
    return {"kind": "revision_json_rejected", "invocation_key": key, "successor": step_key(base, number + 1),
            "request_ref": store.get("request/" + key), "raw_request_ref": store.get("raw_request/" + key),
            "response_ref": row["result_ref"], "operation": row["key"], "wire": proof["wire"],
            "proof_sha256": digest(canonical(proof)), "parser_sha256": SOURCE_HASHES[PARSERS],
            "bindings": bindings, "reasoning_effort": dispatch["reasoning_effort"]}


def _prior(store, key, request):
    base, number = split_key(key)
    _require(number, "missing regeneration index")
    previous = step_key(base, number - 1)
    receipt = store.cached(PREFIX + previous, request)
    _require(receipt and receipt["successor"] == key
             and all(store.get(kind + key) == store.get(kind + base) == store.get(kind + previous)
                     for kind in ("request/", "raw_request/", *_BINDINGS)), "regeneration request changed")
    return receipt


def require_wire(store, key, request, wire, effort):
    """Run before the relay can claim the first dispatch of an alias."""
    receipt = _prior(store, key, request)
    _require(receipt == _receipt(store, receipt["invocation_key"], request)
             and wire == receipt["wire"] and effort == receipt["reasoning_effort"],
             "changed wire, executable, effort or attachments")


def physical_attempts(store, key):
    """One cap covers the original slot, its regenerations and all transport retries."""
    base, number = split_key(key)
    count = 0
    request = store.json(store.get("request/" + base))
    for i in range(retry.MAX_RETRIES + 1):
        name = step_key(base, i)
        rows = retry._attempt_rows(store, name)
        _require(i >= number or rows, "missing earlier invocation")
        count += len(rows)
        if i and (rows or i == number):
            receipt = _prior(store, name, request)
            for row in rows:
                proof = store.cached("paper-dispatch/" + row["key"], request)
                _require(proof and proof["wire"] == receipt["wire"], "changed regeneration wire")
                folder = store.root / "model-ledger" / "claims" / proof["request_id"]
                _require(not folder.is_symlink(), "invalid regeneration claim")
                dispatch = relay.read_json(folder / "dispatch.json", 16384)
                _require(digest(canonical(dispatch)) == proof["dispatch_sha256"]
                         and dispatch["reasoning_effort"] == receipt["reasoning_effort"],
                         "changed regeneration dispatch or effort")
    _require(count <= retry.MAX_RETRIES + 1, "shared retry limit exceeded")
    return count


def accepted(store, key, request, *, revision):
    """Resolve one logical runtime log to its paid calls without replacing any."""
    keys = []
    for number in range(retry.MAX_RETRIES + 1):
        name = step_key(key, number)
        keys.append(name)
        result = store.cached("live-agent/" + name, request)
        receipt = store.cached(PREFIX + name, request)
        if number:
            _prior(store, name, request)
        if not receipt:
            if number:
                rows = retry._attempt_rows(store, name)
                _require(rows and result == store.json(rows[-1]["result_ref"])
                         and not _rejected(result["payload"]["output"]), "missing accepted regeneration")
                retry._check_rows(store, request, rows, output_ref=rows[-1]["result_ref"])
                physical_attempts(store, name)
            return result, tuple(keys)
        _require(revision and receipt == _receipt(store, name, request), "unconfirmed parser rejection")
    raise IntegrityError("Unresolved PaperOrchestra regeneration")


def ask(transport, request, key, inputs):
    """Keep the runtime slot, prompt, schema and real image attachments fixed."""
    controller = transport.controller
    store = controller.store
    regenerate = (transport.response_policy is None and not getattr(controller, "mixed_writer", None)
                  and transport.previous_latex is not None and request.response_kind == "json"
                  and not transport.synthetic and getattr(controller, "paper_attempts", None) is not None
                  and _structured({"role": "paperorchestra_model", "inputs": inputs}))
    for number in range(retry.MAX_RETRIES + 1):
        name = step_key(key, number)
        if number:
            for kind in _BINDINGS:
                value = store.get(kind + key)
                _require(value and store.get(kind + name) in (None, value), "changed alias binding")
                store.set(kind + name, value)
        result = controller.ask(name, "paperorchestra_model", inputs, transport.output_schema)
        row = store.db.execute("SELECT output_ref FROM calls WHERE key=?", ("live-agent/" + name,)).fetchone()
        _require(row is not None, "missing committed writer call")
        response = store.json(row[0])
        if not regenerate:
            return result, response
        _require(response.get("payload") == {"output": result.output}, "typed response differs from paid result")
        original = store.json(store.get("request/" + key))
        if not _rejected(result.output):
            selected, _ = accepted(store, key, original, revision=True)
            _require(selected == response, "selected response differs from the accepted call")
            return result, response
        next_name = step_key(key, number + 1)
        if number == retry.MAX_RETRIES or (not retry._attempt_rows(store, next_name)
                                         and physical_attempts(store, name) > retry.MAX_RETRIES):
            break
        receipt = _receipt(store, name, original)
        prior = store.cached(PREFIX + name, original)
        _require(not store.get("request/" + next_name) or prior, "orphan regeneration request")
        _require(store.cache(PREFIX + name, original, receipt) == receipt, "changed parser rejection")
        store.event(PREFIX + name, store.get("live_state", {}).get("stage", "draft"),
                    "Official PaperOrchestra JSON parser rejected a completed revision response")
    raise AgentOutputError("PaperOrchestra revision JSON retry limit exhausted")


def verify_rejections(store, logical, *, completed):
    """A stop can follow a rejection before its successor is even reserved."""
    rejected = {row[0].removeprefix(PREFIX) for row in store.db.execute(
        "SELECT key FROM calls WHERE key GLOB ?", (PREFIX + "*",))}
    aliases = {key for key in logical if SUFFIX in key}
    _require(rejected <= logical, "orphan parser rejection")
    for key in aliases:
        base, number = split_key(key)
        _require(step_key(base, number - 1) in rejected, "unbound regeneration")
        physical_attempts(store, key)
    for key in rejected:
        base, number = split_key(key)
        request = store.json(store.get("request/" + base))
        _require(number < retry.MAX_RETRIES and store.cached(PREFIX + key, request) == _receipt(store, key, request),
                 "parser rejection changed")
        if completed:
            _require(step_key(base, number + 1) in logical, "unresolved parser rejection")
            if not number:
                accepted(store, base, request, revision=True)
