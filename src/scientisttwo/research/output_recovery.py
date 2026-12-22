"""Account for rejected, wire-valid local replies without caching them as answers."""

from pydantic import ValidationError

from ..backends import StructuredOutputCodec, jsonl_lines, strict_json_loads
from ..store import IntegrityError, canonical, digest
from ..studies import media_relay as relay
from . import codex_retry as retry, diagram, paper_tools


PREFIX = "validation-rejection/"
SUFFIX = "/output-correction/1"
_FAILURE = "Missing or invalid structured Codex output"
_METRIC_ERRORS = frozenset({
    "Metric diagnostics require an explicit metric",
    "Metric diagnostics cannot carry additional prose requirements",
    "Metric diagnostics cannot carry additional analysis parameters",
})
_METRIC_HINT = (
    'For kind=metric use one exact name from action_contract.metrics, detail=null, and empty '
    'parameters (encoded as the string "{}" when required by the wire schema). Put rationale '
    'in the plan purpose. Give each extra analysis a separate supported diagnostic. Explain '
    'unsupported requests in unaddressed_concerns without substituting a simpler measurement.'
)


def _feedback(error, schema):
    # Error messages, ctx, dynamic map keys and rejected values can all contain
    # untrusted data. Only emit schema-owned field names and known constants.
    names = set(schema.get("properties", {}))
    for definition in schema.get("$defs", {}).values():
        names.update(definition.get("properties", {}))
    details = []
    for item in error.errors(include_input=False, include_url=False):
        location = ".".join(part if part in names else "*"
                            for part in item["loc"][:8]) or "response"
        reason = {
            "missing": "required field missing", "too_short": "too few items",
            "too_long": "too many items", "string_too_short": "text too short",
            "string_too_long": "text too long", "string_pattern_mismatch": "wrong text format",
            "greater_than": "value too small", "greater_than_equal": "value too small",
            "less_than": "value too large", "less_than_equal": "value too large",
        }.get(item["type"], "violates a validation rule")
        cause = item.get("ctx", {}).get("error")
        if (type(cause) is ValueError and str(cause) in _METRIC_ERRORS
                and "SupplementaryDiagnostic" in schema.get("$defs", {})):
            reason = _METRIC_HINT
        detail = f"{location} {reason}"
        if detail not in details:
            details.append(detail)
        if len(details) >= 8:
            break
    return {
        "attempt": 1, "maximum_corrections": 1, "errors": details,
        "instruction": "The previous response failed validation and was discarded. Return a complete "
                       "new artifact satisfying the original schema, scope and evidence constraints.",
    }


def safe_metadata(raw):
    """Called before redaction. Never infer permission from arbitrary log text."""
    if retry._DENIED.search(retry._transport_stderr(raw.stderr)):
        return False
    for event in map(strict_json_loads, jsonl_lines(raw.stdout)):
        item = event.get("item", {})
        if not retry._unambiguous_metadata(event, item):
            return False
        if isinstance(item, dict) and item.get("phase") == "commentary":
            return False
    return True


def _eligible(request, dispatch, response):
    if (paper_tools.enabled(request["role"], request["inputs"])
            or diagram.enabled(request["role"], request["inputs"])
            or "output_correction" in request["inputs"] or "concurrent_figures" in dispatch):
        return False
    info, process, output = dispatch["cli_diagnostics"], response["process"], response["response"]
    raw = info["original_process"]
    diagnostic = strict_json_loads(process["stderr"])
    if (not output or raw["code"] != 0 or process["code"] != 0
            or any(raw[k] or process[k] for k in ("timed_out", "stdout_truncated", "stderr_truncated",
                                                  "limit_exceeded"))
            or dispatch["usage_status"] != "known" or dispatch["observed_tokens"] <= 0
            or diagnostic["diagnostic_categories"] != ["unknown"] or diagnostic["event_error_codes"]
            or {"paper_execution", "paper_harness", "paper_diagram", "experiment_wait_seconds",
                "validation_recovery_blocked", "paper_timeout", "paper_transient",
                "structured_response_overflow"}.intersection(info)):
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


def verified_wire_value(request, dispatch, response):
    if _eligible(request, dispatch, response):
        try:
            return StructuredOutputCodec(request["schema"]).decode_json(response["response"])
        except (ValueError, TypeError, KeyError):
            pass
    return None


def certify(store, policy, key, schema, *, claims=None):
    """Read-only verification. A CLI success is not a validated agent result."""
    rows = retry._attempt_rows(store, key)
    if (not rows or rows[-1]["status"] != "failed" or "/output-correction/" in key
            or rows[-1]["tokens"] is None or store.json(rows[-1]["result_ref"]).get("error") != _FAILURE):
        return None
    request = store.json(store.get("request/" + key))
    proof = retry._check_rows(store, request, rows)
    if (not proof["cli_success"] or proof["timeout"] or proof["retryable"]
            or store.get("events/" + proof["operation"])
            or store.cached("live-agent/" + key, request) is not None):
        return None
    folder = (claims or store.root / "model-ledger" / "claims") / proof["request_id"]
    if folder.is_symlink() or not folder.is_dir():
        raise IntegrityError("Missing failed response claim")
    claim = relay.read_json(folder / "claim.json", relay.REQUEST_LIMIT + 4096)
    dispatch = relay.read_json(folder / "dispatch.json", 16384)
    response = relay.read_json(folder / "response.json", relay.RESPONSE_LIMIT)
    if (request["schema"] != schema.model_json_schema()
            or proof != retry._proof(policy, proof["operation"], request, claim, dispatch, response)):
        raise IntegrityError("Changed failed response or domain schema")
    value = verified_wire_value(request, dispatch, response)
    if value is None:
        return None
    try:
        schema.model_validate(value)
    except ValidationError as error:
        return {
            "kind": "domain_validation", "status": "rejected", "invocation_key": key,
            "operation": proof["operation"], "failure_ref": rows[-1]["result_ref"],
            "request_ref": store.get("request/" + key), "proof_sha256": digest(canonical(proof)),
            "correction": _feedback(error, request["schema"]),
        }
    return None


def reject(controller, key, schema, *, predecessor=None):
    """Reuse the controller's sole correction slot, including across resume."""
    store, attempts = controller.store, controller.paper_attempts
    service = predecessor or attempts.service
    receipt = certify(store, service.policy, key, schema, claims=service.claims)
    if receipt is None:
        return None
    request = store.json(receipt["request_ref"])
    proof = store.cached("paper-dispatch/" + receipt["operation"], request)
    claim = relay.read_json(service.claims / proof["request_id"] / "claim.json", relay.REQUEST_LIMIT + 4096)
    if claim["local_executable_sha256"] != attempts.service.executable_sha256:
        raise IntegrityError("Local executable changed before correction")
    if store.cache(PREFIX + key, request, receipt) != receipt:
        raise IntegrityError("Changed domain rejection")
    store.event(PREFIX + key, store.get("live_state", {}).get("stage", "created"),
                "Rejected completed response after domain validation")
    return receipt["correction"]


def verify_chain(store, key, request, row, proof, *, completed):
    """Link the discarded, charged operation to its one independently validated successor."""
    receipt = store.cached(PREFIX + key, request)
    successor = key + SUFFIX
    accepted = store.get("accepted-agent-output/" + key)
    if (store.json(store.get("live_spec_ref"))["agent_output_retries"] != 1
            or not receipt or receipt["kind"] != "domain_validation" or receipt["status"] != "rejected"
            or receipt["invocation_key"] != key or receipt["operation"] != row["key"]
            or receipt["failure_ref"] != row["result_ref"] or row["status"] != "failed"
            or store.json(row["result_ref"]).get("error") != _FAILURE or not proof["cli_success"]
            or receipt["proof_sha256"] != digest(canonical(proof))
            or receipt["request_ref"] != store.get("request/" + key)
            or receipt["correction"]["attempt"] != 1 or receipt["correction"]["maximum_corrections"] != 1
            or "rejected_output" in receipt["correction"] or "/output-correction/" in key):
        raise IntegrityError("Invalid domain rejection receipt")
    ref = store.get("raw_request/" + successor)
    if ref:
        original = store.json(store.get("raw_request/" + key))
        corrected = store.json(ref)
        correction = corrected["inputs"].pop("output_correction", None)
        if canonical(original) != canonical(corrected) or correction != receipt["correction"]:
            raise IntegrityError("Changed correction request")
    wire = store.get("request/" + successor)
    if wire:
        new = store.json(wire)
        if (not ref or new["inputs"].get("output_correction") != receipt["correction"]
                or any(new[k] != request[k] for k in ("schema", "model", "role", "prompt_version"))):
            raise IntegrityError("Changed presented correction")
    if completed or accepted:
        if not wire or not accepted:
            raise IntegrityError("Missing accepted correction")
        result = store.json(accepted)
        call = store.db.execute("SELECT output_ref FROM calls WHERE key=?", ("live-agent/" + successor,)).fetchone()
        if (not call or result["status"] != "accepted" or result["response_ref"] != call[0]
                or result["invocation_key"] != key or result["response_key"] != successor
                or result["request_ref"] != store.get("request/" + successor)
                or result["correction"] != 1 or result["maximum_corrections"] != 1
                or accepted != store.get("agent-output/" + successor)):
            raise IntegrityError("Invalid accepted correction")
