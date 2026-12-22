"""Account for rejected, wire-valid local replies without caching them as answers."""

from pydantic import ValidationError

from ..backends import StructuredOutputCodec, jsonl_lines, strict_json_loads
from ..store import IntegrityError, canonical, digest
from ..studies import media_relay as relay
from . import codex_retry as retry, diagram, paper_tools


PREFIX = "validation-rejection/"
SUFFIX = "/output-correction/1"
MAX_CORRECTIONS = 3
_SEPARATOR = "/output-correction/"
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
_COVERAGE_HINT = (
    " Cover every ID in reference_contract.concern_ids. The union of plan concern_ids and "
    "the union of unaddressed_concerns concern_ids must be disjoint and together equal the "
    "supplied set. Check both sets before returning. Do not invent IDs."
)


def step_key(base, number):
    return f"{base}{_SEPARATOR}{number}" if number else base


def split_key(key):
    base, marker, number = key.partition(_SEPARATOR)
    if marker and (not base or number not in {"1", "2", "3"}):
        raise IntegrityError("Invalid output correction key")
    return base, int(number) if marker else 0


def can_advance(store, base, number):
    # Older successful chains remain replayable. Only a new physical dispatch
    # consumes allowance; _invoke rechecks it before every reservation.
    return (bool(retry._attempt_rows(store, step_key(base, number + 1)))
            or retry.physical_attempts(store, base) < retry.MAX_RETRIES + 1)


def verify_limit(store, maximum, configured, *, config=None):
    """Only a sealed successor specification may extend a prior correction cap."""
    if not (type(maximum) is int and type(configured) is int
            and 0 <= maximum <= configured <= MAX_CORRECTIONS):
        raise IntegrityError("Invalid correction allowance")
    if maximum == configured:
        return
    current = store.get("live_spec_ref")
    ref = store.get("operator_parent_ref")
    if not current or not ref:
        raise IntegrityError("Missing sealed correction allowance transition")
    spec = store.json(current)
    if (spec.get("agent_output_retries") != configured
            or config is not None and canonical(config) != canonical(spec)):
        raise IntegrityError("Unverified correction allowance transition")
    seen = set()
    while ref and ref not in seen:
        seen.add(ref)
        manifest = store.json(ref)
        parent = manifest.get("parent_refs", {})
        previous = parent.get("live_spec_ref")
        if (not previous or previous == current
                or current != "artifacts/" + manifest.get("new_spec_sha256", "") + ".json"
                or digest(canonical(spec)) != manifest["new_spec_sha256"]):
            break
        spec = store.json(previous)
        limit = spec.get("agent_output_retries")
        if (previous != "artifacts/" + digest(canonical(spec)) + ".json"
                or type(limit) is not int or not maximum <= limit <= configured):
            break
        if limit == maximum:
            return
        current, ref, configured = previous, parent.get("operator_parent_ref"), limit
    raise IntegrityError("Unverified correction allowance transition")


def commit_proof(store, key, proof, prior):
    """Replaying a stored validation decision must reproduce the exact proof."""
    accepted_key = "accepted-agent-output/" + proof["invocation_key"]
    accepted = store.get(accepted_key)
    if prior and canonical(store.json(prior)) != canonical(proof):
        raise IntegrityError("Agent validation proof changed on resume")
    if accepted and ((proof["status"] == "accepted" and accepted != prior)
                     or (proof["status"] == "rejected" and accepted == prior)):
        raise IntegrityError("Agent acceptance changed on resume")
    ref = prior or store.put_json(proof, "agent-output-validation")
    if not prior:
        store.set("agent-output/" + key, ref)
    if proof["status"] == "accepted" and not accepted:
        store.set(accepted_key, ref)


def _guidance(role, schema, attempt, maximum):
    # Preserve historical one-correction instructions byte for byte. Fresh
    # feedback retains earlier constraints even when the type of error changes.
    if role != "rebuttal_planner" or maximum == 1:
        return ""
    hint = _COVERAGE_HINT
    if attempt > 1 and "SupplementaryDiagnostic" in schema.get("$defs", {}):
        hint += " " + _METRIC_HINT
    return hint


def semantic_feedback(store, base, proof, payload, configured):
    attempt = proof["correction"] + 1
    raw = store.get("raw_request/" + step_key(base, attempt))
    maximum = (store.json(raw)["inputs"]["output_correction"]["maximum_corrections"]
               if raw else configured)
    verify_limit(store, maximum, configured)
    if maximum < max(attempt, proof["maximum_corrections"]):
        raise IntegrityError("Correction allowance decreased or exhausted")
    previous = store.json(proof["request_ref"])
    return {
        "attempt": attempt, "maximum_corrections": maximum,
        "rejected_output": payload, "errors": [proof["error"]],
        "instruction": "Return a complete corrected artifact following the supplied contracts and validation feedback. Preserve the scientific intent; do not invent observations, widen edit scope or claim an unexecuted experiment."
                       + _guidance(previous["role"], previous["schema"], attempt, maximum),
    }


def _feedback(error, schema, *, role, attempt, maximum):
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
        "attempt": attempt, "maximum_corrections": maximum, "errors": details,
        "instruction": "The previous response failed validation and was discarded. Return a complete "
                       "new artifact satisfying the original schema, scope and evidence constraints."
                       + _guidance(role, schema, attempt, maximum),
    }


def safe_metadata(raw, *, pure_text=True):
    """Called before redaction. Never infer permission from arbitrary log text."""
    startup = retry.known_startup_warning(raw.stderr)
    if startup:
        if (not pure_text or raw.code or raw.timed_out or raw.limit_exceeded
                or raw.stdout_truncated or raw.stderr_truncated or raw.stderr_bytes != len(raw.stderr.encode())):
            return False
    elif retry._DENIED.search(retry._transport_stderr(raw.stderr)):
        return False
    expected = iter(("thread.started", "turn.started", "item.completed", "turn.completed"))
    for event in map(strict_json_loads, jsonl_lines(raw.stdout)):
        item = event.get("item", {})
        if not isinstance(item, dict) or not retry._unambiguous_metadata(event, item):
            return False
        if item.get("phase") == "commentary":
            return False
        if startup:
            if event["type"] != next(expected, None):
                return False
            if event["type"] == "item.completed" and (item.get("type") != "agent_message"
                    or not isinstance(item.get("text"), str) or not item["text"].strip()):
                return False
            if event["type"] == "turn.completed":
                usage = event["usage"]
                if not {"input_tokens", "output_tokens"} <= usage.keys() or retry._tokens(usage) <= 0:
                    return False
    return not startup or next(expected, None) is None


def _eligible(request, dispatch, response):
    if (paper_tools.enabled(request["role"], request["inputs"])
            or diagram.enabled(request["role"], request["inputs"])
            or "concurrent_figures" in dispatch):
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
    base, number = split_key(key)
    if (not rows or rows[-1]["status"] != "failed" or number >= MAX_CORRECTIONS
            or rows[-1]["tokens"] is None or store.json(rows[-1]["result_ref"]).get("error") != _FAILURE):
        return None
    request = store.json(store.get("request/" + key))
    configured = store.json(store.get("live_spec_ref"))["agent_output_retries"]
    prior = store.cached(PREFIX + key, request)
    maximum = prior["correction"]["maximum_corrections"] if prior else configured
    verify_limit(store, maximum, configured)
    if number >= maximum or (not prior and not can_advance(store, base, number)):
        return None
    if number:
        previous = request["inputs"].get("output_correction", {})
        if previous.get("attempt") != number or previous.get("maximum_corrections", 0) > maximum:
            raise IntegrityError("Invalid prior correction")
    elif "output_correction" in request["inputs"]:
        return None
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
            "correction": _feedback(error, request["schema"], role=request["role"],
                                    attempt=number + 1, maximum=maximum),
        }
    return None


def reject(controller, key, schema, *, predecessor=None):
    """Bind one charged domain failure to its next flat correction key."""
    store, attempts = controller.store, controller.paper_attempts
    service = predecessor or attempts.service
    receipt = certify(store, service.policy, key, schema, claims=service.claims)
    if receipt is None:
        return None
    verify_limit(store, receipt["correction"]["maximum_corrections"],
                 controller.config.agent_output_retries, config=controller.config)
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


def _domain_feedback(store, key, number, request, row, proof, configured):
    receipt = store.cached(PREFIX + key, request)
    if (not receipt or receipt["kind"] != "domain_validation" or receipt["status"] != "rejected"
            or receipt["invocation_key"] != key or receipt["operation"] != row["key"]
            or receipt["failure_ref"] != row["result_ref"] or row["status"] != "failed"
            or store.json(row["result_ref"]).get("error") != _FAILURE or not proof["cli_success"]
            or receipt["proof_sha256"] != digest(canonical(proof))
            or receipt["request_ref"] != store.get("request/" + key)
            or receipt["correction"]["attempt"] != number + 1
            or "rejected_output" in receipt["correction"]):
        raise IntegrityError("Invalid domain rejection receipt")
    feedback = receipt["correction"]
    verify_limit(store, feedback["maximum_corrections"], configured)
    if (feedback["maximum_corrections"] < number + 1
            or store.get("agent-output/" + key) or store.cached("live-agent/" + key, request)):
        raise IntegrityError("Invalid domain correction boundary")
    return feedback


def verify_chain(store, key, request, row, proof, *, completed):
    """Verify the whole mixed domain/semantic chain against its raw and presented requests."""
    base, failed_step = split_key(key)
    configured = store.json(store.get("live_spec_ref"))["agent_output_retries"]
    _domain_feedback(store, key, failed_step, request, row, proof, configured)
    accepted = store.get("accepted-agent-output/" + base)
    original = store.json(store.get("raw_request/" + base))
    if "output_correction" in original["inputs"]:
        raise IntegrityError("Nested original correction")
    expected = None
    for index in range(configured + 1):
        name = step_key(base, index)
        raw = store.get("raw_request/" + name)
        wire = store.get("request/" + name)
        rows = retry._attempt_rows(store, name)
        if raw:
            inputs = dict(original["inputs"])
            if expected:
                inputs["output_correction"] = expected
            if canonical(store.json(raw)) != canonical({**original, "inputs": inputs}):
                raise IntegrityError("Changed correction request")
        if wire:
            current = store.json(wire)
            if (not raw or current["inputs"].get("output_correction") != expected
                    or any(current[k] != original[k] for k in ("schema", "model", "role", "prompt_version"))):
                raise IntegrityError("Changed presented correction")
        if not rows:
            if wire and not raw or index <= failed_step:
                raise IntegrityError("Missing prior correction")
            break
        if not wire:
            raise IntegrityError("Missing presented correction")
        link = retry._check_rows(store, current, rows)
        if rows[-1]["status"] == "failed":
            if not store.cached(PREFIX + name, current):
                if index < failed_step or retry._attempt_rows(store, step_key(base, index + 1)):
                    raise IntegrityError("Missing predecessor rejection")
                break
            expected = _domain_feedback(store, name, index, current, rows[-1], link, configured)
            continue
        decision = store.get("agent-output/" + name)
        if not decision:
            if index < failed_step or retry._attempt_rows(store, step_key(base, index + 1)):
                raise IntegrityError("Missing semantic rejection")
            break
        record = store.json(decision)
        verify_limit(store, record["maximum_corrections"], configured)
        call = store.cached("live-agent/" + name, current)
        if (not call or record["response_ref"] != rows[-1]["result_ref"]
                or canonical(call) != canonical(store.json(record["response_ref"]))
                or record["invocation_key"] != base or record["response_key"] != name
                or record["request_ref"] != wire or record["correction"] != index
                or (index and record["maximum_corrections"] != expected["maximum_corrections"])
                or record["reference_contract"] != original["inputs"]["reference_contract"]):
            raise IntegrityError("Invalid semantic correction proof")
        if record["status"] == "accepted":
            if (index <= failed_step or (completed or accepted) and decision != accepted
                    or any(retry._attempt_rows(store, step_key(base, i))
                           for i in range(index + 1, MAX_CORRECTIONS + 1))):
                raise IntegrityError("Invalid accepted correction")
            return
        if record["status"] != "rejected" or not record.get("error"):
            raise IntegrityError("Invalid semantic rejection")
        if index == configured:
            break
        expected = semantic_feedback(store, base, record, call["payload"], configured)
    if completed or accepted:
        raise IntegrityError("Missing accepted correction")
