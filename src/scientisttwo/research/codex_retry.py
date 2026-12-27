"""Bounded, accounted transport recovery for direct local ScientistTwo runs."""

import re
import signal
import time

from ..backends import (
    BackendError, STRUCTURED_CODEC_VERSION, STRUCTURED_WIRE_CONTRACT_KEY, StructuredOutputCodec,
    jsonl_lines, strict_json_loads,
)
from ..live.runtime import AmbiguousCall
from ..models import AgentResult
from ..store import IntegrityError, canonical, digest, file_digest
from ..studies import media_relay as relay
from .policy import PAPER_PROFILE


MAX_RETRIES = 3
# The ordinary classifier intentionally emits only broad categories. Explicit
# refusals must win even when a network error appears in the same event stream.
_DENIED = re.compile(
    r"(?P<access>authenticat|authori[sz]ation|unauthori[sz]ed|forbidden|permission|access.(?:denied|rejected)|"
    r"sign.in|log.in|\b(?:login|signin)\b|api.key)"
    r"|(?P<usage>quota|usage.limit|rate.limit|billing|credits?|capacity.limit|limit.reached)"
    r"|(?P<policy>policy|safety|refus|content.filter|moderat|guardrail|disallowed|not.allowed|denied|rejected|\bblocked\b)"
    r"|(?P<validation>validat|invalid|schema)"
    r"|(?P<configuration>sandbox|tool.denied|configuration|unsupported)"
    r"|(?P<context>context.(length|window)|token.limit)"
    r"|(?P<certificate>certificate)"
    r"|(?P<status>\b(?:400|401|402|403|413|422|429)\b)",
    re.I,
)


def enabled(store, config):
    """The source fingerprint freezes this policy. Never upgrade prior epochs."""
    return (
        config.workflow.profile == PAPER_PROFILE
        and "research/codex_retry.py" in config.implementation
        and config.workflow.version == 2 and config.provider.kind == "codex"
        and config.mode == "research" and config.engine_version == "research-v2"
        and config.development.adapter != "bundled-pilot"
        and not any(store.get(name) for name in (
            "inherited_model_accounting_ref", "contract_repair_manifest_ref",
            "live_pilot_options_ref", "seed_prefix_ref", "study_plan_ref", "suite_owner",
            "study_compute_budget", "native_binding_recovery_manifest_ref",
        ))
    )


def _transport_stderr(stderr):
    """Ignore log metadata, never a bare status, HTTP code or denial message."""
    text = "\n".join(_LOG_PREFIX.sub("", line) for line in stderr.splitlines())
    text = re.sub(r"\blogging\b(?![ _-]+in\b)", "", text, flags=re.I)
    text = re.sub(r"\b(?:retry in |elapsed[=: ]+|took )[0-9]+ *(?:ms|milliseconds?)\b", "", text, flags=re.I)
    return re.sub(r"\b(?:response|output)-schema\.json\b", "", text, flags=re.I)


# Codex exec 0.177.4 emits this static startup advisory even on successful
# image requests. Match the entire stream, never a substring or a byte count.
_APPROVAL_ADVISORY = (
    'WARNING: This thread is configured to ask a human for approval. `codex exec` runs non-interactively and immediately rejects approval requests it receives.\n'
    '- To review requests yourself, run this turn from the TUI.\n'
    '- To change the thread\'s saved reviewer, pass `--config \'approvals_reviewer="auto_review"\'` to `codex exec resume`.\n'
    '- To disable approval prompts for this and future turns, pass `--config \'approval_policy="never"\'` to `codex exec resume`.\n'
)
_STARTUP_WARNINGS = (_APPROVAL_ADVISORY, "Reading prompt from stdin...\n" + _APPROVAL_ADVISORY)


def known_startup_warning(stderr):
    return stderr in _STARTUP_WARNINGS


def stderr_filter_matches(stderr):
    """Fixed rule names only. These are diagnostic matches, not denial proofs."""
    if known_startup_warning(stderr):
        return ["approval_policy_advisory"]
    labels = {match.lastgroup for match in _DENIED.finditer(_transport_stderr(stderr))}
    return sorted(labels) or ["logger_metadata"]


def transport_notice_counts(stdout):
    """Separate strict transport notices from broad reconnect hints on a blocked turn."""
    counts = {"recognized": 0, "unrecognized": 0, "unexpected_metadata": 0}
    for line in jsonl_lines(stdout):
        try:
            event = strict_json_loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(event, dict) or event.get("type") != "error":
            continue
        message = event.get("message")
        if (set(event) - {"type", "message", "item"} or event.get("item") is not None
                or not isinstance(message, str) or not message.strip()):
            counts["unexpected_metadata"] += 1
        else:
            counts["recognized" if _notice(message) else "unrecognized"] += 1
    return counts


def _unambiguous_metadata(event, item):
    """Check control fields before redaction. The model's own text is never an error signal."""
    kind = event["type"]
    if kind == "thread.started":
        return not (event.keys() - {"type", "thread_id"}) and (
            "thread_id" not in event or isinstance(event["thread_id"], str)
            and re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", event["thread_id"], re.I))
    if kind == "turn.started":
        return event.keys() == {"type"}
    if kind == "turn.completed":
        usage = event.get("usage")
        return (event.keys() == {"type", "usage"} and isinstance(usage, dict)
                and all(name.endswith("_tokens") and type(n) is int and n >= 0 for name, n in usage.items()))
    if kind == "item.completed" and isinstance(item, dict) and item.get("type") == "agent_message":
        return (event.keys() == {"type", "item"} and not (item.keys() - {"type", "id", "text", "phase", "status"})
                and item.get("phase") in (None, "final_answer", "commentary")
                and item.get("status", "completed") == "completed"
                and ("id" not in item or isinstance(item["id"], str) and re.fullmatch(r"[A-Za-z0-9_-]+", item["id"])))
    return True  # Other item types must still pass the harness and receipt checks.


def transient_event(raw, diagnostic, *, tools, output, directory, schema, execution=False,
                    delivered=None, response_only=False):
    """Classify before redaction. Return a marker or a fixed, non-sensitive stop reason."""
    diagnostic = strict_json_loads(diagnostic)
    categories = diagnostic["diagnostic_categories"]
    if not set(categories) <= {"network", "unknown"}:
        return None, "classified_failure"
    clean = []
    simple = response_only and not tools and not execution and not diagnostic["event_error_codes"]
    notices, null_item, incidental = True, False, False
    errors, agent, ended = 0, None, False
    errors_inside_turn = True
    for line in jsonl_lines(raw.stdout):
        event = strict_json_loads(line)
        kind, item = event["type"], event.get("item", {})
        if ended or not _unambiguous_metadata(event, item):
            return None, "unsafe_event_stream"
        ended = kind == "turn.completed"
        if kind == "error":
            if "message" in event and not isinstance(event["message"], str):
                return None, "unsafe_event_stream"
            errors_inside_turn &= len(clean) == 2
            errors += 1
            if "item" in event:
                if item is not None:
                    return None, "unexpected_error_item"
                null_item = True
            message = event.get("message")
            if (set(event) - {"type", "message", "item"} or not isinstance(message, str)
                    or not message.strip()):
                simple = False
            if _DENIED.search(str(event)):
                if not simple or _DENIED.search(_transport_stderr(message)):
                    return None, "error_event_denial"
                incidental = True
            if not simple or not _NOTICE.fullmatch(message):
                notices = False
            continue
        if isinstance(item, dict):
            if item.get("type") == "error" and _DENIED.search(str(event)):
                return None, "error_event_denial"
            if item.get("type") == "agent_message" and kind == "item.completed":
                agent = item
        clean.append(line)
    if not errors:
        return None, "no_recoverable_event"
    # A billed response-only turn can carry one unclassified CLI error even
    # though the model finished. This is evidence for a *new* attempt only.
    unknown_response = categories == ["unknown"] and agent is not None
    single = simple and errors == 1 and unknown_response
    stderr_match = _DENIED.search(raw.stderr)
    narrow = bool(stderr_match or null_item or incidental or unknown_response)
    startup = known_startup_warning(raw.stderr)
    if startup:
        # Ignore this one known startup advisory only on a billed, response-only
        # notice turn. A missing file, unrecognized error or extra stderr stops it.
        if not (simple and notices and unknown_response and output
                and agent.get("phase") in (None, "final_answer") and raw.code == 0
                and not (raw.timed_out or raw.limit_exceeded or raw.stdout_truncated or raw.stderr_truncated)
                and raw.stderr_bytes == len(raw.stderr.encode())
                and diagnostic.get("stderr_sha256") == digest(raw.stderr.encode())):
            return None, "stderr_denial"
    elif stderr_match and (not response_only or _DENIED.search(_transport_stderr(raw.stderr))):
        return None, "stderr_denial"
    if narrow and not (notices or single):
        if unknown_response:
            return None, "unverified_response_turn"
        if null_item:
            return None, "unexpected_error_item"
        return None, "error_event_denial" if incidental else "stderr_denial"
    safe, problem = relay.safe_events("\n".join(clean), paper_tools_enabled=tools, execution=execution)
    if problem or relay.usage_tokens(safe) is None:
        return None, "unsafe_event_stream"
    if narrow:
        events = [strict_json_loads(line) for line in jsonl_lines(safe)]
        if (not errors_inside_turn or [item["type"] for item in events] !=
                ["thread.started", "turn.started", "item.completed", "turn.completed"]
                or events[2]["item"]["type"] != "agent_message"):
            return None, "unverified_response_turn"
        # The file is optional after an error. If present it must independently
        # corroborate the only agent message. Neither is returned or persisted.
        text = agent.get("text")
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > relay.OUTPUT_LIMIT:
            return None, "unverified_response_turn"
        if output is None:
            if not single:
                return None, "unverified_response_turn"
            notices = False  # Missing files require the single-error evidence on replay.
        elif output.strip() != text:
            return None, "unverified_response_turn"
        output = text
    if output and output.strip():
        if tools:
            from .paper_tools import resolve
            try:
                output, _ = resolve(directory, output, safe, execution=execution, delivered=delivered)
            except (OSError, ValueError, TypeError, KeyError):
                return None, "tool_receipt"
        try:
            StructuredOutputCodec(schema).decode_json(output)
        except (ValueError, TypeError, KeyError):
            return None, "response_schema"
    usage = next(event["usage"] for event in map(strict_json_loads, jsonl_lines(safe))
                 if event["type"] == "turn.completed")
    if startup and _tokens(usage) <= 0:
        return None, "unsafe_event_stream"
    marker = {"kind": "completed_cli_error", "usage": usage}
    if narrow:
        if notices:
            marker["notice_count"] = errors
            if startup:
                marker["startup_warning"] = "approval_policy_advisory"
        else:
            marker["kind"] = "completed_response_error"
    return marker, None


def _require(condition, message):
    if not condition:
        raise IntegrityError("Local Codex attempt: " + message)


def _identifier(policy, operation):
    # Never derive the ID from the prompt, time or generated data. A different
    # input must collide with the original claim rather than buy a new one.
    return digest(canonical([policy.run_id, operation]))[:32]


def _wire_identity(wire, executable):
    return digest(canonical({
        "prompt": wire["prompt"], "schema": wire["schema"], "model": wire["model"],
        "media": [part["sha256"] for part in wire["media"]], "executable": executable,
    }))


def _tokens(usage):
    return sum(usage[name] for name in ("input_tokens", "output_tokens"))


# The generic backend deliberately leaves some CLI transport notices unclassified.
# Match the entire notice, never a keyword in arbitrary diagnostic or model text.
_IDLE = (r"(?:idle time(?:d out|out)(?: waiting for (?:sse|websocket(?: response)?))?"
         r"|timed out waiting for websocket(?: response)?)")
_CLOSED = (r"(?:(?:stream (?:closed|ended)|websocket closed)(?: before response\.completed)?"
           r"|eof before response\.completed)")
_CAUSE = rf"(?:{_IDLE}|{_CLOSED}(?:: (?:{_IDLE}|websocket closed))?)"
_NOTICE = re.compile(
    rf"(?:reconnecting(?:\.\.\.|…)? [1-9]\d*/[1-9]\d*(?: \({_CAUSE}\))?|{_CAUSE})", re.I,
)
_LOG_PREFIX = re.compile(
    r"^(?:[0-9T:.+Z-]+ +)?(?:WARN|ERROR) +codex[\w:]*: +",
)


# Network disconnects can accompany the CLI's fixed approval advisory. Only
# recognize complete transport messages. A prefix alone cannot clear a denial.
_DISCONNECT = (
    r"stream disconnected(?: before completion)?"
    rf"(?:: (?:{_CAUSE}|connection (?:closed|reset)(?: by peer)?|"
    r"an error occurred while processing your request\. You can retry your request, "
    r"or contact us through our help center at help\.openai\.com if the error persists\. "
    r"Please include the request ID [a-z0-9_-]{8,128} in your message\.))?"
)
_NETWORK_NOTICE = re.compile(
    rf"(?:reconnecting(?:\.\.\.|…)? [1-9]\d*/[1-9]\d* \({_DISCONNECT}\)|{_DISCONNECT})", re.I,
)


def _turn_counts(errors):
    return {"thread.started": 1, "turn.started": 1, **({"error": errors} if errors else {})}


def _response_only_notices(raw, diagnostic, counts, *, startup=False):
    """Certify a single empty turn. Any extra data or unrecognized error stops it."""
    if diagnostic["event_error_codes"] or counts["unknown"] or not (startup or sum(counts.values())):
        return None
    events = iter(map(strict_json_loads, jsonl_lines(raw.stdout)))
    start = next(events, None)
    if (not start or start.get("type") != "thread.started" or set(start) - {"type", "thread_id"}
            or "thread_id" in start and not re.fullmatch(
                r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", str(start["thread_id"]), re.I)
            or next(events, None) != {"type": "turn.started"}):
        return None
    for event in events:
        message = event.get("message")
        fields = {"type", "message", "item"} if startup else {"type", "message"}
        if (event.keys() - fields or event.get("item") is not None or event["type"] != "error"
                or not isinstance(message, str)
                or not _notice(message)):
            return None
    if startup:
        if (not known_startup_warning(raw.stderr) or raw.stderr_bytes != len(raw.stderr.encode())
                or raw.stdout_bytes != len(raw.stdout.encode())
                or diagnostic.get("stderr_sha256") != digest(raw.stderr.encode())
                or diagnostic.get("stdout_sha256") != digest(raw.stdout.encode())):
            return None
        return {"version": 2, "counts": counts, "stderr_notices": 0, "output_bytes": 0,
                "startup_warning": "approval_policy_advisory", "diagnostic_sha256": digest(canonical(diagnostic))}
    lines = raw.stderr.splitlines()
    if any(not _NOTICE.fullmatch(_LOG_PREFIX.sub("", line)) for line in lines):
        return None
    return {"version": 1, "counts": counts, "stderr_notices": len(lines),
            "output_bytes": 0, "diagnostic_sha256": digest(canonical(diagnostic))}


def timeout_evidence(raw, reaped, diagnostic, *, tools, execution=False, response_only=False,
                     allow_silent_start=False):
    """Record observed cancellation, never infer remote cost or accept a partial response."""
    diagnostic = strict_json_loads(diagnostic)
    categories = diagnostic["diagnostic_categories"]
    startup = known_startup_warning(raw.stderr)
    if (not raw.timed_out or raw.code != -signal.SIGKILL or len(reaped) != 1
            or raw.limit_exceeded is not None or raw.stdout_truncated or raw.stderr_truncated
            or categories not in (["network"], ["unknown"]) or (not startup and _DENIED.search(raw.stderr))):
        return None
    tokens, log = relay.usage_diagnostic(raw.stdout)
    if (log["usage_error"] and log["usage_error"]["code"] != "missing_completed_turn"
            or log["item_counts"].get("error") or log["item_counts"].get("unknown")):
        return None
    marker = {"kind": "local_group_reaped", "pgid": reaped[0], "signal": "SIGKILL",
              "group_gone": True, "observed_tokens": tokens}
    errors = log["event_counts"].get("error", 0)
    if startup or (errors and categories == ["unknown"]):
        if (not (errors or allow_silent_start) or not response_only or tools or execution
                or tokens is not None or log["item_counts"]
                or type(reaped[0]) is not int or reaped[0] <= 0
                or log["event_counts"] != _turn_counts(errors)):
            return None
        notices = _response_only_notices(raw, diagnostic, relay.timeout_error_counts(raw.stdout), startup=startup)
        if notices is None:
            return None
        return {**marker, "usage": None, "transport_error_events": errors,
                "response_only_notices": notices}
    # A transport disconnect may be reported several times before a hard
    # timeout. Classify each error independently, then inspect the rest of
    # the stream for disallowed activity. A partial answer is never accepted.
    from ..backends import failure_diagnostic
    clean, disconnects = [], 0
    for line in jsonl_lines(raw.stdout):
        event = strict_json_loads(line)
        if event["type"] != "error":
            clean.append(line)
            continue
        categories = strict_json_loads(failure_diagnostic(line, ""))["diagnostic_categories"]
        if "item" in event or _DENIED.search(str(event)) or categories != ["network"]:
            return None
        disconnects += 1
    safe, problem = relay.safe_events("\n".join(clean), paper_tools_enabled=tools, execution=execution)
    if problem:
        return None
    usage = next((event["usage"] for event in map(strict_json_loads, jsonl_lines(safe))
                  if event["type"] == "turn.completed"), None)
    return {**marker, "usage": usage, "transport_error_events": disconnects}


def _verify_notices(dispatch, process, request, marker, diagnostic):
    from . import diagram, paper_tools

    info = dispatch["cli_diagnostics"]
    raw, log = info["original_process"], info["jsonl"]
    notices = marker["response_only_notices"]
    startup = notices.get("version") == 2 if isinstance(notices, dict) else False
    if startup:
        _require(any(diagnostic.get("stderr_sha256") == digest(text.encode())
                     and raw["stderr_bytes"] == len(text.encode()) for text in _STARTUP_WARNINGS),
                 "unverified timeout startup warning")
    counts = info.get("timeout_error_counts")
    errors = marker["transport_error_events"]
    _require(
        request and not paper_tools.enabled(request["role"], request["inputs"])
        and not diagram.enabled(request["role"], request["inputs"])
        and "concurrent_figures" not in dispatch
        and not {"paper_execution", "experiment_wait_seconds", "paper_harness", "paper_diagram",
                 "structured_response_overflow"}.intersection(info)
        and (diagnostic["diagnostic_categories"] == ["unknown"]
             or startup and diagnostic["diagnostic_categories"] == ["network"])
        and not diagnostic["event_error_codes"]
        and marker["usage"] is None and log["item_counts"] == {}
        and (errors > 0 or startup and dispatch["allow_timeout_retries"] is True)
        and log["event_counts"] == _turn_counts(errors)
        and log["record_count"] == errors + 2 and info["agent_messages"] == relay.structured_message_diagnostic("")
        and raw["stdout_bytes"] == process["stdout_bytes"] > 0
        and raw["stderr_bytes"] == process["stderr_bytes"]
        and isinstance(counts, dict) and counts.keys() == relay.timeout_error_counts("").keys()
        and all(type(n) is int and n >= 0 for n in counts.values())
        and not counts["unknown"] and sum(counts.values()) == errors
        and isinstance(notices, dict) and type(notices.get("stderr_notices")) is int
        and 0 <= notices["stderr_notices"] <= raw["stderr_bytes"]
        and (notices["stderr_notices"] == 0 if startup else bool(notices["stderr_notices"]) == bool(raw["stderr_bytes"]))
        and canonical(notices) == canonical({
            "version": 2 if startup else 1, "counts": counts, "stderr_notices": notices["stderr_notices"],
            **({"startup_warning": "approval_policy_advisory"} if startup else {}),
            "output_bytes": 0, "diagnostic_sha256": digest(canonical(diagnostic)),
        }), "invalid response-only timeout evidence",
    )


def _timeout(dispatch, process, output, request=None):
    info = dispatch.get("cli_diagnostics") or {}
    marker = info.get("paper_timeout")
    if marker is None:
        return False
    raw, log = info["original_process"], info["jsonl"]
    diagnostic = strict_json_loads(process["stderr"])
    _require(
        marker["kind"] == "local_group_reaped" and marker["signal"] == "SIGKILL"
        and marker["group_gone"] is True and type(marker["pgid"]) is int and marker["pgid"] > 0
        and raw["code"] == -signal.SIGKILL and process["code"] in (-signal.SIGKILL, 124)
        and raw["timed_out"] is True and process["timed_out"] is True
        and not any(raw[k] or process[k] for k in ("stdout_truncated", "stderr_truncated", "limit_exceeded"))
        and not process["stdout"] and output is None and "paper_transient" not in info
        and "timeout_blocked" not in info
        and diagnostic["diagnostic_categories"] in (["network"], ["unknown"])
        and not log["malformed_count"] and log["record_count"] == log["parsed_count"]
        and not any(log["event_counts"].get(k) for k in ("turn.failed", "unknown"))
        and type(marker["transport_error_events"]) is int
        and marker["transport_error_events"] == log["event_counts"].get("error", 0)
        and (not marker["transport_error_events"] or diagnostic["diagnostic_categories"] == ["network"]
             or "response_only_notices" in marker)
        and not any(log["item_counts"].get(k) for k in ("error", "unknown", "command_execution",
                                                         "web_search", "file_change"))
        and marker["observed_tokens"] == dispatch["observed_tokens"],
        "invalid timeout or cancellation evidence",
    )
    if any(diagnostic.get("stderr_sha256") == digest(text.encode()) for text in _STARTUP_WARNINGS):
        notices = marker.get("response_only_notices")
        _require(isinstance(notices, dict) and notices.get("version") == 2,
                 "missing timeout startup warning evidence")
    if "response_only_notices" in marker:
        _verify_notices(dispatch, process, request, marker, diagnostic)
    usage = marker["usage"]
    if usage is None:
        _require(dispatch["usage_status"] == "unknown" and dispatch["observed_tokens"] is None
                 and log["completed_count"] == 0 and not log["event_counts"].get("turn.completed")
                 and log["usage_error"]["code"] == "missing_completed_turn", "unverified timeout usage")
    else:
        _require(dispatch["usage_status"] == "known" and log["usage_error"] is None
                 and log["completed_count"] == log["event_counts"]["turn.completed"] == 1
                 and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens"))
                 and _tokens(usage) == dispatch["observed_tokens"], "inconsistent timeout usage")
    return True


def _retryable(dispatch, process, request):
    info = dispatch.get("cli_diagnostics") or {}
    if "workspace_overflow" in info:
        from . import paper_tools
        from .event_capture import ToolEventCapture

        marker = info["workspace_overflow"]
        raw, capture, usage = info["original_process"], info["tool_capture"], marker["usage"]
        _require(
            paper_tools.enabled(request["role"], request["inputs"])
            and request["role"] != paper_tools.EXECUTION_ROLE
            and not raw["code"] and not raw["timed_out"] and not raw["limit_exceeded"]
            and raw["stdout_truncated"] and not raw["stderr_truncated"]
            and process["code"] == 125 and process["stdout_truncated"] and not process["timed_out"]
            and process["limit_exceeded"] == relay.RESPONSE_OVERFLOW and not process["stdout"]
            and capture["projected_bytes"] == marker["projected_bytes"]
            and marker["projected_bytes"] > marker["limit"] == capture["limit"] == ToolEventCapture.COMPACT_LIMIT
            and marker["records"] > marker["workspace_calls"] > 0
            and set(usage) == {"input_tokens", "output_tokens"}
            and all(type(v) is int and v >= 0 for v in usage.values())
            and sum(usage.values()) == dispatch["observed_tokens"] > 0
            and not {"paper_execution", "paper_transient", "paper_timeout", "paper_harness"}.intersection(info),
            "invalid workspace capture overflow",
        )
        return True
    marker = info.get("paper_transient")
    if not marker:
        return False
    raw, log = info["original_process"], info["jsonl"]
    usage = marker["usage"]
    diagnostic = strict_json_loads(process["stderr"])
    single = marker["kind"] == "completed_response_error"
    startup = next((text for text in _STARTUP_WARNINGS
                    if diagnostic.get("stderr_sha256") == digest(text.encode())), None)
    if startup is not None or "startup_warning" in marker:
        _require(startup is not None and raw["stderr_bytes"] == len(startup.encode())
                 and marker.get("startup_warning") == "approval_policy_advisory"
                 and not single and "notice_count" in marker and dispatch["observed_tokens"] > 0
                 and diagnostic["diagnostic_categories"] == ["unknown"],
                 "invalid startup advisory evidence")
    if single or "notice_count" in marker:
        from . import diagram, paper_tools

        count = 1 if single else marker["notice_count"]
        counts = info.get("failed_event_counts", {})
        records = info["agent_messages"]
        response = info.get("discarded_response", {})
        message = records["records"][0] if len(records["records"]) == 1 else {}
        _require(
            type(count) is int and count > 0 and not diagnostic["event_error_codes"]
            and (not single or "notice_count" not in marker and diagnostic["diagnostic_categories"] == ["unknown"])
            and not paper_tools.enabled(request["role"], request["inputs"])
            and not diagram.enabled(request["role"], request["inputs"])
            and ("concurrent_figures" not in dispatch or request["role"] == "paperorchestra_model"
                 and request["inputs"].get("upstream_role") in relay.FIGURE_ROLES)
            and not {"paper_execution", "experiment_wait_seconds", "paper_diagram",
                     "paper_harness", "structured_response_overflow"}.intersection(info)
            and log["event_counts"] == {"thread.started": 1, "turn.started": 1, "error": count,
                                        "item.completed": 1, "turn.completed": 1}
            and log["item_counts"] == {"agent_message": 1} and log["record_count"] == count + 4
            and records["count"] == 1 and message.get("status") == "valid_json"
            and message.get("object_root") is True and type(message.get("characters")) is int
            and 0 < message["characters"] <= relay.OUTPUT_LIMIT
            and re.fullmatch("[0-9a-f]{64}", str(message.get("sha256")))
            and (single and canonical(response) == canonical({
                     "present": False, "bytes": 0, "sha256": None, "matches_message": False,
                 })
                 or response.get("matches_message") is True and response.get("present") is True
                 and response.get("sha256") == message["sha256"] and type(response.get("bytes")) is int
                 and message["characters"] <= response["bytes"] <= relay.OUTPUT_LIMIT)
            and counts.keys() == relay.timeout_error_counts("").keys()
            and all(type(n) is int and n >= 0 for n in counts.values())
            and (single or counts["unknown"] == 0) and sum(counts.values()) == count,
            "invalid completed transport notice",
        )
    _require(
        marker["kind"] in {"completed_cli_error", "completed_response_error"} and raw["code"] == 0
        and "transient_blocked" not in info and not log["malformed_count"]
        and log["record_count"] == log["parsed_count"]
        and not any(raw[k] or process[k] for k in ("timed_out", "stdout_truncated", "stderr_truncated"))
        and not raw["limit_exceeded"] and process["limit_exceeded"] == relay.FAILED_EVENT
        and process["code"] == 125 and not process["stdout"]
        and log["usage_error"] is None and log["completed_count"] == 1
        and log["event_counts"].get("error", 0) > 0 and not log["event_counts"].get("turn.failed")
        and log["event_counts"].get("turn.completed") == 1
        and set(diagnostic["diagnostic_categories"]) <= {"network", "unknown"}
        and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens"))
        and dispatch["observed_tokens"] == _tokens(usage),
        "inconsistent completed-error receipt",
    )
    return True


def _wire_binding(request, wire, *, before_dispatch=False):
    # The wire schema's required arrays preserve Pydantic field order. Loading
    # canonical JSON sorts object keys, so compiling a stored domain schema
    # again can change those arrays. Verify the actual pair as sent instead.
    if before_dispatch:
        compiled = StructuredOutputCodec(request["schema"])
        _require(compiled.wire_schema == wire["schema"], "changed wire schema before dispatch")
    identity = digest(canonical({"version": STRUCTURED_CODEC_VERSION,
                                 "domain_schema": request["schema"], "wire_schema": wire["schema"]}))
    inputs = strict_json_loads(wire["prompt"])["inputs"]
    if request["role"] == "paperorchestra_model" and inputs.get("media"):
        images = [(m["mime_type"], m["sha256"]) for m in inputs["media"]
                  if m["mime_type"] in ("image/png", "image/jpeg")]
        _require(images == [(m["mime_type"], m["sha256"]) for m in wire["media"]],
                 "paper image attachment changed")
    contract = inputs.pop(STRUCTURED_WIRE_CONTRACT_KEY)
    _require(wire["role"] == request["role"] and contract["version"] == STRUCTURED_CODEC_VERSION
             and contract["codec_identity"] == identity and canonical(inputs) == canonical(request["inputs"]),
             "prompt or schema mismatch")
    return {"codec_identity": identity, "domain_schema_sha256": digest(canonical(request["schema"])),
            "wire_schema_sha256": digest(canonical(wire["schema"]))}


def _proof(policy, operation, request, claim, dispatch, response):
    wire = claim["request"]
    identity = relay.validate_request(wire, policy, paper_harness=True)
    process, output = relay.validate_response(response, wire)
    _require(
        wire["request_id"] == _identifier(policy, operation)
        and claim["status"] == "dispatch_claimed" and claim["request_sha256"] == identity
        and dispatch["request_sha256"] == identity and dispatch["status"] == "completed"
        and dispatch["synthetic"] is False and dispatch["model"] == request["model"] == wire["model"]
        and dispatch.get("reasoning_effort") == policy.effort_for_wire(wire)
        and dispatch["source_sha256"] == policy.source_sha256 and dispatch["relay_sha256"] == policy.relay_sha256
        and dispatch["returncode"] == process["code"] and dispatch["timed_out"] == process["timed_out"]
        and wire["created_at"] <= claim["claimed_at"] <= dispatch["started_at"] <= wire["deadline"]
        and dispatch["started_at"] <= dispatch["completed_at"],
        "unbound dispatch or completion",
    )
    known = dispatch["usage_status"] == "known"
    tokens = dispatch["observed_tokens"]
    _require((known and type(tokens) is int and tokens >= 0) or
             (dispatch["usage_status"] == "unknown" and tokens is None), "invalid usage")
    _require(type(dispatch.get("allow_timeout_retries")) is bool, "missing timeout permission record")
    _verify_completed_reconnect(dispatch, process, response, request)
    timeout = _timeout(dispatch, process, output, request)
    return {
        "operation": operation, "request_id": wire["request_id"], "request_sha256": identity,
        "codec": _wire_binding(request, wire),
        "wire": _wire_identity(wire, claim["local_executable_sha256"]),
        "claim_sha256": digest(canonical(claim)), "dispatch_sha256": digest(canonical(dispatch)),
        "response_sha256": digest(canonical(response)),
        "prompt_sha256": digest(wire["prompt"].encode()), "output_sha256": response["response_sha256"],
        "cli_success": process["code"] == 0 and not process["timed_out"] and output is not None,
        "timeout": timeout,
        "allow_timeout_retries": dispatch["allow_timeout_retries"],
        "observed_tokens": tokens,
        "retryable": (dispatch["allow_timeout_retries"] if timeout else
                      known and output is None and _retryable(dispatch, process, request)),
    }


def _attempt_rows(store, key):
    prefix = "model/" + key + "/"
    rows = list(store.db.execute(
        "SELECT * FROM live_operations WHERE substr(key,1,?)=? AND instr(substr(key,?),'/')=0 ORDER BY rowid",
        (len(prefix), prefix, len(prefix) + 1)))
    limit = _attempt_limit(store, key) if len(rows) > MAX_RETRIES + 1 else MAX_RETRIES + 1
    for number, row in enumerate(rows):
        _require(number < limit and row["key"] == prefix + str(number)
                 and row["kind"] == "model", "attempts are missing, reordered or exceed the retry limit")
        if row["status"] == "running" or not row["result_ref"]:
            raise AmbiguousCall("Uncommitted local Codex attempt: " + row["key"])
        _require(row["status"] == "failed" or
                 (row["status"] == "success" and number == len(rows) - 1),
                 "unexpected operation after success")
    return rows


def physical_attempts(store, key):
    """The original invocation and its output corrections share one dispatch cap."""
    from ..integrations.paperorchestra import parser_retry
    from .output_recovery import MAX_CORRECTIONS, split_key, step_key
    if parser_retry.SUFFIX in key or store.db.execute(
            "SELECT 1 FROM calls WHERE key=?", (parser_retry.PREFIX + key,)).fetchone():
        return parser_retry.physical_attempts(store, key)
    base, requested = split_key(key)
    total, previous = 0, True
    for i in range(MAX_CORRECTIONS + 1):
        rows = _attempt_rows(store, step_key(base, i))
        _require(i >= requested or rows, "missing output correction predecessor")
        _require(not rows or previous, "output correction attempts are not contiguous")
        total += len(rows)
        previous = bool(rows)
    return total


RECONNECT_AUTH = "codex/archived-response-reconnect-v1"


TIMEOUT_HANDOFF = "codex/archived-empty-timeout-v1"
RECONNECT_MODE = "codex/validated-reconnect-v2"
RECONNECT_EXTENSION = "codex/archived-reconnect-extension-v2"


def enable_completed_reconnects(store):
    """Opt into validation of completed response-only paper turns under the campaign lock."""
    _require(not store.get("live_final") and not store.get("live_frozen"), "closed paper campaign")
    store.set(RECONNECT_MODE, True)


def _notice(message):
    if not isinstance(message, str) or not message.strip() or _DENIED.search(_transport_stderr(message)):
        return False
    return bool(_NOTICE.fullmatch(message) or _NETWORK_NOTICE.fullmatch(message)
                or _RECONNECT_STATUS.fullmatch(message)
                or re.fullmatch(r"reconnecting(?:\.\.\.|…) waiting for network[. …]*", message, re.I))


def completed_reconnect(raw, diagnostic, output, schema):
    """Filter only verified transport events inside one otherwise complete response turn."""
    if (raw.code or raw.timed_out or raw.limit_exceeded or raw.stderr_truncated or raw.stdout_truncated
            or not output or raw.stderr not in (*_STARTUP_WARNINGS, "", "Reading prompt from stdin...\n")
            or raw.stderr_bytes != len(raw.stderr.encode())):
        return None
    try:
        detail = strict_json_loads(diagnostic)
        if (detail["diagnostic_categories"] not in (["unknown"], ["network"])
                or detail["event_error_codes"] or detail["stderr_sha256"] != digest(raw.stderr.encode())
                or detail["stdout_sha256"] != digest(raw.stdout.encode())):
            return None
        kept, kinds, notices = [], [], []
        for line in jsonl_lines(raw.stdout):
            event = strict_json_loads(line)
            kind = event["type"]
            if kind == "error":
                if (kinds != ["thread.started", "turn.started"]
                        or set(event) - {"type", "message", "item"} or event.get("item") is not None
                        or not _notice(event["message"])):
                    return None
                notices.append(digest(event["message"].encode()))
                continue
            if len(kept) >= 4 or not _unambiguous_metadata(event, event.get("item")):
                return None
            kinds.append(kind)
            kept.append(line)
        if not notices or kinds != ["thread.started", "turn.started", "item.completed", "turn.completed"]:
            return None
        agent = strict_json_loads(kept[2])["item"]
        if (agent["type"] != "agent_message" or agent.get("phase") not in (None, "final_answer")
                or agent.get("status", "completed") != "completed" or agent["text"] != output.strip()
                or not 0 < len(output.encode()) <= relay.OUTPUT_LIMIT):
            return None
        StructuredOutputCodec(schema).decode_json(output)
        clean, error = relay.safe_events("\n".join(kept))
        if error or not relay.usage_tokens(clean):
            return None
        return clean, dict(version=2, notice_count=len(notices), notices_sha256=digest(canonical(notices)),
                           response_sha256=digest(output.encode()), clean_sha256=digest(clean.encode()),
                           startup=known_startup_warning(raw.stderr))
    except (KeyError, AttributeError, ValueError, TypeError, RecursionError):
        return None


def _verify_completed_reconnect(dispatch, process, response, request):
    info = dispatch.get("cli_diagnostics") or {}
    marker = info.get("completed_reconnect")
    if marker is None or marker.get("version") == 1:
        return
    from ..integrations.paperorchestra.mixed import routes
    log, raw = info["jsonl"], info["original_process"]
    details = strict_json_loads(process["stderr"])
    count = marker["notice_count"]
    warnings = _STARTUP_WARNINGS if marker["startup"] else ("", "Reading prompt from stdin...\n")
    _require(marker["version"] == 2 and routes(request["role"], request["inputs"])
             and type(count) is int and count > 0 and log["event_counts"] == {
                 "thread.started": 1, "turn.started": 1, "error": count, "item.completed": 1, "turn.completed": 1}
             and log["item_counts"] == {"agent_message": 1}
             and log["record_count"] == log["parsed_count"] == 4 + count and not log["malformed_count"]
             and log["completed_count"] == 1 and log["usage_error"] is None
             and not any(raw[k] or process[k] for k in
                         ("code", "timed_out", "limit_exceeded", "stdout_truncated", "stderr_truncated"))
             and dispatch["usage_status"] == "known"
             and relay.usage_tokens(process["stdout"]) == dispatch["observed_tokens"] > 0
             and details["diagnostic_categories"] in (["unknown"], ["network"]) and not details["event_error_codes"]
             and any(digest(t.encode()) == details["stderr_sha256"] and len(t.encode()) == raw["stderr_bytes"]
                     for t in warnings)
             and re.fullmatch("[a-f0-9]{64}", marker["notices_sha256"])
             and marker["clean_sha256"] == digest(process["stdout"].encode())
             and marker["response_sha256"] == response["response_sha256"] and response["response"] is not None,
             "inconsistent completed reconnect receipt")


_RECONNECT_STATUS = re.compile(
    r"reconnecting(?:\.\.\.|…)?\s+[1-9]\d*/[1-9]\d*"
    r"(?: \((?:connection (?:reset|closed)(?: by peer)?|request timed out|"
    r"timed out|temporary network failure|unexpected status 50[0234](?: [A-Za-z ]{1,40})?)\))?"
    r"(?: in [0-9.]+ ?(?:ms|s))?[. …]*", re.I,
)


def _archived_attempt(store, name, proof):
    """Recheck an immutable rejected receipt. Never restore its discarded content."""
    _require(isinstance(name, str) and re.fullmatch("[a-zA-Z0-9_-]{1,96}", name)
             and name != "model-ledger" and re.fullmatch("[a-f0-9]{32}", proof["request_id"]),
             "invalid archived ledger")
    root = store.root / name
    folder = root / "claims" / proof["request_id"]
    _require(not any(p.is_symlink() for p in (root, folder.parent, folder)), "linked prior ledger")
    parts = {}
    for kind, limit in (("claim", relay.REQUEST_LIMIT + 4096), ("dispatch", 16384), ("response", relay.RESPONSE_LIMIT)):
        path = folder / (kind + ".json")
        _require(path.is_file() and not path.is_symlink() and file_digest(path) == proof[kind + "_sha256"],
                 "changed archived attempt")
        parts[kind] = relay.read_json(path, limit)
    return parts


def _check_reconnect_evidence(proof, dispatch, response):
    info = dispatch["cli_diagnostics"]
    process = response["process"]
    details = strict_json_loads(process["stderr"])
    raw, log = info["original_process"], info["jsonl"]
    agent, discarded = info["agent_messages"], info["discarded_response"]
    record = agent["records"][0] if len(agent["records"]) == 1 else {}
    count = log["event_counts"].get("error")
    notices = info["transport_notice_counts"]
    _require(type(count) is int and count > 0 and type(notices.get("recognized")) is int
             and 0 <= notices["recognized"] <= count
             and not (proof["cli_success"] or proof["timeout"] or proof["retryable"])
             and proof["output_sha256"] is None and response["response"] is None
             and dispatch["usage_status"] == "known" and dispatch["observed_tokens"] == proof["observed_tokens"] > 0
             and raw["code"] == 0 and process["code"] == 125 and not process["stdout"]
             and not raw["limit_exceeded"] and process["limit_exceeded"] == relay.FAILED_EVENT
             and not any(raw[k] or process[k] for k in ("stderr_truncated", "stdout_truncated", "timed_out"))
             and details.get("diagnostic_categories") == ["unknown"] and details.get("event_error_codes") == []
             and any(details["stderr_sha256"] == digest(t.encode()) and len(t.encode()) == raw["stderr_bytes"]
                     for t in _STARTUP_WARNINGS)
             and details["transient_blocked"] == info["transient_blocked"] == "stderr_denial"
             and info["stderr_filter_matches"] == ["approval_policy_advisory"]
             and notices == {"recognized": notices["recognized"], "unrecognized": count - notices["recognized"],
                             "unexpected_metadata": 0}
             and info["failed_event_counts"] == dict(relay.timeout_error_counts(""), reconnect=count)
             and log["event_counts"] == {"thread.started": 1, "turn.started": 1, "error": count,
                                         "item.completed": 1, "turn.completed": 1}
             and log["item_counts"] == {"agent_message": 1} and log["record_count"] == log["parsed_count"] == count + 4
             and log["completed_count"] == 1 and not log["malformed_count"] and log["usage_error"] is None
             and agent["count"] == 1 and record.get("status") == "valid_json" and record.get("object_root") is True
             and discarded["present"] and discarded["matches_message"] and 0 < discarded["bytes"] <= relay.OUTPUT_LIMIT
             and discarded["sha256"] == record["sha256"] and re.fullmatch("[a-f0-9]{64}", record["sha256"])
             and not {"paper_execution", "paper_diagram", "paper_harness", "paper_timeout",
                      "paper_transient", "tool_capture"}.intersection(info),
             "not a settled discarded response with reconnect hints only")


def _check_empty_timeout(proof, dispatch, response):
    """Check a legacy empty turn, without inferring the redacted error messages.

    In the reviewed relay, unsafe_or_unrecognized_stream is reachable only
    after reaping the process group and excluding partial files and tools.
    This is a manual handoff boundary, never a live retry classifier.
    """
    info, process = dispatch["cli_diagnostics"], response["process"]
    details = strict_json_loads(process["stderr"])
    raw, log = info["original_process"], info["jsonl"]
    errors = log["event_counts"].get("error")
    _require(info.get("timeout_blocked") == "unsafe_or_unrecognized_stream"
             and not {"paper_timeout", "paper_transient", "paper_execution", "paper_diagram", "paper_harness",
                      "tool_capture", "discarded_response", "structured_response_overflow"}.intersection(info)
             and "concurrent_figures" not in dispatch and info.get("transport_notice_counts") is None
             and not (proof["timeout"] or proof["retryable"] or proof["cli_success"])
             and proof["observed_tokens"] is dispatch["observed_tokens"] is None
             and dispatch["usage_status"] == "unknown" and dispatch["timed_out"] is True
             and proof["output_sha256"] is response["response"] is None and not process["stdout"]
             and raw["timed_out"] is process["timed_out"] is True and raw["code"] == -signal.SIGKILL
             and process["code"] in (124, 125) and process["limit_exceeded"] == relay.UNKNOWN_USAGE
             and not raw["limit_exceeded"] and raw["stdout_bytes"] == process["stdout_bytes"] > 0
             and raw["stderr_bytes"] == process["stderr_bytes"]
             and not any(raw[k] or process[k] for k in ("stderr_truncated", "stdout_truncated"))
             and details["diagnostic_categories"] in (["unknown"], ["network"]) and not details["event_error_codes"]
             and any(details["stderr_sha256"] == digest(t.encode()) and len(t.encode()) == raw["stderr_bytes"]
                     for t in _STARTUP_WARNINGS)
             and type(errors) is int and errors > 0 and log["event_counts"] == _turn_counts(errors)
             and info["timeout_error_counts"] == dict(relay.timeout_error_counts(""), reconnect=errors)
             and log["record_count"] == log["parsed_count"] == errors + 2 and not log["malformed_count"]
             and log["item_counts"] == {} and log["completed_count"] == 0
             and log["usage_error"]["code"] == "missing_completed_turn"
             and info["agent_messages"] == relay.structured_message_diagnostic(""),
             "not a settled empty response-only timeout")


def authorize_archived_timeout(store, policy, archive, operation, *, reviewed_relay, reviewed_dispatch):
    """Explicitly bind one inspected legacy cancellation to the identical CLI request."""
    from ..integrations.paperorchestra.mixed import routes
    key = operation.removeprefix("model/").rsplit("/", 1)[0]
    rows = _attempt_rows(store, key)
    request = store.json(store.get("request/" + key))
    _require(not store.get(TIMEOUT_HANDOFF) and not store.get("live_frozen") and not store.get("live_final")
             and rows and rows[-1]["key"] == operation and rows[-1]["status"] == "failed"
             and routes(request["role"], request["inputs"]) and request["model"] == policy.orchestra_model
             and not store.cached("live-agent/" + key, request) and physical_attempts(store, key) == len(rows)
             and policy.relay_sha256 == reviewed_relay, "ineligible archived timeout")
    proof = _check_rows(store, request, rows)
    parts = _archived_attempt(store, archive, proof)
    _require(proof == _proof(policy, operation, request, **parts) and proof["dispatch_sha256"] == reviewed_dispatch,
             "unbound archived timeout")
    _check_empty_timeout(proof, parts["dispatch"], parts["response"])
    record = dict(operation=operation, archive=archive, proof=digest(canonical(proof)),
                  receipt=rows[-1]["result_ref"], request=rows[-1]["request_hash"])
    store.set(TIMEOUT_HANDOFF, store.put_json(record, "archived-timeout"))


def _base_limit(store, key):
    ref = store.get(RECONNECT_EXTENSION)
    return MAX_RETRIES + 1 + int(bool(ref and store.json(ref)["operation"] == f"model/{key}/{MAX_RETRIES}"))


def _attempt_limit(store, key):
    limit = _base_limit(store, key)
    handoff = store.get(TIMEOUT_HANDOFF)
    if handoff:
        prefix, index = store.json(handoff)["operation"].rsplit("/", 1)
        if prefix == "model/" + key:
            _require(index in map(str, range(limit)), "invalid timeout predecessor")
            # One replacement and at most one additional verified timeout retry.
            return max(limit, int(index) + 3)
    return limit


def authorize_archived_reconnect(store, policy, archive, operation, *, extend_exhausted=False):
    """Opt in to one new physical attempt after an archived advisory collision."""
    from ..integrations.paperorchestra.mixed import routes
    key = operation.removeprefix("model/").rsplit("/", 1)[0]
    rows = _attempt_rows(store, key)
    request = store.json(store.get("request/" + key))
    target = RECONNECT_EXTENSION if extend_exhausted else RECONNECT_AUTH
    used = physical_attempts(store, key)
    _require(type(extend_exhausted) is bool and not store.get(target)
             and not store.get("live_frozen") and not store.get("live_final")
             and routes(request["role"], request["inputs"]) and request["model"] == policy.orchestra_model
             and rows and rows[-1]["key"] == operation and rows[-1]["status"] == "failed"
             and not store.cached("live-agent/" + key, request)
             and (used == len(rows) == MAX_RETRIES + 1 if extend_exhausted else used <= MAX_RETRIES),
             "ineligible archived response retry")
    proof = _check_rows(store, request, rows)
    parts = _archived_attempt(store, archive, proof)
    _require(proof == _proof(policy, operation, request, **parts), "unbound archived response")
    _check_reconnect_evidence(proof, parts["dispatch"], parts["response"])
    record = dict(operation=operation, archive=archive, proof=digest(canonical(proof)),
                  receipt=rows[-1]["result_ref"], request=rows[-1]["request_hash"])
    store.set(target, store.put_json(record, "archived-reconnect"))
    enable_completed_reconnects(store)


def _check_rows(store, request, rows, *, output_ref=None):
    if store.get("mixed_writer_codex_media_v1"):
        from ..integrations.paperorchestra.mixed import cli_rows
        rows = cli_rows(store, request, rows)
    previous = None
    for row in rows:
        operation = row["key"]
        proof = store.cached("paper-dispatch/" + operation, request)
        _require(proof and proof["operation"] == operation and row["request_hash"] == digest(canonical(request))
                 and row["tokens"] == proof["observed_tokens"], "missing evidence or inconsistent model cost")
        _require(previous is None or (previous["wire"] == proof["wire"] and
                 (proof["allow_timeout_retries"] if previous["timeout"] else previous["retryable"])),
                 "unauthorized retry or changed wire request")
        if int(operation.rsplit("/", 1)[1]) >= MAX_RETRIES + 1:
            base = operation.removeprefix("model/").rsplit("/", 1)[0]
            if int(operation.rsplit("/", 1)[1]) >= _base_limit(store, base):
                _require(previous and previous["timeout"], "extra attempt without timeout")
        result = store.json(row["result_ref"])
        if row["status"] == "success":
            events = store.json(store.get("events/" + operation))
            _require(isinstance(events, list) and events and isinstance(events[-1], dict),
                     "missing successful Codex events")
            codec = events[-1]
            _require(proof["cli_success"] and not proof["retryable"]
                     and (output_ref is None or row["result_ref"] == output_ref)
                     and result["synthetic"] is False and result["model"] == request["model"]
                     and result["backend"] == "codex" and _tokens(result["usage"]) == row["tokens"]
                     and codec.get("type") == "scientisttwo.structured_output_codec"
                     and codec.get("origin") == "local_backend"
                     and all(codec.get(k) == v for k, v in proof["codec"].items())
                     and codec["prompt_sha256"] == proof["prompt_sha256"]
                     and codec["wire_output_sha256"] == proof["output_sha256"]
                     and codec["validated_payload_sha256"] == digest(canonical(result["payload"])),
                     "successful receipt does not match model output")
        else:
            _require(result.get("dispatch_id") == proof["request_id"]
                     # A settled failure can have no trustworthy usage. It
                     # is observable without granting permission to spend.
                     and (row["tokens"] is not None or proof["timeout"]
                          or row["status"] == "failed" and not proof["cli_success"]
                          and not proof["retryable"] and proof["output_sha256"] is None)
                     and result.get("usage_known") is (row["tokens"] is not None)
                     and result["observed_tokens"] == row["tokens"]
                     and result.get("timeout") is proof["timeout"]
                     and result.get("retryable") is proof["retryable"], "inconsistent failure accounting")
        previous = proof
        for name in (RECONNECT_AUTH, RECONNECT_EXTENSION, TIMEOUT_HANDOFF):
            ref = store.get(name)
            if not ref:
                continue
            grant = store.json(ref)
            if grant["operation"] == operation:
                _require(grant["proof"] == digest(canonical(proof)) and grant["receipt"] == row["result_ref"]
                         and grant["request"] == row["request_hash"] and row["status"] == "failed",
                         "archived reconnect authorization changed")
                archived = _archived_attempt(store, grant["archive"], proof)
                if name == TIMEOUT_HANDOFF:
                    _check_empty_timeout(proof, archived["dispatch"], archived["response"])
                    previous = dict(proof, timeout=True, archived_ledger=grant["archive"])
                    continue
                _check_reconnect_evidence(proof, archived["dispatch"], archived["response"])
                previous = dict(proof, retryable=True, archived_ledger=grant["archive"])
    if output_ref is not None:
        _require(rows and rows[-1]["status"] == "success", "no successful receipt for cached output")
    return previous


def successful_operation(store, key, request, output_ref):
    rows = _attempt_rows(store, key)
    _require(rows and rows[-1]["status"] == "success" and rows[-1]["result_ref"] == output_ref
             and rows[-1]["request_hash"] == digest(canonical(request)), "missing matching success")
    if len(rows) > 1:
        _check_rows(store, request, rows, output_ref=output_ref)
    return rows[-1]["key"]


def reconcile(store, policy, *, completed):
    """Map every physical dispatch to one exact controller operation, including failures."""
    expected = {}
    operations = {row[0] for row in store.db.execute("SELECT key FROM live_operations WHERE kind='model'")}
    logical = {name.removeprefix("model/").rsplit("/", 1)[0] for name in operations}
    calls = {row["key"].removeprefix("live-agent/"): row for row in store.db.execute(
        "SELECT * FROM calls WHERE key LIKE 'live-agent/%'")}
    from .output_recovery import PREFIX, split_key, verify_chain
    rejected = {row[0].removeprefix(PREFIX) for row in store.db.execute(
        "SELECT key FROM calls WHERE key GLOB ?", (PREFIX + "*",))}
    from ..integrations.paperorchestra import parser_retry
    parser_retry.verify_rejections(store, logical, completed=completed)
    _require(calls.keys() <= logical, "cached response without a model operation")
    _require(rejected <= logical - calls.keys(), "rejected response was cached or lost")
    if store.get("mixed_writer_policy"):
        from ..integrations.paperorchestra.mixed import verified_operations
        _require(store.json(store.get("mixed_writer_policy"))["model"] ==
                 getattr(policy, "orchestra_model", None), "wrong mixed writer model")
        api = verified_operations(store, completed=completed)
        operations -= api
        logical = {op.removeprefix("model/").rsplit("/", 1)[0] for op in operations}
    for key in logical:
        base, number = split_key(key)
        if number:
            _require(base in logical, "orphan output correction")
            physical_attempts(store, key)
        request = store.json(store.get("request/" + key))
        rows = _attempt_rows(store, key)
        call = calls.get(key)
        if call:
            _require(call["input_hash"] == digest(canonical(request)), "cached request changed")
        proof = _check_rows(store, request, rows, output_ref=call["output_ref"] if call else None)
        if key in rejected:
            verify_chain(store, key, request, rows[-1], proof, completed=completed)
        elif completed:
            _require(call, "unresolved model invocation")
        for row in rows:
            op = row["key"]
            if op in operations:
                expected[_identifier(policy, op)] = op
    links = {row[0].removeprefix("paper-dispatch/") for row in store.db.execute(
        "SELECT key FROM calls WHERE key LIKE 'paper-dispatch/%'")}
    _require(links == set(expected.values()) == operations, "dispatch inventory changed")
    return expected


def reconcile_dispatch(store, policy, expected, claim, dispatch, response):
    operation = expected.pop(claim["request"]["request_id"], None)
    _require(operation, "unmatched physical dispatch")
    key = operation.removeprefix("model/").rsplit("/", 1)[0]
    request = store.json(store.get("request/" + key))
    proof = _proof(policy, operation, request, claim, dispatch, response)
    _require(store.cached("paper-dispatch/" + operation, request) == proof, "changed ledger receipt")
    if proof["cli_success"]:
        from .output_recovery import PREFIX, verified_wire_value
        if store.cached(PREFIX + key, request):
            _require(verified_wire_value(request, dispatch, response) is not None,
                     "ineligible validation correction")
    return proof


class LocalPaperAttempts:
    """Each figure owns its own attempt state and SQLite connection."""
    figure_wave = None

    def __init__(self, store, service, *, allow_timeout_retries=False):
        self.store, self.service = store, service
        self.active = None
        self.allow_timeout_retries = allow_timeout_retries
        self.unknown = {}
        api = set()
        if store.get("mixed_writer_policy"):
            from ..integrations.paperorchestra.mixed import verified_operations
            api = verified_operations(store)
        for row in store.db.execute("SELECT key FROM live_operations WHERE kind='model' AND tokens IS NULL"):
            if row["key"] in api:
                continue
            key = row["key"].removeprefix("model/").rsplit("/", 1)[0]
            request = store.json(store.get("request/" + key))
            grant = store.get(TIMEOUT_HANDOFF)
            if grant and store.json(grant)["operation"] == row["key"]:
                # Kept as unknown in the archived ledger. Never charge it to
                # the new relay or treat it as a missing current claim.
                _check_rows(store, request, _attempt_rows(store, key))
                if not self.allow_timeout_retries:
                    raise BackendError("Archived timeout requires --allow-timeout-retries")
                continue
            proof = store.cached("paper-dispatch/" + row["key"], request)
            _require(proof and proof["timeout"] and proof["observed_tokens"] is None,
                     "unverified unknown model usage")
            self.unknown[proof["request_id"]] = proof
        service.paper_timeouts = self

    def accept_unknown(self, folder, receipt):
        """Recheck the exact prior claim under the relay lock before spending."""
        proof = self.unknown.get(folder.name)
        if not (self.allow_timeout_retries and proof and proof["timeout"]
                and digest(canonical(receipt)) == proof["dispatch_sha256"]):
            return False
        for name in ("claim", "response"):
            path = folder / (name + ".json")
            if path.is_symlink() or not path.is_file() or file_digest(path) != proof[name + "_sha256"]:
                return False
        return True

    def _authorized(self, proof):
        if proof["timeout"] and not self.allow_timeout_retries:
            raise BackendError("Stopped after verified local timeout. Retrying can incur additional "
                               "charges with unknown usage. Resume with --allow-timeout-retries to opt in.")
        return proof["timeout"] or proof["retryable"]

    def _verify_retry(self, proof):
        if "archived_ledger" in proof:
            claim = _archived_attempt(self.store, proof["archived_ledger"], proof)["claim"]
            _require(claim["local_executable_sha256"] == self.service.executable_sha256,
                     "changed executable after archived attempt")
            return
        folder = self.service.claims / proof["request_id"]
        _require(not folder.is_symlink() and folder.is_dir(), "missing prior attempt")
        for name in ("claim", "dispatch", "response"):
            path = folder / (name + ".json")
            _require(not path.is_symlink() and path.is_file() and file_digest(path) == proof[name + "_sha256"],
                     "prior receipt changed before retry")
        claim = relay.read_json(folder / "claim.json", relay.REQUEST_LIMIT + 4096)
        _require(claim["local_executable_sha256"] == self.service.executable_sha256,
                 "local executable changed before retry")

    def serve(self, wire):
        _require(self.active is not None, "missing controller reservation")
        operation, request, previous, controller = self.active
        _wire_binding(request, wire, before_dispatch=True)
        wire["request_id"] = _identifier(self.service.policy, operation)
        from ..integrations.paperorchestra import parser_retry
        if parser_retry.SUFFIX in operation:
            parser_retry.require_wire(store=self.store, key=operation.removeprefix("model/").rsplit("/", 1)[0],
                                      request=request, wire=_wire_identity(wire, self.service.executable_sha256),
                                      effort=self.service.policy.effort_for_wire(wire))
        if previous:
            _require(previous["wire"] == _wire_identity(wire, self.service.executable_sha256),
                     "retry changed the prompt, schema, executable or attachments")
        folder = self.service.claims / wire["request_id"]
        _require(not folder.exists(), "attempt already claimed")
        response = self.service.serve(wire, wave=self.figure_wave,
                                      on_dispatch=lambda: controller.resumed_dispatch(operation))
        if not folder.exists():  # Request expired before service dispatch.
            raise AmbiguousCall("No committed dispatch for local Codex attempt")
        claim = relay.read_json(folder / "claim.json", relay.REQUEST_LIMIT + 4096)
        dispatch = relay.read_json(folder / "dispatch.json", 16384)
        saved = relay.read_json(folder / "response.json", relay.RESPONSE_LIMIT)
        _require(response == saved and wire == claim["request"], "changed local dispatch")
        proof = _proof(self.service.policy, operation, request, claim, dispatch, saved)
        _require(self.store.cache("paper-dispatch/" + operation, request, proof) == proof,
                 "attempt already bound to another dispatch")
        if proof["timeout"] and proof["observed_tokens"] is None:
            self.unknown[proof["request_id"]] = proof
        return response

    def invoke(self, controller, key, request, schema):
        if self.figure_wave is None:
            return self._invoke(controller, key, request, schema)
        # Hold through reservation and durable completion. The CLI alone may
        # release this mutex. A later reservation then sees every known charge.
        with self.figure_wave.lock:
            return self._invoke(controller, key, request, schema)

    def _invoke(self, controller, key, request, schema):
        store, budget = self.store, controller.budget
        call_key = "live-agent/" + key
        rows = _attempt_rows(store, key)
        call = store.db.execute("SELECT * FROM calls WHERE key=?", (call_key,)).fetchone()
        previous = _check_rows(store, request, rows, output_ref=call["output_ref"] if call else None)
        if rows and rows[-1]["status"] == "success":
            result = store.json(rows[-1]["result_ref"])
            _require(store.cache(call_key, request, result) == result, "cached output changed")
            return schema.model_validate(AgentResult.model_validate(result).payload)
        if previous and not self._authorized(previous):
            raise BackendError("Local Codex failure is not eligible for automatic retry: " + key)
        used = physical_attempts(store, key)
        limit = _attempt_limit(store, key)
        for ordinal in range(len(rows), limit):
            if used >= limit or (ordinal >= _base_limit(store, key) and not (previous and previous["timeout"])):
                break
            operation = f"model/{key}/{ordinal}"
            if previous:
                self._verify_retry(previous)
            if ordinal and store.get("research-admission/dispatch/" + key):
                controller.admit_block("retry-dispatch/" + operation, model_calls=1)
            _require(not budget.reserve(operation, "model", request), "duplicate model reservation")
            used += 1
            controller.backend.timeout = min(controller.config.call_seconds, budget.remaining())
            started = time.monotonic()
            _require(self.active is None, "nested model attempt")
            self.active = (operation, request, previous, controller)
            try:
                result = controller.backend.invoke(request["role"], request["inputs"], schema)
                parsed = schema.model_validate(result.payload)
            except (BackendError, ValueError, OSError) as error:
                proof = store.cached("paper-dispatch/" + operation, request)
                tokens = proof["observed_tokens"] if proof else None
                retryable = bool(proof and proof["retryable"] and isinstance(error, BackendError))
                failure = {"error": str(error), "usage_known": tokens is not None, "observed_tokens": tokens,
                           "timeout": bool(proof and proof["timeout"]),
                           "dispatch_id": proof["request_id"] if proof else None, "retryable": retryable}
                budget.finish(operation, "failed", failure, time.monotonic() - started, tokens)
                store.event(operation + "/failure", store.get("live_state", {}).get("stage", "created"), str(error))
                if not (proof and isinstance(error, BackendError) and self._authorized(proof)):
                    raise
                previous = proof
                continue
            finally:
                self.active = None
            proof = store.cached("paper-dispatch/" + operation, request)
            _require(proof and proof["cli_success"] and not proof["retryable"]
                     and not result.synthetic and result.model == request["model"]
                     and _tokens(result.usage) == proof["observed_tokens"], "unexpected result provenance or usage")
            store.set("events/" + operation, store.put_json(controller.backend.events, "model-events"))
            budget.finish(operation, "success", result, time.monotonic() - started, proof["observed_tokens"])
            store.cache(call_key, request, result)
            return parsed
        raise BackendError("Local Codex retry limit exhausted: " + key)
