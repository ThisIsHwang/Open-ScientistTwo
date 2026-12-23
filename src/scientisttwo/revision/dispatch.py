"""Audited local dispatch changes for existing-paper runs, independent of scientific content."""
import json
import re

from ..backends import strict_json_loads
from ..store import IntegrityError, canonical, digest

_HIGH = "revision/high-effort-boundary"


def _boundary(rows):
    return dict(effort="high", count=len(rows), prefix_sha256=digest(canonical(rows)))


def enable_high(store, rows):
    """Pin all future calls to high without relabeling historical requests."""
    if store.get(_HIGH) is None:
        store.set(_HIGH, store.put_json(_boundary(rows)))
    high_start(store, rows)


def high_start(store, rows):
    ref = store.get(_HIGH)
    if ref is None:
        return None
    marker = store.json(ref)
    count = marker.get("count")
    if (type(count) is not int or not 0 <= count <= len(rows)
            or marker != _boundary(rows[:count])):
        raise IntegrityError("Invalid revision effort boundary")
    return count


def _valid_diagnostic(diagnostic):
    return (isinstance(diagnostic, dict)
            and set(diagnostic) == {"diagnostic_categories", "event_error_codes", "stdout_sha256", "stderr_sha256"}
            and all(isinstance(diagnostic[k], str) and re.fullmatch("[0-9a-f]{64}", diagnostic[k])
                    for k in ("stdout_sha256", "stderr_sha256")))


def _verify_limit(row, result, diagnostic):
    # The old CLI emitted a redacted diagnostic but persisted only the hash
    # of the exception. Match every byte, including the two stream digests.
    if (row["kind"] != "model" or row["status"] != "failed"
            or row["key"].split("/")[-1] not in ("0", "1", "2")
            or not _valid_diagnostic(diagnostic)
            or diagnostic["diagnostic_categories"] != ["rate_or_usage_limit"]
            or diagnostic["event_error_codes"] not in ([], ["rate_limit_error"], ["rate_limit_exceeded"],
                                                        ["usage_limit_reached"])):
        raise IntegrityError("Expected a discarded CLI limit diagnostic with attempts remaining")
    message = "Codex exited with status 1; response discarded; " + json.dumps(diagnostic, sort_keys=True)
    if result != dict(retry=False, usage=None, reason_sha256=digest(message.encode())):
        raise IntegrityError("Limit diagnostic does not match the recorded failure")


def _read_diagnostic(rows, path):
    if not rows or path.is_symlink() or not path.is_file() or path.stat().st_size > 2048:
        raise IntegrityError("Expected a small regular diagnostic file")
    try:
        data = strict_json_loads(path.read_text())
    except ValueError:
        raise IntegrityError("Expected redacted CLI diagnostic JSON") from None
    last = rows[-1]
    if (not isinstance(data, dict) or set(data) != {"operation", "diagnostic"}
            or data["operation"] != last["key"]):
        raise IntegrityError("Expected the latest operation and its diagnostic")
    return data["diagnostic"]


def check_limit(store, rows, path):
    diagnostic = _read_diagnostic(rows, path)
    _verify_limit(rows[-1], store.json(rows[-1]["result_ref"]), diagnostic)
    return diagnostic


def confirm_limit(store, rows, path):
    diagnostic = check_limit(store, rows, path)
    last = rows[-1]
    store.cache("revision/limit-rechecked/" + last["key"], last, diagnostic)


def confirmed_limit(store, row, result):
    diagnostic = store.cached("revision/limit-rechecked/" + row["key"], row)
    if diagnostic is None:
        return False
    _verify_limit(row, result, diagnostic)
    return True


SOURCES_REQUESTED = "Requested sources now supplied where available. Return runnable code."


class DiscardedProgram(RuntimeError):
    """A confirmed failure consumes its program slot, with no scientific result."""

    def __init__(self, operation, next_action):
        super().__init__(operation)
        self.next_action = next_action


def _next_program(row, request):
    """Derive the continuation from a frozen request, never from the operator."""
    if row["kind"] != "model" or row["status"] != "failed":
        return None
    key, role, inputs = row["key"], request["role"], request["inputs"]
    previous = inputs.get("previous")
    if not isinstance(previous, dict):
        return None
    if (role == "rebuttal_coder" and re.fullmatch(
            r"model/round-[0-9]{3}/reconcile/task-[1-9][0-9]*/attempt-[1-3]/code/[1-3]", key)
            and inputs.get("task") and inputs.get("verified_inputs") and inputs.get("scope")
            and isinstance(inputs.get("files"), dict) and isinstance(previous.get("code"), str)
            and isinstance(previous.get("execution"), dict)):
        code, run = previous["code"], previous["execution"]
        header = f"import json\nverified_inputs = json.loads({canonical(inputs['verified_inputs'])!r})\n"
        if (code.startswith(header) and 20 <= len(code[len(header):]) <= 60000
                and digest(code.encode()) == run.get("source")
                and (run.get("ok") is False or previous.get("critique"))):
            return "operand_edits"
    if (role == "rebuttal_coder" and re.fullmatch(
            r"model/round-[0-9]{3}/task-[1-9][0-9]*/attempt-[12]/code/[0-2]", key)
            and previous == {"reason": SOURCES_REQUESTED}
            and inputs.get("task") and inputs.get("manuscript") and "review" in inputs
            and "author_requirements" in inputs and "verified_inputs" not in inputs
            and isinstance(inputs.get("files"), dict) and isinstance(inputs.get("all_paths"), list)):
        return "split_next"
    if (role == "rebuttal_coder" and re.fullmatch(
            r"model/round-[0-9]{3}/task-[1-9][0-9]*/attempt-3/code/3", key)
            and inputs.get("task") and inputs.get("manuscript") and isinstance(inputs.get("files"), dict)
            and isinstance(inputs.get("all_paths"), list)
            and set(previous) <= {"reason", "archive_update"}
            and all(isinstance(value, str) for value in previous.values())):
        # No new slot. An unfilled final slot can deliver one program in parts.
        return "assemble"
    if (role == "rebuttal_coder" and re.fullmatch(
            r"model/round-[0-9]{3}/reconcile/task-[1-9][0-9]*/attempt-[0-2]/code/[0-3]", key)
            and inputs.get("task") and inputs.get("verified_inputs") and inputs.get("scope")
            and isinstance(inputs.get("files"), dict) and set(previous) <= {"reason"}
            and all(isinstance(value, str) for value in previous.values())
            and "manuscript" not in inputs and "archive_notes" not in inputs):
        # A later task may already be compact at its first slot.
        return "functions"
    if (role == "rebuttal_coder" and re.fullmatch(
            r"model/round-[0-9]{3}/reconcile/task-[1-9][0-9]*/attempt-[0-2]/code/[1-3]", key)
            and inputs.get("task") and inputs.get("verified_inputs") and inputs.get("scope")
            and isinstance(inputs.get("files"), dict) and set(previous) <= {"reason"}
            and all(isinstance(value, str) for value in previous.values())
            and "manuscript" in inputs and "archive_notes" in inputs):
        # No executed program to edit. Forfeit this slot, preserving the exact task and operands.
        return "compact"
    if role == "rebuttal_coder" and re.fullmatch(
            r"model/round-[0-9]{3}/task-[1-9][0-9]*/attempt-[0-2]/code/[0-3]", key):
        code = previous.get("code")
        execution = previous.get("execution", {})
        if ("/attempt-0/" not in key and isinstance(code, str) and code and isinstance(execution, dict)
                and execution.get("source") == digest(code.encode())
                and (execution.get("ok") is False or previous.get("critique"))):
            if key.endswith("/3"):
                return "edits"
            if inputs.get("task") and isinstance(inputs.get("files"), dict):
                return "edits_next"
        if not key.endswith("/3") or not inputs.get("task"):
            return None
    elif role == "full_set_engineer" and re.fullmatch(
            r"model/round-[0-9]{3}/method/refinement-[0-9]+/comparison-[0-2]/code/[0-3]", key):
        # Existing method recovery can forfeit a slot early only with a verified incumbent.
        return "edits" if inputs.get("incumbent_source") else None
    elif not (role == "full_set_engineer" and inputs.get("plan") and "incumbent_source" not in inputs
              and re.fullmatch(r"model/round-[0-9]{3}/method/comparison-[0-2]/code/3", key)):
        return None
    # No parent exists on initial generation or following a material request.
    # Never treat an invalid execution or an unmatched source as a blank slate.
    if (set(previous) <= {"reason", "archive_update"} and isinstance(inputs.get("files"), dict)
            and all(isinstance(value, str) for value in previous.values())):
        return "generate"
    return None


def discarded_rewrite(row, request, result, config, *, include_optional=True):
    action = _next_program(row, request)
    return (bool(action) and (include_optional or action not in ("split_next", "edits_next"))
            and row["seconds"] >= config["model_seconds"]
            and result == dict(retry=False, usage=None, reason_sha256=digest(
                b"Codex invocation timed out. Response discarded.")))


def _network_rewrite(row, request, result, diagnostic):
    action = _next_program(row, request)
    final = row["key"].endswith("/3")
    if not (action and (final or action in ("functions", "operand_edits") and result.get("retry") is False)
            and _valid_diagnostic(diagnostic)
            and diagnostic["diagnostic_categories"] == ["network"]
            and diagnostic["event_error_codes"] == []):
        return False
    detail = json.dumps(diagnostic, sort_keys=True)
    return any(result == dict(retry=retry, usage=None, reason_sha256=digest((prefix + detail).encode()))
               for retry, prefix in ((True, "Codex exited with status 1; response discarded; "),
                                     (True, "Codex reported a failed turn; "),
                                     (False, "Codex exited with status 1; response discarded; ")))


def can_split(store, row, request):
    if _next_program(row, request) != "split_next":
        return False
    # A later file request can hide a previous execution in the prompt. Check the ledger too.
    task = row["key"].removeprefix("model/").rsplit("/attempt-", 1)[0]
    return (digest(canonical(request)) == row["request_hash"]
            and not store.db.execute(
                "SELECT 1 FROM live_operations WHERE rowid <= (SELECT rowid FROM live_operations WHERE key=?) "
                "AND (key GLOB ? OR key GLOB ?) LIMIT 1",
                (row["key"], f"experiment/{task}/*", f"model/{task}/*/functions/*")).fetchone())


def can_edit(store, row, request):
    """Allow early line edits only against the immediately preceding task execution."""
    if _next_program(row, request) != "edits_next" or digest(canonical(request)) != row["request_hash"]:
        return False
    task, slot = row["key"].removeprefix("model/").rsplit("/attempt-", 1)
    prior = f"experiment/{task}/attempt-{int(slot[0]) - 1}"
    receipt = store.db.execute(
        "SELECT key, result_ref FROM live_operations WHERE kind='experiment' AND key GLOB ? "
        "AND rowid < (SELECT rowid FROM live_operations WHERE key=?) ORDER BY rowid DESC LIMIT 1",
        (f"experiment/{task}/*", row["key"])).fetchone()
    if not receipt or receipt["key"] != prior:
        return False
    parent = store.json(store.get("request/" + prior))
    inputs = request["inputs"]
    previous = inputs["previous"]
    return (parent["task"] == inputs["task"] and parent["code"] == previous["code"]
            and store.json(receipt["result_ref"])["source"] == previous["execution"]["source"])


def _action(store, row, request):
    action = _next_program(row, request)
    if action == "edits_next" and not can_edit(store, row, request):
        raise IntegrityError("Line edits require the previous execution of the same task and source")
    if action == "split_next" and not can_split(store, row, request):
        raise IntegrityError("Split delivery requires an unexecuted task and the frozen request")
    if action == "assemble":
        prefix = row["key"].rsplit("/", 1)[0]
        attempts = store.db.execute(
            "SELECT key, status, request_hash FROM live_operations WHERE key GLOB ? ORDER BY rowid",
            (prefix + "/*",)).fetchall()
        if ([tuple(r) for r in attempts] != [(f"{prefix}/{i}", "failed", row["request_hash"]) for i in range(4)]
                or digest(canonical(request)) != row["request_hash"]):
            raise IntegrityError("Function assembly requires four failed dispatches of the same program request")
    return action


def _unexecuted(store, row, request):
    action = _next_program(row, request)
    if action in ("split_next", "edits_next"):
        if store.db.execute("SELECT key FROM live_operations ORDER BY rowid DESC LIMIT 1").fetchone()[0] != row["key"]:
            raise IntegrityError("Cannot reopen a used implementation slot")
        return
    if action not in ("assemble", "operand_edits"):
        return
    slot = row["key"].removeprefix("model/").rsplit("/code/", 1)[0]
    if store.db.execute("SELECT 1 FROM live_operations WHERE key=? OR key GLOB ? OR key GLOB ? LIMIT 1",
                        ("experiment/" + slot, "model/" + slot + "/functions/*", "model/" + slot + "/edits/*")).fetchone():
        raise IntegrityError("Cannot reopen a used implementation slot")


def confirm_network_discard(store, rows, path):
    diagnostic = _read_diagnostic(rows, path)
    row = rows[-1]
    request = store.json(store.get("request/" + row["key"]))
    if not _network_rewrite(row, request, store.json(row["result_ref"]), diagnostic):
        raise IntegrityError("Expected an exhausted rewrite with an exact network failure receipt")
    _unexecuted(store, row, request)
    store.cache("revision/discarded-rewrite/" + row["key"], row,
                {"terminated": True, "next": _action(store, row, request), "network": diagnostic})


def confirm_discard(store, rows, operation, config):
    if not rows or rows[-1]["key"] != operation:
        raise IntegrityError("Expected the last failed rewrite")
    row = rows[-1]
    request = store.json(store.get("request/" + operation))
    if not discarded_rewrite(row, request, store.json(row["result_ref"]), config):
        raise IntegrityError("No eligible discarded program with a remaining design attempt")
    _unexecuted(store, row, request)
    store.cache("revision/discarded-rewrite/" + operation, row,
                {"terminated": True, "next": _action(store, row, request)})


def discard_action(store, row, request, result, config):
    marker = store.cached("revision/discarded-rewrite/" + row["key"], row)
    if marker is None:
        return None
    expected = {"terminated": True, "next": _action(store, row, request)}
    if marker == expected and discarded_rewrite(row, request, result, config):
        return expected["next"]
    if (isinstance(marker, dict) and marker == dict(expected, network=marker.get("network"))
            and _network_rewrite(row, request, result, marker["network"])):
        return expected["next"]
    raise IntegrityError("Invalid program recovery marker")


def _interruption(row, result, diagnostic):
    """The receipt proves discard only. The operator attests they stopped the child."""
    if (row["kind"] != "model" or row["status"] != "failed"
            or row["key"].split("/")[-1] not in ("0", "1", "2")
            or not _valid_diagnostic(diagnostic)
            or diagnostic["diagnostic_categories"] not in (["unknown"], ["network"])
            or diagnostic["event_error_codes"] != []):
        raise IntegrityError("Expected a discarded interrupted turn with attempts remaining")
    text = "Codex exited with status 1; response discarded; " + json.dumps(diagnostic, sort_keys=True)
    if result != dict(retry=False, usage=None, reason_sha256=digest(text.encode())):
        raise IntegrityError("Interruption receipt does not match the failed call")


def confirm_interruption(store, rows, path):
    diagnostic = _read_diagnostic(rows, path)
    last = rows[-1]
    _interruption(last, store.json(last["result_ref"]), diagnostic)
    store.cache("revision/operator-stopped/" + last["key"], last, diagnostic)


def confirmed_interruption(store, row, result):
    diagnostic = store.cached("revision/operator-stopped/" + row["key"], row)
    if diagnostic is None:
        return False
    _interruption(row, result, diagnostic)
    return True


def network_diagnostic(message):
    for prefix in ("Codex reported a failed turn; ", "Codex exited with status 1; response discarded; "):
        if message.startswith(prefix):
            try:
                record = strict_json_loads(message[len(prefix):])
                if (_valid_diagnostic(record) and record["diagnostic_categories"] == ["network"]
                        and record["event_error_codes"] == [] and message == prefix + json.dumps(record, sort_keys=True)):
                    return record
            except (ValueError, TypeError):
                return None
    return None


def recover_network(store, operation, diagnostic):
    row = dict(store.db.execute("SELECT * FROM live_operations ORDER BY rowid DESC LIMIT 1").fetchone())
    if row["key"] != operation or row["status"] != "failed":
        raise IntegrityError("Unconfirmed program termination")
    request = store.json(store.get("request/" + operation))
    if not _network_rewrite(row, request, store.json(row["result_ref"]), diagnostic):
        return None
    _unexecuted(store, row, request)
    action = _action(store, row, request)
    store.cache("revision/discarded-rewrite/" + operation, row,
                {"terminated": True, "next": action, "network": diagnostic})
    return action
