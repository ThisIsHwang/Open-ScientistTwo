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


class DiscardedProgram(RuntimeError):
    """An exhausted full rewrite has no source. The next design slot can edit its parent."""


def _repairable_rewrite(row, request):
    if not (re.fullmatch(r"model/round-[0-9]{3}/task-[1-3]/attempt-[12]/code/3", row["key"])
            and row["kind"] == "model" and row["status"] == "failed"
            and request["role"] == "rebuttal_coder"):
        return False
    previous = request["inputs"].get("previous", {})
    code = previous.get("code")
    execution = previous.get("execution", {})
    return bool(code and execution.get("source") == digest(code.encode())
                and (execution.get("ok") is False or previous.get("critique")))


def discarded_rewrite(row, request, result, config):
    method = (re.fullmatch(r"model/round-\d{3}/method/refinement-\d+/comparison-[0-2]/code/[0-3]", row["key"])
              and row["kind"] == "model" and row["status"] == "failed"
              and request["role"] == "full_set_engineer" and bool(request["inputs"].get("incumbent_source")))
    return ((method or _repairable_rewrite(row, request)) and row["seconds"] >= config["model_seconds"]
            and result == dict(retry=False, usage=None, reason_sha256=digest(
                b"Codex invocation timed out. Response discarded.")))


def _network_rewrite(row, request, result, diagnostic):
    if not (_repairable_rewrite(row, request) and _valid_diagnostic(diagnostic)
            and diagnostic["diagnostic_categories"] == ["network"]
            and diagnostic["event_error_codes"] == []):
        return False
    message = "Codex reported a failed turn; " + json.dumps(diagnostic, sort_keys=True)
    return result == dict(retry=True, usage=None, reason_sha256=digest(message.encode()))


def confirm_network_discard(store, rows, path):
    diagnostic = _read_diagnostic(rows, path)
    row = rows[-1]
    request = store.json(store.get("request/" + row["key"]))
    if not _network_rewrite(row, request, store.json(row["result_ref"]), diagnostic):
        raise IntegrityError("Expected an exhausted rewrite with an exact network failure receipt")
    store.cache("revision/discarded-rewrite/" + row["key"], row,
                {"terminated": True, "next": "edits", "network": diagnostic})


def confirm_discard(store, rows, operation, config):
    if not rows or rows[-1]["key"] != operation:
        raise IntegrityError("Expected the last failed rewrite")
    row = rows[-1]
    request = store.json(store.get("request/" + operation))
    if not discarded_rewrite(row, request, store.json(row["result_ref"]), config):
        raise IntegrityError("No eligible discarded program with a remaining design attempt")
    store.cache("revision/discarded-rewrite/" + operation, row, {"terminated": True, "next": "edits"})


def is_discarded(store, row, request, result, config):
    marker = store.cached("revision/discarded-rewrite/" + row["key"], row)
    if marker is None:
        return False
    expected = {"terminated": True, "next": "edits"}
    if marker == expected and discarded_rewrite(row, request, result, config):
        return True
    if (isinstance(marker, dict) and marker == dict(expected, network=marker.get("network"))
            and _network_rewrite(row, request, result, marker["network"])):
        return True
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
