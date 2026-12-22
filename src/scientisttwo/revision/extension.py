"""One additive archive transition after an explicitly discarded, unfinished coder turn."""
from copy import copy
import json
import re

from ..store import IntegrityError, canonical, digest
from .dispatch import _read_diagnostic, _valid_diagnostic
from .project import inventory, public_text

MARKER = "revision/materials-extension"


class ArchiveTransition(RuntimeError):
    """The failed program slot is consumed, not retried with different evidence."""


def _record(store, rows, diagnostic, files):
    row = rows[-1]
    match = re.fullmatch(r"model/(round-\d{3})/task-[1-3]/attempt-[0-2]/code/[0-3]", row["key"])
    if not (match and row["kind"] == "model" and row["status"] == "failed"
            and _valid_diagnostic(diagnostic) and diagnostic["diagnostic_categories"] == ["network"]
            and diagnostic["event_error_codes"] == []):
        raise IntegrityError("Expected an explicitly discarded network failure with another program slot")
    message = "Codex exited with status 1; response discarded; " + json.dumps(diagnostic, sort_keys=True)
    request = store.json(store.get("request/" + row["key"]))
    if (request["role"] != "rebuttal_coder" or store.json(row["result_ref"]) != dict(
            retry=False, usage=None, reason_sha256=digest(message.encode()))):
        raise IntegrityError("Discarded coder receipt does not match")
    return dict(operation=row["key"], round=match[1], diagnostic=diagnostic, count=len(rows),
                prefix=digest(canonical(rows)), materials=digest(canonical(files)))


def expanded(inputs):
    """Mount a separately frozen superset. Old inputs and the original manifest stay untouched."""
    new = copy(inputs)
    new.data = inputs.root / "extended-materials"
    new.files = inventory(new.data)
    if not inputs.files.items() < new.files.items() or "SUPPLEMENT.md" not in new.files.keys() - inputs.files.keys():
        raise IntegrityError("Require all original materials unchanged and a new SUPPLEMENT.md")
    new.catalog = sorted(set(inputs.catalog) | {p for p in new.files if p.endswith((".md", ".txt", ".py", ".csv", ".json", ".R"))})
    if sum(map(len, new.files)) > 160000 or (new.data / "SUPPLEMENT.md").stat().st_size > 12000:
        raise IntegrityError("Too many paths or supplement description too long")
    new.supplement = public_text((new.data / "SUPPLEMENT.md").read_text()).strip()
    if not new.supplement:
        raise IntegrityError("Describe the additional observations and their provenance")
    return new


def authorize_extension(store, inputs, rows, receipt):
    if store.get(MARKER) or store.get("revision/result"):
        raise IntegrityError("Archive already extended or run finalized")
    diagnostic = _read_diagnostic(rows, receipt)
    record = _record(store, rows, diagnostic, expanded(inputs).files)
    store.set(MARKER, store.put_json(record))


def verify_extension(store, inputs, rows):
    ref = store.get(MARKER)
    if not ref:
        return None
    record = store.json(ref)
    count = record["count"]
    if (type(count) is not int or not 0 < count <= len(rows)
            or record != _record(store, rows[:count], record["diagnostic"], expanded(inputs).files)):
        raise IntegrityError("Extended archive or its history changed")
    return record


def activate(inputs, worker, record):
    new = expanded(inputs)
    if digest(canonical(new.files)) != record["materials"]:
        raise IntegrityError("Extended archive changed")
    updated = copy(worker)
    updated.inputs = new
    return new, updated
