"""Resolve annotated filenames before any empirical comparison, retaining the original disposition."""
import re

from ..store import IntegrityError, canonical, digest


MARKER = "revision/path-resolution"
INVALID_PLAN = "The method, target or frozen inputs could not be established."


def resolve(files, catalog):
    fixed = []
    for value in files:
        if value in catalog:
            fixed.append(value)
            continue
        matches = [path for path in catalog if value.startswith(path + " ") and re.fullmatch(
            r"\s+(?:(?:is|remains) )?(?:unavailable|missing|not (?:available|found))\.?",
            value[len(path):], re.I)]
        if len(matches) != 1:
            raise IntegrityError("No unique frozen path for annotated file")
        fixed.append(matches[0])
    if fixed == files or len(set(fixed)) != len(fixed):
        raise IntegrityError("Expected an unambiguous annotated path")
    return fixed


def result_name(store):
    return "result-resolved" if store.get(MARKER) else "result"


def method_name(store, key):
    ref = store.get(MARKER)
    if ref and store.json(ref)["round"] == key:
        return "method-resolved"
    return "method"


def resolution(store, inputs):
    ref = store.get("revision/result")
    if not ref:
        raise IntegrityError("No previous terminal receipt")
    result = store.json(ref)
    key = f"round-{result['submission']['round']:03d}"
    if (result["outcome"] != "retained_incumbent" or not result.get("refinement")
            or store.get(key + "/method") != result["refinement"]
            or store.json(result["refinement"]) != dict(
                promoted=False, limits=INVALID_PLAN, verdict=store.get(key + "/verdict"), evidence=[])):
        raise IntegrityError("Not a pre-execution method plan failure")
    for path, record in [(store.root / "result.json", result),
                         (store.root / key / "method-checkpoint.json", store.json(result["refinement"])),
                         (store.root / key / "method-assessment.json",
                          dict(promoted=False, reason=INVALID_PLAN, evidence=[]))]:
        if path.is_symlink() or path.read_bytes() != canonical(record):
            raise IntegrityError("Original disposition changed")
    operation = f"model/{key}/method/plan/0"
    row = store.db.execute("SELECT * FROM live_operations WHERE key=?", (operation,)).fetchone()
    if not row or row["status"] != "success":
        raise IntegrityError("Missing original method plan")
    plan = store.json(row["result_ref"])["payload"]
    path = store.root / key / "method-plan.json"
    if path.is_symlink() or path.read_bytes() != canonical(plan):
        raise IntegrityError("Original method plan changed")
    files = resolve(plan["proposal"]["files"], inputs.files)
    return dict(round=key, prior=ref, plan=digest(canonical(plan)), files=files)


def authorize_resolution(store, inputs):
    if store.get(MARKER):
        raise IntegrityError("Annotated paths already resolved")
    marker = resolution(store, inputs)
    last = store.db.execute("SELECT key FROM live_operations ORDER BY rowid DESC LIMIT 1").fetchone()
    if last["key"] != f"model/{marker['round']}/method/plan/0":
        raise IntegrityError("Original plan is not the last operation")
    store.set(MARKER, store.put_json(marker))


def verify_resolution(store, inputs):
    marker = store.get(MARKER)
    if marker and store.json(marker) != resolution(store, inputs):
        raise IntegrityError("Resolution differs from the frozen plan")
