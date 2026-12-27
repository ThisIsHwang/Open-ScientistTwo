"""Explicit, receipt-bound continuation of the legacy single-edit audit."""
import re

from ..store import IntegrityError, canonical, digest, file_digest


def marker(key):
    return "revision/" + key + "-continuation"


def _binding(store, key, count, prefix, old, limit):
    return dict(prior=store.get("revision/" + key), input=store.get("revision/input"),
                deadline=store.get("live_deadline"), operations=count, prefix=prefix,
                original_threshold=old, token_stop_threshold=limit)


def _valid_limit(old, limit):
    # Historical limits may be inherited exactly, never extended outside the current policy.
    if limit is None or old is None:
        return limit is None and old is None
    return type(limit) is int and (old == limit or old <= limit <= 60_000_000)


def authorize(store, key, rows, config, limit):
    """The caller must have replayed the terminal peer schedule and old audit offline."""
    prior = store.get("revision/" + key)
    if not prior or store.get(marker(key)):
        raise IntegrityError("Expected a legacy audit without an active continuation")
    report = store.json(prior)
    if (report["result_stands"] or "correction_history" in report
            or not (report.get("correction") or {}).get("applied")
            or len(report["coe_report_refs"]) != 2 or not rows
            or rows[-1]["status"] != "success"
            or not rows[-1]["key"].startswith("model/" + key + "/corrected/alignment/")):
        raise IntegrityError("Expected an exhausted single-edit audit ending in an alignment verdict")
    old = config.token_stop_threshold
    if limit is None:
        limit = old
    if not _valid_limit(old, limit):
        raise IntegrityError("Invalid explicit correction token threshold")
    binding = _binding(store, key, len(rows), digest(canonical(rows)), old, limit)
    store.set(marker(key), store.put_json(binding))


def validate(store, key, rows, config):
    ref = store.get(marker(key))
    if not ref:
        return None
    entry = store.json(ref)
    n, limit = entry["operations"], entry["token_stop_threshold"]
    if (type(n) is not int or not 0 < n <= len(rows)
            or not _valid_limit(config.token_stop_threshold, limit)
            or not store.get("revision/" + key)
            or entry != _binding(store, key, n, digest(canonical(rows[:n])), config.token_stop_threshold, limit)):
        raise IntegrityError("Audit continuation boundary changed")
    return entry


def verify_files(store, key, report, round_number):
    """Locate the last successfully reviewed correction even after a later failed build."""
    history = report.get("correction_history")
    if history is None:
        label = "corrected" if (report.get("correction") or {}).get("applied") else None
    else:
        applied = [row for row in history if row.get("applied")]
        if [r["report"] for r in applied] != report["coe_report_refs"][1:]:
            raise IntegrityError("Audit history differs from the verified reports")
        label = applied[-1]["files"] if applied else None
        if applied and not re.fullmatch(r"corrected(?:-[1-9][0-9]*)?", label or ""):
            raise IntegrityError("Invalid correction file name")
    folder = store.root / key if label else store.root / f"round-{round_number:03d}"
    from .bibliography import assets
    if history:
        for row in applied:
            name = row["files"]
            if not re.fullmatch(r"corrected(?:-[1-9][0-9]*)?", name):
                raise IntegrityError("Invalid correction file name")
            assets(folder, name, store.json(row["report"])["binding"])
        if applied and report["audited"] != store.json(applied[-1]["report"])["binding"]:
            raise IntegrityError("Last reviewed correction changed")
    for ext in ("tex", "pdf"):
        artifact = folder / ((label or "manuscript") + "." + ext)
        if folder.is_symlink() or artifact.is_symlink() or file_digest(artifact) != report["audited"][ext]:
            raise IntegrityError("Audited artifact changed")


def enough_for_review(ledger, key, index):
    """Use the last complete cycle to avoid spending the remainder on an unauditable draft."""
    rows = ledger.budget.summary()
    edit = key if index == 2 else f"{key}/edit-{index - 1}"
    previous = key + ("/corrected" if index == 2 else f"/corrected-{index - 1}")
    current = f"model/{key}/edit-{index}/writer/"
    if any(row["key"].startswith(current) for row in rows):
        return True
    prefixes = tuple("model/" + p + "/" for p in (edit + "/writer", previous + "/references",
                                                  previous + "/alignment"))
    charges = [r["tokens"] for r in rows if r["key"].startswith(prefixes)]
    from .open_budget import live
    if live(ledger.budget):
        return True
    policy = ledger.budget.config
    calls = sum(r["kind"] == "model" for r in rows)
    return (calls + 3 <= policy.max_calls
            and (policy.token_stop_threshold is None or
                 sum(r["tokens"] or 0 for r in rows) + sum(charges) <= policy.token_stop_threshold))
