"""Compare workload measurements without deleting operational records from either receipt."""
import math
import re

from ..store import canonical, digest


def enabled(ledger):
    versions = ledger.store.get("revision/versions", [])
    return bool(versions and "revision/workload_records.py" in ledger.store.json(versions[0]))


def diagnostic(key):
    return re.fullmatch(
        r"(?:[a-z0-9_]+_(?:seconds|milliseconds)|peak_(?:rss|resident|memory)_(?:bytes|[kmg]i?b))",
        key, re.I) is not None


def scientific_hash(output, fields):
    """Keep fields in the raw log. Mask only approved scalar values for equality."""
    if not fields:
        return digest(canonical(output))
    log = output.get("execution")
    if not isinstance(log, dict) or len(fields) != len(set(fields)):
        return None
    mask = {}
    for key in fields:
        value = log.get(key)
        if (not diagnostic(key) or type(value) not in (int, float) or value < 0
                or isinstance(value, float) and not math.isfinite(value)):
            return None
        mask[key] = None
    return digest(canonical(dict(output, execution=log | mask)))


def compare(expected, observed, fields):
    reference = scientific_hash(expected, fields)
    return reference is not None and reference == scientific_hash(observed, fields)


POLICY = (
    "Use the original task to distinguish required experimental time/resource constraints from "
    "incidental implementation safeguards. Never change a study-defined limit, timed endpoint or "
    "resource metric. A fallback permitted when resources run out is not itself a requirement to stop. "
    "Replace incidental guards that would silently skip planned work with full execution and explicit "
    "failure if the workload cannot be completed. Preserve actual timing and memory instrumentation "
    "and every raw output field. Never fabricate or hardcode diagnostics. The controller may compare "
    "listed incidental execution fields separately only if they are not scientific endpoints."
)
