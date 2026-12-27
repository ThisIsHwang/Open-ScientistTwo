"""Separate permission to describe a retained method from mechanism support (§3.4)."""

from ..store import IntegrityError


CLAIM_SCOPE = (
    "The retained method has no approved mechanism attribution. Report its measured "
    "performance, adverse and null results, the unresolved critique, and limitations. "
    "Distinguish development evidence from independent validation. Do not credit the "
    "gain to any individual mechanism or present the critique as approval."
)


def handoff(candidate_id, attribution_ref, reason, observations):
    return {"candidate_id": candidate_id, "attribution_ref": attribution_ref,
            "reason": reason, "scope": "descriptive_only", "control_ids": list(observations)}


def record(store, prefix, best, reason, controls):
    ref = store.get("paper/current_attribution")
    record = store.json(ref)
    judgment = record["judgment"]
    if (record["candidate_id"] != best["id"] or judgment["decision"] != "Refine"
            or judgment["supporting_control_ids"]
            or not (record["measured_controls"] or record.get("diagnostic_controls"))):
        raise IntegrityError("Descriptive drafting requires a measured, unresolved Refine decision")
    value = handoff(best["id"], ref, reason, (c.id for c in controls))
    key = "paper/descriptive/" + prefix
    if store.get(key) not in (None, value):
        raise IntegrityError("Descriptive draft handoff changed on replay")
    store.set(key, value)


def claim_scope(attribution):
    judgment = attribution.get("judgment", {})
    if judgment.get("decision") == "Refine" and not judgment.get("supporting_control_ids"):
        return CLAIM_SCOPE
    return None
