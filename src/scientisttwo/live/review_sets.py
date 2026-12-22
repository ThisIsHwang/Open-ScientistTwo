"""Route only explicitly negotiated rebuttal arms to additional frozen cells."""

import re

from ..store import IntegrityError, canonical, digest


def arm_keys(prefix, index, plan):
    suffix = "/review-set/" + plan.review_set if plan.review_set else ""
    if plan.execution_kind == "reviewer_experiment":
        return [f"{prefix}/{index}/experiment" + suffix]
    ids = [f"{prefix}/matched/{plan.seed_count}" + suffix]
    if plan.execution_kind == "paired_control":
        ids.append(f"{prefix}/{index}/control" + suffix)
    return ids


def selected_set(key, phase):
    if "/review-set/" not in key:
        return None
    match = re.fullmatch(
        r".+/rebuttal/[0-9]+/(?:matched/[0-9]+|[0-9]+/(?:experiment|control))/review-set/([A-Za-z0-9_-]{1,96})",
        key,
    )
    if not match or phase != "rebuttal":
        raise IntegrityError("Named evaluation requires a rebuttal arm")
    return match[1]


def evaluation_set(store, key, phase):
    if phase == "rebuttal" and key.startswith("paper-recheck/"):
        # Rechecks use the original observation digest, not a second user choice.
        ref = key.removeprefix("paper-recheck/")
        if not re.fullmatch("[0-9a-f]{64}", ref):
            raise IntegrityError("Invalid replay identifier")
        original = store.json(f"artifacts/{ref}.json")
        if digest(canonical(original)) != ref or original["phase"] != phase:
            raise IntegrityError("Recheck differs from its original observation")
        key = original["id"]
    return selected_set(key, phase)


def partition_name(phase, name):
    return "review-" + name if name else ("subset" if phase == "subset" else "full")
