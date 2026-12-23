"""Revision audit v2. Preserve each occurrence and report all gaps alongside contradictions."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import re
from typing import Literal

from pydantic import Field

from ..research.paper import AlignmentFinding, Resolution
from ..research.score_claims import OtherLocations, ScoreLocations, occurrences
from .numeric import _number


class Context(OtherLocations):
    kind: Literal["protocol", "identifier", "external", "derived", "layout", "count", "arithmetic"]


class Measurement(ScoreLocations):
    field: Literal["aggregate", "aggregate_percent"] = Field(
        description="Use aggregate_percent only for metrics already stored as percentages. "
                    "Use aggregate with percent=true to multiply a recorded proportion by 100.")


class Alignment(AlignmentFinding):
    score_claims: list[Measurement]
    other_numbers: list[Context]


class Followup(Alignment):
    resolutions: list[Resolution]


def spans(tex):
    # Keep the same comment, layout and document masks as the original binder.
    # Mask grouping separators in place so offsets are still TeX character offsets.
    masked = re.sub(r"(?<=\d)(?:\{,\}|,)(?=\d{3}(?!\d))", lambda m: "0" * len(m[0]), tex)
    masked = re.sub(r"(?<=\d)--(?=\d)", "  ", masked)
    return [dict(s, literal=tex[s["start"]:s["end"]]) for s in occurrences(masked)]


def compare(literal, recorded, field, percent):
    suffix = literal.endswith(r"\%")
    if field == "aggregate_percent":
        if percent:
            raise ValueError("Double scaling")
    elif field != "aggregate" or (suffix and not percent):
        raise ValueError("Unspecified percentage unit")
    value = literal.removesuffix(r"\%").replace("{,}", "").replace(",", "")
    shown = Decimal(value)
    if not -300 <= shown.as_tuple().exponent <= 300:
        raise ValueError("Outside supported display precision")
    expected = recorded * (100 if percent else 1)
    return abs(shown - expected) <= Decimal("0.5").scaleb(shown.as_tuple().exponent)


def verify(store, tex, alignment, artifacts, checks, pinned=()):
    numbers = spans(tex)
    problems, conflicts, links = [], [], {}
    counts = Counter(i for group in alignment["other_numbers"] + alignment["score_claims"]
                     for i in group["positions"])
    for i, n in counts.items():
        if not 0 <= i < len(numbers) or n != 1:
            problems.append(dict(position=i, issue="invalid or duplicate position"))
    for group in alignment["other_numbers"]:
        ids = group["observation_ids"]
        if (not group["reason"].strip() or (group["kind"] == "derived") != bool(ids)
                or any(name not in artifacts for name in ids)):
            problems.append(dict(issue="invalid context evidence", positions=group["positions"]))
            continue
        for i in group["positions"]:
            if 0 <= i < len(numbers) and counts[i] == 1:
                links[i] = {**numbers[i], "kind": group["kind"], "reason": group["reason"],
                            "observations": ids}

    def measure(group, fixed):
        name, pointer = group["observation_id"], group["metric"]
        for i in group["positions"]:
            if not 0 <= i < len(numbers):
                problems.append(dict(position=i, issue="unknown position"))
                continue
            try:
                if not pointer.startswith("/results/") or not checks[name]["reproduced"]:
                    raise ValueError
                value = _number(artifacts[name]["output"], pointer)
                match = compare(numbers[i]["literal"], value, group["field"], group["percent"])
            except (KeyError, IndexError, InvalidOperation, ValueError, OverflowError):
                problems.append(dict(position=i, issue="missing measurement or invalid unit"))
                continue
            proof = dict(**numbers[i], kind="measured", name=name, pointer=pointer,
                         field=group["field"], percent=group["percent"], recorded=str(value),
                         receipt=checks[name]["replay"])
            if not match:
                conflicts.append(dict(position=i, **proof))
            if not fixed and counts[i] == 1:
                links[i] = proof
            if fixed and links.get(i) != proof:
                problems.append(dict(position=i, issue="independent binding not confirmed", binding=proof))

    for group in alignment["score_claims"]:
        measure(group, False)
    for group in pinned:
        measure(group, True)
    missing = sorted(set(range(len(numbers))) - links.keys())
    failed = [k for k, row in checks.items() if not row["reproduced"]]
    status = "pass"
    if missing or problems or not alignment["score_claims"]:
        status = "unverified"
    if failed or conflicts:
        status = "fail"
    report = dict(links={str(k): v for k, v in links.items()}, missing=missing, problems=problems,
                  conflicts=conflicts, failed=failed)
    return dict(status=status, total=len(numbers), linked=len(links), missing=len(missing),
                conflicts=len({x["position"] for x in conflicts}), problems=len(problems),
                failed=failed, examples=conflicts[:8], details=store.put_json(report))
