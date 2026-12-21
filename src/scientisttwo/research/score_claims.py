"""Attach numerical claims to the existing final alignment review, never a draft gate."""

import math
import re

from pydantic import Field

from ..integrations.paperorchestra.citations import _COMMENT
from ..integrations.paperorchestra.manuscript_binding import _body, _SYNTAX
from ..models import Record
from ..store import IntegrityError


class ScoreLocations(Record):
    observation_id: str
    metric: str
    field: str = Field(description="aggregate, seed:<zero-based per-seed index>, or row:<zero-based metric_rows index>")
    percent: bool = Field(description="True if the displayed value is 100 times the recorded metric")
    positions: list[int] = Field(min_length=1, description="All numeric occurrence IDs for this score and unit")


_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?(?:\\%)?(?!\w)")


def occurrences(latex):
    """Keep source offsets, repeated literals and numbers inside tables distinct."""
    start, end = _body(latex)
    body = _COMMENT.sub(lambda m: m[0] if m[0] in (r"\\", r"\%") else " " * len(m[0]), latex[start:end])
    body = _SYNTAX.sub(lambda m: " " * len(m[0]), body)
    return [{"start": start + m.start(), "end": start + m.end(), "literal": m[0]} for m in _NUMBER.finditer(body)]


def review_index(latex):
    """Give the current alignment reviewer short, deterministic source locators."""
    return [[i, latex[max(0, span["start"] - 24):span["start"]], span["literal"],
             latex[span["end"]:span["end"] + 16]] for i, span in enumerate(occurrences(latex))]


def _recorded(entry, original, field):
    if field == "aggregate":
        return entry["value"]
    kind, _, index = field.partition(":")
    if kind in {"row", "seed"} and re.fullmatch(r"\d{1,8}", index):
        try:
            if kind == "row":
                return original["metric_rows"][int(index)]["metrics"][entry["metric"]]
            return entry["per_seed"][int(index)]["value"]
        except (IndexError, KeyError):
            pass
    raise IntegrityError("Unrecorded manuscript score field " + field)


def _matches(literal, value, percent):
    if literal.endswith(r"\%") and not percent:
        return False
    literal = literal.removesuffix(r"\%").lower()
    mantissa, _, exponent = literal.partition("e")
    if len(exponent) > 4:
        return False
    precision = len(mantissa.partition(".")[2]) - int(exponent or 0)
    shown = float(literal)
    expected = value * (100 if percent else 1)
    return (math.isfinite(shown) and math.isfinite(expected)
            and abs(shown - expected) <= 0.5 * 10 ** max(-300, min(300, -precision)) + math.ulp(expected))


def bind(store, integrity, measurements):
    """Use the reviewed subject and unit. Never infer identity from equal values."""
    from .manuscript import _measurement_id

    alignment = integrity["alignment"]
    spans = occurrences(store.read(integrity["latex_ref"]).decode())
    assigned = {}
    ledger = store.json(integrity["ledger_ref"])

    def assign(i, proof):
        if type(i) is not int or i < 0 or i >= len(spans) or i in assigned:
            raise IntegrityError("Duplicate or invalid score occurrence")
        assigned[i] = {**spans[i], **proof}

    for i in alignment["other_numbers"]:
        assign(i, {"kind": "other"})
    for group in alignment["score_claims"]:
        subject = group["observation_id"]
        key = _measurement_id(subject, group["metric"])
        if key not in measurements:
            raise IntegrityError("No replay for manuscript score " + key)
        original = store.json(integrity["observed"][subject])
        value = _recorded(ledger["entries"][key], original, group["field"])
        for i in group["positions"]:
            assign(i, {"kind": "measured", "measurement_id": key, "field": group["field"],
                       "percent": group["percent"], "check_ref": measurements[key]["check_ref"]})
            if not _matches(spans[i]["literal"], value, group["percent"]):
                raise IntegrityError("Reported score differs from its observation " + subject)
    if len(assigned) != len(spans):
        raise IntegrityError("Unclassified number in reviewed manuscript")
    return [assigned[i] for i in range(len(spans))]
