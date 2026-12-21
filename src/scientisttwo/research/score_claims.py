"""Attach numerical claims to the existing final alignment review, never a draft gate."""

import math
import re
from typing import Literal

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


class OtherLocations(Record):
    kind: Literal["protocol", "identifier", "external", "derived", "layout", "count"]
    reason: str = Field(min_length=1, description="Why these occurrences are not direct local scores")
    positions: list[int] = Field(min_length=1)
    observation_ids: list[str] = Field(
        description="For a local derived statistic, all input observations to replay. Otherwise empty."
    )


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


def subjects(alignment):
    identifiers = {group["observation_id"] for group in alignment.get("score_claims", [])}
    for item in alignment.get("other_numbers", []):
        identifiers.update(item["observation_ids"])
    return identifiers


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

    if not alignment["score_claims"]:
        raise IntegrityError("No local score identified in the reviewed source")
    for group in alignment["other_numbers"]:
        inputs = group["observation_ids"]
        if (group["kind"] == "derived") != bool(inputs) or not group["reason"].strip():
            raise IntegrityError("Missing or misplaced evidence for a non-score occurrence")
        if any(name not in integrity["observed"] for name in inputs):
            raise IntegrityError("Unknown input to a derived measurement")
        for i in group["positions"]:
            assign(i, {"kind": group["kind"], "reason": group["reason"], "observation_ids": inputs})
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
    if integrity.get("candidate_id") and integrity["candidate_id"] not in subjects(alignment):
        raise IntegrityError("No local score tied to the selected method")
    if len(assigned) != len(spans):
        raise IntegrityError("Unclassified number in reviewed manuscript")
    return [assigned[i] for i in range(len(spans))]


def review_error(store, review):
    """Check the retained alignment evidence before spending any replay slots."""
    ledger = store.json(review["ledger_ref"])
    measurements = {k: {"check_ref": None} for k, entry in ledger["entries"].items()
                    if entry["kind"] == "measured" and entry["observation_id"] in review["observed"]}
    try:
        bind(store, review, measurements)
    except IntegrityError as exc:
        return str(exc)
    return None
