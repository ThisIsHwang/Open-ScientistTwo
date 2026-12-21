"""Lossless transport for unchanged LaTeX within an initial draft.

Keep the Codex response in both original receipts. Only the parsed TeX
delivered to the upstream agent expands references into the supplied source.
"""

import re

from ...store import IntegrityError, digest
from .source_copy import copy_instruction, copy_plan, expand_copy


def _hash(text):
    return digest(text.encode("utf-8"))


def _manifest(plan):
    return {key: _hash(value) for key, value in plan.items()}


def offer(inputs):
    """Offer source references to a writer. A full literal answer remains valid."""
    role = inputs["upstream_role"]
    if inputs.get("paper_draft_enhancement") or role not in {
        "section_writing", "content_refinement", "format_revision"
    }:
        return False
    plan = copy_plan(role, inputs["prompt"])
    if not plan:
        return False
    inputs["source_copy"] = _manifest(plan)
    inputs["response_instruction"] += " " + copy_instruction(plan)
    return True


def decode(role, prompt, raw):
    """Preserve the worklog. Reconstruct only exact material in this request."""
    plan = copy_plan(role, prompt)
    if not plan:
        raise ValueError("No eligible manuscript source in this call")
    result = raw
    if re.search(r"@@KEEP", raw, re.I):
        prefix, opening, tail = raw.partition("```latex")
        if opening:
            latex, closing, suffix = tail.partition("```")
            if not closing or re.search(r"@@KEEP", prefix + suffix, re.I):
                raise ValueError("Misplaced section copy outside the LaTeX answer")
            result = prefix + opening + expand_copy(latex, plan) + closing + suffix
        else:
            result = expand_copy(raw, plan)
        if len(result) > 250_000:
            raise ValueError("Expanded response exceeds the controller limit")
    proof = {"source": _manifest(plan), "encoded_sha256": _hash(raw), "decoded_sha256": _hash(result)}
    return result, proof


def verify(sent, record, *, revision):
    """Recompute the decoded source digest from the committed request and raw answer."""
    try:
        role, raw = sent["upstream_role"], record["raw_response"]
        if revision or role not in {"section_writing", "format_revision", "content_refinement"}:
            raise ValueError("Unexpected copy role")
        _, proof = decode(role, sent["prompt"], raw)
        if proof != record["source_copy"] or proof["source"] != sent["source_copy"]:
            raise ValueError("Changed source binding")
    except (KeyError, ValueError, TypeError) as exc:
        raise IntegrityError("Manuscript source copy differs from the sealed call") from exc
