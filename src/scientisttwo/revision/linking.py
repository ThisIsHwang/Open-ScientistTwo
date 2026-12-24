"""Carry explicit proposals through edits, then verify bounded groups of source positions."""
from decimal import Decimal
from difflib import SequenceMatcher
import re

from ..store import canonical
from . import coverage


def remap(parent, amended, proposals, conflicts, *, explicit_ranges=False):
    """Anchor to unchanged runs of lines, allowing numeric edits only within a matched line."""
    def layout(tex, original=False):
        index, end, lines = {}, 0, []
        numbers = iter(enumerate(coverage.spans(tex)))
        item = next(numbers, None)
        for n, line in enumerate(tex.splitlines(keepends=True)):
            start = end
            end += len(line)
            positions, parts = [], []
            while item and item[1]["start"] < end:
                pos, span = item
                gap = tex[start:span["start"]]
                if (explicit_ranges and original and positions and gap == "-"
                        and re.fullmatch(r"-(?:[.]\d+)(?:\\%)?", span["literal"])
                        and tex[start - 1].isdigit()):
                    # The legacy parser consumed the second dash as a minus.
                    # Match only the explicit prose separator in a fresh correction.
                    gap = " to "
                parts.extend([gap, "\0"])
                start = span["end"]
                index[pos] = (n, len(positions))
                positions.append(pos)
                item = next(numbers, None)
            lines.append(("".join(parts) + tex[start:end], positions))
        return index, lines

    source, before = layout(parent, original=True)
    _, after = layout(amended)
    matcher = SequenceMatcher(None, [r[0] for r in before], [r[0] for r in after], autojunk=False)
    matched = {i + n: j + n for i, j, size in matcher.get_matching_blocks() for n in range(size)}
    numbers = coverage.spans(amended)

    def move(pos):
        if pos not in source or source[pos][0] not in matched:
            raise ValueError(f"Preserve the label, line and column structure of bound occurrence {pos}")
        row, col = source[pos]
        return after[matched[row]][1][col]

    moved = [dict(group, positions=[move(p) for p in group["positions"]]) for group in proposals]
    for error in conflicts:
        pos = move(error["position"])
        if not coverage.compare(numbers[pos]["literal"], Decimal(error["recorded"]),
                                error["field"], error["percent"]):
            raise ValueError(f"Displayed occurrence {error['position']} still conflicts with its source")
    return moved


def windows(tex, size=480):
    """Use global IDs. Include adjacent context without assigning it to two reviewers."""
    numbers = coverage.spans(tex)
    for first in range(0, len(numbers), size):
        last = min(first + size, len(numbers))
        start = max(0, numbers[first]["start"] - 1600)
        end = min(len(tex), numbers[last - 1]["end"] + 900)
        prefix = re.findall(r"\\(?:sub)*section\*?\{[^\n]*", tex[:start])
        parts = prefix[-2:] + ["\n"]
        for i in range(first, last):
            offset = numbers[i]["start"]
            parts.extend([tex[start:offset], f"⟦{i}⟧"])
            start = offset
        yield first, last, "".join(parts) + tex[start:end]


def assess(ledger, key, tex, payload, *, suggestions=None):
    groups = dict(score_claims=[], other_numbers=[], supported=True, corrections=[], reason="")
    reports = []
    for first, last, snippet in windows(tex):
        proposed = []
        for group in payload["proposed_bindings"]:
            subset = [i for i in group["positions"] if first <= i < last]
            if subset:
                proposed.append(dict(group, positions=subset))
        request = dict(payload, manuscript=snippet, proposed_bindings=proposed,
                       instruction=payload["instruction"] + (
                           f" Audit ONLY IDs {first} through {last - 1} inclusive in this excerpt. "
                           "Use global IDs as printed. No IDs for surrounding unmarked context. Check "
                           "columns, denominators, sign and units, including repeated statements. Only "
                           "bind results recovered from actual outputs. Counts of observed outcomes are "
                           "empirical. Do not recast an unsupported quantity as context or as derived. "
                           "Explain genuine coverage gaps in corrections. Distinguish archived observations "
                           "from recomputation. A checksum or design description alone cannot verify a score."))
        if suggestions is not None:
            hints = []
            for i in range(first, last):
                old = suggestions.get(str(i), {})
                name = old.get("name")
                if (old.get("kind") == "measured" and name in payload["artifacts"]
                        and payload["checks"][name]["reproduced"]):
                    hints.append([i, name, old["pointer"], old["field"], old["percent"]])
            request["instruction"] += (
                " Prior hints [ID,artifact,pointer,field,percent] are untrusted candidates only. "
                "Independently check each against fresh results and the claim, population, unit and "
                "table axes. Reject misattribution even if the displayed value happens to match.")
            if len(canonical(dict(request, prior_hints=hints))) <= 950_000:
                request["prior_hints"] = hints
        if len(canonical(request)) > 950_000:
            groups["supported"] = False
            groups["corrections"].append(f"Context exceeds bound at {first}..{last-1}")
            continue
        answer = ledger.ask(f"{key}/numbers-{first}", "paper_alignment",
                            request, coverage.Alignment).model_dump()
        reports.append(dict(first=first, end=last, report=ledger.store.put_json(answer)))
        groups["supported"] &= answer["supported"]
        groups["corrections"].extend(answer["corrections"])
        for field in ("score_claims", "other_numbers"):
            for group in answer[field]:
                if any(not first <= pos < last for pos in group["positions"]):
                    groups["supported"] = False
                    groups["corrections"].append(f"Position outside assigned range {first}..{last-1}")
                    continue
                groups[field].append(group)
    groups["reason"] = "See section reports for scope and missing evidence."
    groups["reports"] = reports
    return groups
