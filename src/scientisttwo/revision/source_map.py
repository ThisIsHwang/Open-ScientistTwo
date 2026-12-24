"""Author-time occurrence bindings, stored separately from the submitted TeX."""
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re

from pydantic import Field, StrictInt

from ..models import Record
from ..store import IntegrityError, canonical, digest
from .numeric import Audit, Link, Context, _number, discrepancies, grouped_literals
from .stages import Revision, Edit, apply_edits

CONTEXT = {"protocol", "notation", "citation", "identifier", "layout", "external"}
SCALE = {"i": "identity", "p": "percent", "f": "fraction"}
CODES = {v: k for k, v in SCALE.items()}
ARTIFACT = re.compile(
    r"(?<![\w.])(?:[a-zA-Z_.][\w.-]*/){2,}[\w.-]*|"
    r"(?<![\w.])[a-zA-Z][a-zA-Z0-9_.-]{2,}/(?=$|[\s,;}\])])|"
    r"(?<![\w.])[\w.-]+\.(?:csv|tsv|jsonl?|ndjson|parquet|pkl|np[yz]|xlsx|sqlite|log|py|sh|ya?ml|tex)\b|"
    r"(?:round-\d{3}/|/results/|/checks/|(?:^|\s)(?:/src/|/work/|~/|\.\.?/))", re.I)


def leaks(tex):
    """Local file locators belong in supporting records. Keep public URLs and citations."""
    result = []
    for i, line in enumerate(tex.splitlines(), 1):
        if r"\begin{thebibliography}" in line or r"\end{document}" in line:
            break
        line = re.sub(r"(?:https?://|doi:|10\.\d{4,9}/)[^\s}]+", "", line, flags=re.I)
        line = re.sub(r"\\(?:cite\w*|ref|label|includegraphics|bibliography)(?:\[[^]]*\])?\{[^}]*\}", "", line)
        if ARTIFACT.search(line.replace(r"\_", "_")):
            result.append(i)
    return result


class Patch(Record):
    line: StrictInt
    text: str | None = Field(description="Complete replacement for one line. Null changes bindings only.")
    refs: list[str] = Field(description="One ordered source selector per token, including repeated values.")


class Draft(Record):
    changes: list[Patch]
    evidence_used: list[str]
    rationale: str
    confirm_retained: bool


def inventory(evidence):
    records = [v for v in evidence if v["valid"] and not v.get("superseded")]
    if not records or len({x["id"] for x in records}) != len(records):
        raise IntegrityError("Expected uniquely identified verified evidence")
    for item in records:
        if not item.get("source") or not item.get("measured"):
            raise IntegrityError("Missing measured output or execution digest")
    return records


def seed(tex, records, previous=None):
    """Hints from the exact rejected document only. Never look up sources by value."""
    references = {v["id"]: n for n, v in enumerate(records, 1)}
    hints = defaultdict(list)
    if previous:
        if previous["binding"]["manuscript"] != digest(tex.encode()):
            raise IntegrityError("Stale draft source hints")
        for link in previous.get("audit", {}).get("links", []):
            if link["evidence_id"] in references:
                selector = CODES[link["scale"]] + str(references[link["evidence_id"]]) + link["pointer"]
                hints[link["line"], link["literal"]].append(selector)
    result = {}
    bibliography = False
    for i, line in enumerate(tex.splitlines(), 1):
        bibliography |= r"\begin{thebibliography}" in line
        tokens = grouped_literals(line)
        if not tokens:
            continue
        row = []
        for literal in tokens:
            choices = hints[i, literal]
            # Duplicate values in different columns cannot be disambiguated by multiset coverage.
            if len(choices) == tokens.count(literal) and len(set(choices)) == 1:
                row.append(choices[0])
            else:
                row.append("citation" if bibliography else "?")
        result[i] = row
    return result


def update(tex, refs, draft, records, *, correction):
    if not draft.confirm_retained:
        raise ValueError("Explicitly verify all retained selectors")
    if set(draft.evidence_used) != {v["id"] for v in records}:
        raise ValueError("List every validated evidence ID exactly")
    lines = tex.splitlines()
    out, touched, edits = dict(refs), set(), []
    for change in draft.changes:
        i = change.line
        if i in touched or not 1 <= i <= len(lines):
            raise ValueError(f"Repeated or invalid line {i}")
        touched.add(i)
        prior = out.get(i, [])
        if change.text is not None and change.text != lines[i-1]:
            if len(change.text.splitlines()) > 1 or "\n" in change.text or "\r" in change.text:
                raise ValueError(f"Use a single physical line at {i}")
            edits.append(Edit(start_line=i, end_line=i, replacement=change.text or " "))
            if grouped_literals(change.text) != grouped_literals(lines[i-1]):
                prior = []
        out[i] = [(prior[j] if j < len(prior) else "?") if v == "=" else v
                  for j, v in enumerate(change.refs)]
    if edits:
        tex = apply_edits(tex, Revision(edits=edits, evidence_used=draft.evidence_used,
                          response_to_review=draft.rationale), records, correction=correction)
    return tex, {i: v for i, v in out.items() if v}


def rebase(before, after, refs):
    """Carry bindings over a protected prose fit only with identical token order."""
    old = [(x, ref) for i, line in enumerate(before.splitlines(), 1)
           for x, ref in zip(grouped_literals(line), refs.get(i, []), strict=True)]
    new = [(i, x) for i, line in enumerate(after.splitlines(), 1) for x in grouped_literals(line)]
    if [x for x, _ in old] != [x for _, x in new]:
        raise ValueError("Typesetting changed a numeric token")
    moved = defaultdict(list)
    for (i, _), (_, ref) in zip(new, old, strict=True):
        moved[i].append(ref)
    return dict(moved)


def bind(tex, refs, records, *, supplement=False):
    """Resolve each selector before compilation. No automatic nearest-value matching."""
    errors = [f"Line {i}: remove internal artifact locator" for i in leaks(tex)]
    measured = {v["id"]: v["measured"] for v in records}
    numbers, links, context, positions = {}, [], [], []
    for i, text in enumerate(tex.splitlines(), 1):
        tokens = grouped_literals(text)
        row = refs.get(i, [])
        if len(tokens) != len(row):
            errors.append(f"Line {i}: need {len(tokens)} selectors for {tokens}, got {len(row)}")
            continue
        if tokens:
            numbers[i] = text
        for j, (literal, ref) in enumerate(zip(tokens, row, strict=True), 1):
            pos = dict(line=i, ordinal=j, literal=literal, selector=ref)
            if ref in CONTEXT:
                context.append(Context(line=i, literals=[literal], explanation=ref))
                positions.append(dict(pos, kind="context"))
                continue
            try:
                m = re.fullmatch(r"([ipf])([1-9][0-9]{0,5})(/.+)", ref)
                if not m or re.search(r"~(?![01])", m[3]):
                    raise ValueError
                item = records[int(m[2])-1]
                value = _number(item["measured"], m[3])
                scale = SCALE[m[1]]
                shown = Decimal(literal)
                if abs(shown.adjusted()) > 400 or abs(shown.as_tuple().exponent) > 400:
                    raise ValueError
                actual = value * {"i": Decimal(1), "p": Decimal(100), "f": Decimal(".01")}[m[1]]
                if abs(actual - shown) > Decimal("0.5").scaleb(shown.as_tuple().exponent) or (
                        shown and actual.is_signed() != shown.is_signed()):
                    errors.append(f"Line {i} occurrence {j}: {literal} inconsistent with {ref} ({actual})")
                    continue
                link = Link(line=i, literal=literal, evidence_id=item["id"], pointer=m[3], scale=scale)
                links.append(link)
                positions.append(dict(pos, kind="measurement", evidence_id=item["id"], pointer=m[3],
                                      scale=scale, recorded=str(value), program=item["source"]))
            except (KeyError, IndexError, ValueError, InvalidOperation, OverflowError):
                errors.append(f"Line {i} occurrence {j}: invalid reference {ref!r} for {literal}")
    if set(refs) - set(range(1, len(tex.splitlines()) + 1)):
        errors.append("Reference outside manuscript")
    if not links and not supplement:
        errors.append("No empirical measurements bound")
    proof = Audit(links=links, context_only=context, issues=[])
    if not errors:
        errors.extend(discrepancies(numbers, measured, proof, tokenize=grouped_literals))
        from .prior import require_links
        if not supplement:
            errors.extend(require_links(records, proof))
    return dict(manuscript=digest(tex.encode()), evidence=digest(canonical(records)), positions=positions,
                errors=errors, verified=not errors), proof
