"""A bounded prose-only fit pass for an otherwise compilable overlength revision."""
import re

from pydantic import Field

from ..models import Record
from ..store import IntegrityError, canonical, digest
from .ledger import publish
from .project import public_text


class Condensation(Record):
    line: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=6000)


class Fit(Record):
    alternatives: list[Condensation] = Field(min_length=1, max_length=48)


def overflow(problem, pages):
    match = re.fullmatch(r"Compiled (\d+) pages, require (\d+)\. Rebalance the text\.", problem)
    return bool(match and int(match[2]) == pages and int(match[1]) > pages)


def protected(line):
    # Preserve inline math, command arguments, numeric literals and TeX syntax in order.
    return re.findall(r"\$[^$]*\$|\\(?:[a-zA-Z]+|.)(?:\[[^\]]*\])?(?:\{[^{}]*\})*|"
                      r"[+-]?\d+(?:[.,]\d+)*|[{}%&#$^_~]", line)


def eligible(tex):
    result = {}
    body = False
    for i, line in enumerate(tex.splitlines(), 1):
        if r"\begin{document}" in line:
            body = True
        if any(x in line for x in (r"\begin{thebibliography}", r"\end{document}")):
            break
        if (body and len(line) >= 90 and line[0].isalpha() and "&" not in line
                and not re.search(r"\\(?:begin|end|title|caption|section|bibitem|label)|(?<!\\)%", line)):
            result[i] = line
    return result


def proposals(tex, plan):
    original = eligible(tex)
    accepted = {}
    for change in plan.alternatives:
        prior = original.get(change.line)
        replacement = change.text.strip()
        if (not prior or change.line in accepted or len(replacement.splitlines()) != 1
                or not replacement[0].isalpha() or "^^" in replacement
                or not len(prior) * 0.45 <= len(replacement) < len(prior)
                or protected(prior) != protected(replacement)):
            continue
        accepted[change.line] = public_text(replacement)
    return accepted


def fit(ledger, worker, folder, key, tex, parent, cfg, problem, evidence, compile_once, visible):
    plan = ledger.ask(key + "/page-fit", "draft_enhancer", dict(
        instruction=(
            "The last substantive revision compiled but overflowed. Supply up to 48 independent shorter "
            "versions of long prose lines, ranked by safe space savings. Aim for a total reduction of "
            "about 12% of body text by shortening 35-48 lines by 25-40% each. Use the same language. "
            "For each line give its original number and the entire shorter line without prefixes. "
            "Keep all findings, methods, limitations, definitions, adverse results and qualifications. "
            "Remove verbosity only. Every prefix of the list must read coherently. Each replacement "
            "must start with a letter and retain all numbers, inline math, TeX commands and citations "
            "verbatim and in order. Never change layout, introduce macros or remove references. "
            "Do not include editorial notes, scores or line numbers in replacement text."),
        problem=problem, guidelines=cfg.author_guidelines, source=digest(tex.encode()),
        evidence=digest(canonical(evidence)), eligible_lines=sorted(eligible(tex)),
        manuscript="\n".join(f"{i} | {line}" for i, line in enumerate(tex.splitlines(), 1))), Fit)
    publish(folder / "page-fit.json", canonical(plan))
    changes = proposals(tex, plan)
    lines = tex.splitlines()
    for n, (line, replacement) in enumerate(changes.items(), 1):
        lines[line - 1] = replacement
        if n % 6 and n != len(changes):
            continue
        candidate = "\n".join(lines) + "\n"
        identity = digest(visible(candidate).encode())
        if visible(candidate) == visible(parent):
            raise IntegrityError("Page fit cannot restore the parent submission")
        prior = ledger.store.get("reviewed/" + identity)
        following = f"round-{int(key.removeprefix('round-')) + 1:03d}"
        if prior and prior != following:
            raise IntegrityError("Page fit cannot repeat a reviewed manuscript")
        record = f"{key}/page-fit/{n}"
        binding = dict(source=digest(candidate.encode()), plan=digest(canonical(plan)), pages=cfg.pages)
        if ledger.store.cached(record, binding) is not None:
            continue
        try:
            cfg.job(candidate)
            pdf = compile_once(ledger, worker, candidate)
        except ValueError as exc:
            if ledger.replay:
                raise IntegrityError("Unrecorded fit failure") from exc
            ledger.store.cache(record, binding, dict(problem=str(exc)[:2800]))
            continue
        publish(folder / "page-fit-selected.json", canonical(dict(
            **binding, lines=list(changes)[:n], pdf=digest(pdf))))
        return candidate, pdf
    raise RuntimeError("No verified prose fit. No new review dispatched.")
