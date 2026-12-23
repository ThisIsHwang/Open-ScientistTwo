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


def fit(ledger, worker, folder, key, tex, parent, cfg, problem, evidence, compile_once, visible, *, prefix=""):
    plan = ledger.ask(key + "/" + prefix + "page-fit", "draft_enhancer", dict(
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
    original = tex
    for attempt in range(3):
        tag = "page-fit" if not attempt else f"page-fit-{attempt}"
        if attempt:
            targets = space_targets(tex, original)
            if not targets:
                break
            plan = ledger.ask(f"{key}/{prefix}{tag}", "draft_enhancer", dict(
                instruction=(
                    "The preceding prose reductions still overflowed. Use the per-line target lengths below. "
                    "Rewrite the listed paragraphs much more concisely using the manuscript language. "
                    "Aim for a reduction of at least a quarter of each paragraph. A few words per paragraph "
                    "did not suffice. Combine redundant sentences and remove repeated explanations. "
                    "Work through the list in order, one proposal per line. Keep the scientific content, "
                    "definitions, negative findings, caveats, methods and scope. Always retain ALL numbers, "
                    "math and TeX commands including arguments and citations verbatim and in order. "
                    "Each edit is an independent full unnumbered replacement line beginning with a letter. "
                    "No layout changes, comments, annotations, new macros or reference removal. "
                    "Skip any unsafe reductions. Any prefix of the edits must read coherently."),
                source=digest(tex.encode()), parent=digest(parent.encode()), problem=problem,
                guidelines=cfg.author_guidelines, evidence=digest(canonical(evidence)),
                excess_characters_vs_fitting_parent=len(tex)-len(parent), targets=targets), Fit)
            publish(folder / f"{tag}.json", canonical(plan))
        candidate, pdf, reason = _build(ledger, worker, folder, key, tex, parent, cfg, plan, tag,
                                        compile_once, visible, original, prefix=prefix)
        if pdf is not None:
            return candidate, pdf
        if not reason or not overflow(reason, cfg.pages):
            break
        tex, problem = candidate, reason
    if prefix and (reason is None or overflow(reason, cfg.pages)):
        return section_fit(ledger, worker, folder, key, tex, original, parent, cfg, evidence,
                           compile_once, visible, prefix=prefix)
    if reason and overflow(reason, cfg.pages):
        for changed, placement in placements(tex):
            identity = digest(visible(placement).encode())
            previous = ledger.store.get("reviewed/" + identity)
            following = f"round-{int(key.removeprefix('round-')) + 1:03d}"
            if visible(placement) == visible(parent) or previous and previous != following:
                continue
            binding = dict(parent=digest(tex.encode()), source=digest(placement.encode()), pages=cfg.pages)
            record = f"{key}/float-fit/{binding['source']}"
            if ledger.store.cached(record, binding) is not None:
                continue
            try:
                cfg.job(placement)
                pdf = compile_once(ledger, worker, placement)
            except ValueError as exc:
                if ledger.replay:
                    raise IntegrityError("Unrecorded float placement failure") from exc
                ledger.store.cache(record, binding, dict(problem=str(exc)[:2800]))
                continue
            publish(folder / "page-fit-selected.json", canonical(dict(
                **binding, float_lines=changed, pdf=digest(pdf), **{"pass": "float-fit"})))
            return placement, pdf
        return section_fit(ledger, worker, folder, key, tex, original, parent, cfg, evidence, compile_once, visible)
    raise RuntimeError("No verified prose fit. No new review dispatched.")


def space_targets(tex, original):
    before = eligible(original)
    targets = []
    for i, text in eligible(tex).items():
        if i not in before:
            continue
        fixed = sum(map(len, protected(text)))
        free = len(text) - fixed
        floor = max(int(len(before[i]) * 0.50), fixed + 25)
        saving = min(int(free * 0.39), len(text) - floor)
        if saving >= 30:
            targets.append(dict(line=i, current=len(text), target=len(text)-saving, text=text))
    targets.sort(key=lambda v: v["target"] - v["current"])
    return targets[:48]


def _build(ledger, worker, folder, key, tex, parent, cfg, plan, tag, compile_once, visible, original, *, prefix=""):
    changes = proposals(tex, plan)
    if tag != "page-fit":
        # Cumulative safeguards also apply across passes.
        allowed = {item["line"] for item in space_targets(tex, original)}
        changes = {i: line for i, line in changes.items() if i in allowed
                   and len(line) >= 0.45 * len(original.splitlines()[i-1])}
    lines = tex.splitlines()
    candidate, reason = tex, None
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
        record = f"{key}/{prefix}{tag}/{n}"
        binding = dict(source=digest(candidate.encode()), plan=digest(canonical(plan)), pages=cfg.pages)
        rejected = ledger.store.cached(record, binding)
        if rejected is not None:
            reason = rejected["problem"]
            continue
        try:
            cfg.job(candidate)
            pdf = compile_once(ledger, worker, candidate)
        except ValueError as exc:
            if ledger.replay:
                raise IntegrityError("Unrecorded fit failure") from exc
            reason = str(exc)[:2800]
            ledger.store.cache(record, binding, dict(problem=reason))
            continue
        publish(folder / "page-fit-selected.json", canonical(dict(
            **binding, lines=list(changes)[:n], pdf=digest(pdf),
            **({"pass": tag, "parent": digest(tex.encode())} if tag != "page-fit" else {}))))
        return candidate, pdf, None
    return candidate, None, reason



def placements(tex):
    """Let TeX place whole single-column floats. Never change the template or float contents."""
    lines = tex.splitlines(keepends=True)
    positions = []
    movable = {}
    in_document = False
    for i, line in enumerate(lines):
        if line.strip() == r"\begin{document}":
            in_document = True
        if line.strip().startswith((r"\begin{thebibliography}", r"\end{document}")):
            break
        if in_document and re.fullmatch(r"\s*\\begin\{(?:figure|table)\}\[H\]\s*", line):
            positions.append(i)
        if in_document and re.fullmatch(r"\s*\\begin\{(?:figure|table)\}\[!h?tbp\]\s*", line):
            movable[i] = "[!htbp]" if "[!tbp]" in line else "[!tbp]"
    if not positions and movable:
        # On later revisions the manuscript can already use our non-fixed
        # placements. Retain ordinary float pages and top/bottom placement.
        indexes = list(movable)
        mid = len(indexes) // 2
        groups = [indexes[-n:] for n in (1, 2, 4, 8) if n < len(indexes)]
        groups += [indexes[:mid], indexes[mid:], indexes,
                   [i for i in indexes if "{table}" in lines[i]],
                   [i for i in indexes if "{figure}" in lines[i]]]
        seen = set()
        for group in groups:
            if not group or tuple(group) in seen:
                continue
            seen.add(tuple(group))
            updated = lines[:]
            for i in group:
                updated[i] = re.sub(r"\[!h?tbp\]", movable[i], lines[i])
            yield [i + 1 for i in group], "".join(updated)
        return
    # Try moving the fewest anchors first, keeping floats of each type in source order.
    if not positions:
        return
    steps = [n for n in (1, 2, 4, 8, 16) if n < len(positions)]
    options = [(n, "[!htbp]") for n in steps + [len(positions)]]
    options.append((len(positions), "[!tbp]"))
    for step, mode in options:
        selected = positions[-step:]
        copy = lines[:]
        for i in selected:
            copy[i] = copy[i].replace("[H]", mode)
        yield [i + 1 for i in selected], "".join(copy)


def prose_blocks(tex):
    """Select body prose only. A block cannot cross an environment or a section boundary."""
    lines = tex.splitlines()
    blocks = {}
    active = False
    section = ""
    nested = []
    display = False
    current = []
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped == r"\begin{document}":
            active = True
            continue
        if not active or stripped.startswith((r"\begin{thebibliography}", r"\end{document}",
                                               r"\bibliography", r"\appendix")):
            if active:
                break
            continue
        if stripped.startswith("%"):
            current = []
            continue
        if (r"\[" in line or r"\]" in line or "$$" in line):
            display = (display or r"\[" in line) and r"\]" not in line
            if line.count("$$") % 2:
                display = not display
            current = []
            continue
        if display:
            continue
        for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", stripped.split("%", 1)[0]):
            if kind == "begin":
                nested.append(env)
            elif nested and nested[-1] == env:
                nested.pop()
        if not nested and re.match(r"\\(?:sub)*section\*?\{", stripped):
            section = stripped
        if (not section or nested or not stripped or not stripped[0].isalpha()
                or any(x in line for x in ("&", r"\\", r"\begin", r"\end", r"\label", r"\caption"))
                or re.search(r"(?<!\\)%", line) or line.count("{") != line.count("}")
                or line.count("$") % 2):
            if stripped:
                current = []
            continue
        if current and (i - current[-1] > 2 or len(line) + sum(len(lines[j-1]) for j in current) > 850):
            current = []
        if not current:
            current = []
            blocks[i] = (section, current)
        current.append(i)
    return {i: (section, indexes) for i, (section, indexes) in blocks.items()
            if sum(len(lines[j-1]) for j in indexes) >= 100}


class SectionFitExhausted(RuntimeError):
    """No acceptable output from the bounded set of section edits."""


def section_fit(ledger, worker, folder, key, tex, original, parent, cfg, evidence, compile_once, visible,
                *, prefix=""):
    """One bounded pass over disjoint paragraphs; never move across structural TeX."""
    from .numeric import literals

    blocks = prose_blocks(tex)
    before, base = original.splitlines(), tex.splitlines()
    working = base.copy()
    budget = {}
    for i, (section, indices) in blocks.items():
        text = " ".join(base[j-1] for j in indices)
        fixed = sum(map(len, protected(text)))
        minimum = max(int(0.45 * sum(len(before[j-1]) for j in indices)), fixed + 20)
        target = max(minimum, fixed + int(0.56 * (len(text) - fixed)))
        if len(text) - target >= 22:
            budget[i] = dict(line=i, section=section, text=text, target=target, minimum=minimum)
    ranked = sorted(budget, key=lambda i: budget[i]["target"] - len(budget[i]["text"]))
    applied = []
    following = f"round-{int(key.removeprefix('round-')) + 1:03d}"
    for chunk in range(3):
        ids = ranked[chunk*32:(chunk+1)*32]
        if not ids:
            break
        tag = f"{prefix}section-fit-{chunk}"
        request = dict(
            instruction=(
                "The manuscript still exceeds its page limit after line edits. Each block contains "
                "one or more neighboring paragraphs already joined in reading order within one section. "
                "Produce one coherent compact paragraph per block, using its starting line ID. Rewrite "
                "at the sentence level, combining overlapping explanations. Target the given character "
                "count in the original language. Minimize repeated framing. Preserve every result, "
                "qualification, definition, methodological distinction, negative finding and uncertainty. "
                "Reproduce the exact ordered sequence of numbers, math, TeX commands, arguments and "
                "citations, with their meanings unchanged. Do not add layout controls, comments or "
                "headings. Return one unnumbered line starting with a letter for each change. Skip unsafe "
                "condensations. Do not edit outside the supplied blocks."),
            source=digest(tex.encode()), evidence=digest(canonical(evidence)), guidelines=cfg.author_guidelines,
            blocks=[budget[i] for i in ids])
        plan = ledger.ask(key + "/" + tag, "draft_enhancer", request, Fit)
        publish(folder / (tag + ".json"), canonical(plan))
        approved = {}
        for item in plan.alternatives:
            i, new = item.line, item.text.strip()
            if i not in ids or i in approved:
                continue
            old = budget[i]["text"]
            if (not budget[i]["minimum"] <= len(new) < len(old) or len(new.splitlines()) != 1
                    or not new[0].isalpha() or "^^" in new or protected(new) != protected(old)
                    or literals(old) != literals(new)):
                continue
            approved[i] = public_text(new)
        for n, (i, replacement) in enumerate(approved.items(), 1):
            _, indexes = blocks[i]
            working[i-1] = replacement
            for j in range(i, indexes[-1]):
                working[j] = None
            applied.append(i)
            if n % 8 and n != len(approved):
                continue
            candidate = "\n".join(x for x in working if x is not None) + "\n"
            reviewed = ledger.store.get("reviewed/" + digest(visible(candidate).encode()))
            if (visible(candidate) == visible(parent)
                    or reviewed and not (ledger.replay and reviewed == following)):
                raise IntegrityError("Section fitting would repeat an earlier manuscript")
            binding = dict(parent=digest(tex.encode()), source=digest(candidate.encode()),
                           plan=digest(canonical(plan)), pages=cfg.pages, lines=applied[:])
            record = f"{key}/{tag}/{n}"
            if ledger.store.cached(record, binding) is not None:
                continue
            try:
                cfg.job(candidate)
                pdf = compile_once(ledger, worker, candidate)
            except ValueError as exc:
                if ledger.replay:
                    raise IntegrityError("Unrecorded section fit failure") from exc
                ledger.store.cache(record, binding, dict(problem=str(exc)[:2800]))
                continue
            publish(folder / (prefix + "page-fit-selected.json"),
                    canonical({**binding, "pass": tag, "pdf": digest(pdf)}))
            return candidate, pdf
    raise SectionFitExhausted("No verified section fit. No new review dispatched.")
