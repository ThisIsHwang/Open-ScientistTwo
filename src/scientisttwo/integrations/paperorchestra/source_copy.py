"""Optional, lossless section references for PaperOrchestra's LaTeX transport.

A plan is ephemeral. Derive it from the exact request and never accept a plan
supplied by the response. No text outside that request is available for copying.
"""

import hashlib
import re

_HEADERS = {
    "section_writing": r"--- INPUT: template\.tex(?: \([^\r\n]*\))? ---",
    "content_refinement": "--- CURRENT LATEX SOURCE ---",
    "format_revision": "--- CURRENT LATEX SOURCE ---",
}
_RESERVED = re.compile(r"@@KEEP", re.I)
_SECTION = re.compile(r"\\section\*?(?:\[[^\]\r\n]*\])?\{([^{}\r\n]+)\}")
_END = re.compile(r"\\(?:appendix|bibliography|bibliographystyle|printbibliography)\b|\\begin\{thebibliography\}")
_LIMIT = 250_000  # The controller's existing maximum output length, in characters.
_TOKENS = re.compile(r"\\(?:begin|end)\{([^{}]+)\}|\\.|%|[{}]")


def _marker(text):
    return "@@KEEP_" + hashlib.sha256(text.encode()).hexdigest()[:16] + "@@"


def _lines(text):
    """Yield literal lines and top-level positions. Decline ambiguous TeX nesting."""
    stack, offset = [], 0
    for match in re.finditer(r"[^\n]*\n|[^\n]+\Z", text):
        line = match[0]
        yield offset, line, stack == ["document"]
        offset += len(line)
        for token in _TOKENS.finditer(line):
            command = token[0]
            if command == "%":
                break
            if command == "{" or command.startswith("\\begin{"):
                stack.append(token[1] or "{")
            elif command == "}" or command.startswith("\\end{"):
                if not stack or stack.pop() != (token[1] or "{"):
                    raise ValueError("Unbalanced section copy context")
    if stack:
        raise ValueError("Unclosed section copy context")


def copy_plan(role: str, prompt: str) -> dict[str, str]:
    """Select whole populated sections from the single designated source only."""
    if role not in _HEADERS or _RESERVED.search(prompt):
        return {}
    headers = list(re.finditer(r"(?m)^" + _HEADERS[role] + r"\r?\n", prompt))
    if len(headers) != 1:
        return {}
    source = prompt[headers[0].end():]
    boundary = re.search(
        r"(?m)^(?:\*\*INSTRUCTION\*\*:|INSTRUCTION:|Output the Full Revised LaTeX only,)", source
    )
    if boundary:
        source = source[:boundary.start()]
    if source.count(r"\begin{document}") != 1 or source.count(r"\end{document}") != 1:
        return {}
    start = source.index(r"\begin{document}")
    end = source.index(r"\end{document}")
    if start >= end or end - start > _LIMIT or source[source.rfind("\n", 0, start) + 1:start].strip():
        return {}
    # Only slice the original string. In particular, keep comments, indentation,
    # Unicode and all line terminators, including those before the next heading.
    body = source[start:end + len(r"\end{document}")]
    spans = []
    try:
        for offset, line, top in _lines(body):
            if not top:
                continue
            text = line.lstrip(" \t")
            if text.startswith(r"\section") or _END.match(text) or text.startswith(r"\end{document}"):
                spans.append((offset, _SECTION.match(text)))
    except ValueError:
        return {}
    plan, labels = {}, set()
    for (left, heading), (right, _) in zip(spans, spans[1:]):
        if not heading:
            continue
        title = " ".join(heading[1].lower().split())
        if role == "section_writing" and title not in {"introduction", "related work"}:
            continue
        literal = body[left:right]
        content = [line.strip() for line in literal.splitlines()[1:]
                   if line.strip() and not line.lstrip().startswith(("%", r"\label{"))]
        if not content or re.fullmatch(r"(?i)(?:introduction|related work) here\.?", " ".join(content)):
            continue
        marker = _marker(literal)
        if marker in plan or title in labels:
            return {}
        labels.add(title)
        plan[marker] = literal
    return plan


def copy_instruction(plan: dict[str, str]) -> str:
    if not plan:
        return ""
    labels = []
    for marker, block in plan.items():
        heading = _SECTION.match(block.lstrip(" \t"))
        if not heading or _marker(block) != marker or _RESERVED.search(block):
            raise ValueError("Invalid section copy plan")
        labels.append(f"{marker} = {heading[0]} ({len(block)} characters)")
    return (
        "Lossless LaTeX transport. Return the complete document in the requested format. "
        "For each unchanged section below, you may replace the entire section including "
        "its heading and trailing blank lines with its exact marker alone on one line. "
        "The controller restores the original text verbatim. Use each marker at most once "
        "in the document body, outside groups and environments. Write all changed and new "
        "sections in full. Keep any required JSON worklog separate.\n" + "\n".join(labels)
    )


def expand_copy(latex: str, plan: dict[str, str]) -> str:
    """Replace whole marker lines exactly once, after parsing the TeX response."""
    if not _RESERVED.search(latex):
        return latex
    if (len(latex) > _LIMIT or latex.count(r"\begin{document}") != 1
            or latex.count(r"\end{document}") != 1):
        raise ValueError("Invalid document for section copy")
    seen, headings, copied, chunks, size = set(), set(), set(), [], 0
    for _, line, top in _lines(latex):
        if top and (heading := _SECTION.match(line.lstrip(" \t"))):
            headings.add(heading[0])
        if _RESERVED.search(line):
            marker = line.rstrip("\r\n").strip(" \t")
            if not top or marker not in plan or marker in seen:
                raise ValueError("Unknown, misplaced or duplicate section copy marker")
            block = plan[marker]
            if (not isinstance(block, str) or len(block) > _LIMIT or _RESERVED.search(block)
                    or _marker(block) != marker or not _SECTION.match(block.lstrip(" \t"))):
                raise ValueError("Unbound or nested section copy marker")
            seen.add(marker)
            copied.add(_SECTION.match(block.lstrip(" \t"))[0])
            line = block
        size += len(line)
        if size > _LIMIT:
            raise ValueError("Expanded LaTeX exceeds the controller output limit")
        chunks.append(line)
    if headings & copied:
        raise ValueError("A copied section was also supplied in full")
    return "".join(chunks)
