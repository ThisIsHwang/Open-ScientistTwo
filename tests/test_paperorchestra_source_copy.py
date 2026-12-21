"""Local, synthetic round trips for literal PaperOrchestra source references."""

import hashlib

import pytest

from scientisttwo.integrations.paperorchestra.source_copy import copy_instruction, copy_plan, expand_copy

TEMPLATE = "--- INPUT: template.tex (DO NOT CHANGE EXISTING TEXT. FILL MISSING SECTIONS.) ---"
CURRENT = "--- CURRENT LATEX SOURCE ---"
PRE = "\\documentclass{article}\n\\begin{document}\n"
INTRO = "\\section{Introduction}\n\\label{intro}\n% Example { ignored\nIntro 본문, 12\\% and {x}.\n\n"
RELATED = "\\section{Related Work}\nRelated prose \\cite{paper}.\n\\subsection{Other}\nMore.\n\n"
METHOD = "\\section{Methodology}\n\\begin{equation}\nx = 1\n\\end{equation}\n"
END = "\\bibliography{references}\n\\end{document}\n"
TEX = PRE + INTRO + RELATED + METHOD + END


def marker(text):
    return "@@KEEP_" + hashlib.sha256(text.encode()).hexdigest()[:16] + "@@"


@pytest.mark.parametrize("role,header,trailer", [
    ("section_writing", TEMPLATE, "**INSTRUCTION**: return the full source"),
    ("content_refinement", CURRENT, "INSTRUCTION: Return the revised document"),
    ("format_revision", CURRENT, "Output the Full Revised LaTeX only, inside a fence"),
])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_literal_round_trip(role, header, trailer, newline):
    original = TEX.replace("\n", newline)
    prompt = TEX + "\n" + header + newline + original + newline + trailer
    plan = copy_plan(role, prompt)
    blocks = [INTRO, RELATED] if role == "section_writing" else [INTRO, RELATED, METHOD]
    assert list(plan.values()) == [block.replace("\n", newline) for block in blocks]
    directive = copy_instruction(plan)
    assert "본문" not in directive and "More." not in directive
    assert expand_copy(original, plan) == original
    short = original
    for token, block in plan.items():
        assert block in prompt and token == marker(block) and directive.count(token) == 1
        short = short.replace(block, token + newline)
    assert expand_copy(short, plan) == original
    changed = original.replace("More.", "Changed.")
    shortened = changed.replace(next(iter(plan.values())), next(iter(plan)) + newline)
    assert expand_copy(shortened, plan) == changed


@pytest.mark.parametrize("prompt", [
    TEX, CURRENT + "\n" + TEX, TEMPLATE + "\n" + TEX * 2,
    TEMPLATE + "\n" + TEMPLATE + "\n" + TEX,
    TEMPLATE + "\n" + TEX.replace("More.", "@@KEEP_fake@@"),
    TEMPLATE + "\n" + TEX.replace("More.", "{unclosed"),
    TEMPLATE + "\n" + TEX.replace(RELATED, INTRO), TEMPLATE + "\n**INSTRUCTION**:\n" + TEX,
    TEMPLATE + "\n" + PRE + "\\section{Introduction}\nIntroduction here.\n" + METHOD + END,
])
def test_ambiguous_source_or_empty_template_opts_out(prompt):
    assert copy_plan("section_writing", prompt) == {}
    assert copy_plan("outline", prompt) == {}
    assert copy_instruction({}) == ""
    assert expand_copy(TEX, {}) == TEX


@pytest.mark.parametrize("line", [
    "prefix {m}", "{m} suffix", "% {m}", "{m}\n{m}", "@@KEEP_unknown@@",
    "@@KEEP_0000000000000000@@", "@@KEEP_bad", "\\begin{{figure}}\n{m}\n\\end{{figure}}",
    "\\command{{\n{m}\n}}", INTRO.replace("{", "{{").replace("}", "}}") + "{m}",
])
def test_reject_unrecognized_inline_nested_and_repeated_references(line):
    plan = copy_plan("section_writing", TEMPLATE + "\n" + TEX)
    with pytest.raises(ValueError):
        expand_copy(PRE + line.format(m=marker(INTRO)) + "\n" + END, plan)


def test_misplaced_tampered_or_excessive_expansions():
    token = marker(INTRO)
    plan = {token: INTRO}
    for malformed in (token + "\n" + TEX, TEX + token + "\n", PRE + token + "\n"):
        with pytest.raises(ValueError):
            expand_copy(malformed, plan)
    for invalid in ({}, {token: INTRO + "extra"}):
        with pytest.raises(ValueError):
            expand_copy(PRE + token + "\n" + END, invalid)
    for block in (RELATED + token + "\n", RELATED + "a" * (250_000 - len(RELATED))):
        nested = marker(block)
        with pytest.raises(ValueError):
            expand_copy(PRE + nested + "\n" + END, {nested: block})
