from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.revision.fit import Condensation, Fit, fit, overflow, proposals
from scientisttwo.revision.stages import visible
from scientisttwo.store import Store


LONG = r"Study 42 reports $x_1=2$ in \cite{source}. " + "Long example. " * 6
SHORT = r"Study 42 reports $x_1=2$ in \cite{source}. " + ("Long example. " * 3).strip()
TEX = "\n".join([LONG, r"\begin{document}", *[LONG]*12, r"\begin{thebibliography}", LONG, r"\end{document}"])


@pytest.mark.parametrize("replacement", [
    SHORT.replace("42", "24"), SHORT.replace("source", "other"), SHORT.replace("=2", "=3"),
    SHORT + "\nNew line", SHORT + r"\small", SHORT + "%", SHORT + "^^", " ",
])
def test_reject_layout_numeric_reference_and_math_changes(replacement):
    plan = Fit(alternatives=[Condensation(line=3, text=replacement), Condensation(line=1, text=SHORT),
                             Condensation(line=16, text=SHORT)])
    assert proposals(TEX, plan) == {}


def test_fit_requires_real_overflow_and_successful_compilation(tmp_path):
    problem = "Compiled 11 pages, require 10. Rebalance the text."
    assert overflow(problem, 10) and not overflow(problem, 9)
    assert not overflow("Compilation failed", 10)
    assert not overflow("Compiled 9 pages, require 10. Rebalance the text.", 10)
    plan = Fit(alternatives=[Condensation(line=i, text=SHORT) for i in range(3, 15)])
    compiles = []
    def compile_once(ledger, worker, candidate):
        if not ledger.replay:
            compiles.append(candidate)
        if candidate.splitlines().count(SHORT) < 12:
            raise ValueError(problem)
        return b"verified"

    with closing(Store(tmp_path / "ledger")) as store:
        ledger = SimpleNamespace(store=store, replay=False, ask=lambda *args: plan)
        cfg = SimpleNamespace(job=lambda candidate: None, author_guidelines="", pages=10)
        args = (ledger, None, tmp_path, "round-000", TEX, "parent", cfg, problem, [], compile_once, visible)
        draft, pdf = fit(*args)
        assert pdf == b"verified" and draft.splitlines().count(SHORT) == 12
        ledger.replay = True
        assert fit(*args) == (draft, pdf)
        assert len(compiles) == 2


def test_underfilled_reductions_get_measured_targets_and_stable_replay(tmp_path):
    prose = "Initial claim. " + "Explanation. " * 24 + "Result 12."
    draft = "\n".join([r"\begin{document}", prose, r"\end{document}"])
    shorter = prose.replace("Explanation. ", "", 2)
    final = shorter.replace("Explanation. ", "", 7)
    calls = []
    def ask(key, role, data, schema):
        calls.append(key)
        if key.endswith("page-fit-1"):
            target, = data["targets"]
            assert target["text"] == shorter and target["target"] < len(shorter)
            return Fit(alternatives=[Condensation(line=2, text=final)])
        return Fit(alternatives=[Condensation(line=2, text=shorter)])
    problem = "Compiled 11 pages, require 10. Rebalance the text."
    def build(ledger, worker, tex):
        if tex.splitlines()[1] != final:
            assert not ledger.replay
            raise ValueError(problem)
        return b"ok"

    with closing(Store(tmp_path / "ledger")) as store:
        ledger = SimpleNamespace(store=store, replay=False, ask=ask)
        cfg = SimpleNamespace(job=lambda candidate: None, author_guidelines="", pages=10)
        args = (ledger, None, tmp_path, "round-000", draft, "parent", cfg, problem, [], build, visible)
        result = fit(*args)
        assert result[1] == b"ok" and calls == ["round-000/page-fit", "round-000/page-fit-1"]
        ledger.replay = True
        assert fit(*args) == result


def test_placement_changes_only_whole_late_single_column_float_anchors():
    from scientisttwo.revision.fit import placements

    tex = r"""\begin{table}[H]
\begin{document}
% \begin{table}[H]
\begin{figure*}[H]
\begin{figure}[H]
\caption{An example [H]}
\end{figure}
  \begin{table}[H]
\end{table}
\begin{thebibliography}{2}
\begin{table}[H]
"""
    proposals = list(placements(tex))
    assert [lines for lines, _ in proposals] == [[8], [5, 8], [5, 8]]
    for lines, draft in proposals:
        assert draft.replace("[!htbp]", "[H]").replace("[!tbp]", "[H]") == tex
        assert draft.count("[!htbp]") + draft.count("[!tbp]") == len(lines)
    assert not list(placements(TEX))


def test_inherited_float_locations_are_reconsidered_without_changing_text():
    from scientisttwo.revision.fit import placements

    tex = r"""\begin{document}
\begin{table}[!tbp]
\caption{Keep [!tbp] in prose}
\end{table}
\begin{figure*}[!tbp]
\end{figure*}
\begin{figure}[!htbp]
\end{figure}
\begin{thebibliography}{2}
\begin{table}[!tbp]
"""
    variants = list(placements(tex))
    assert [ids for ids, _ in variants] == [[7], [2], [2, 7]]
    assert len(set(v for _, v in variants)) == len(variants)
    for ids, body in variants:
        assert body.replace("[!htbp]", "[!tbp]") == tex.replace("[!htbp]", "[!tbp]")
        assert [i for i, (a, b) in enumerate(zip(tex.splitlines(), body.splitlines()), 1) if a != b] == ids


def test_worker_timeout_does_not_reject_manuscript(monkeypatch):
    from scientisttwo.revision.sandbox import Worker

    inputs = SimpleNamespace(config=SimpleNamespace(tex_image="fixture", docker_context=None), paper=None)
    worker = Worker(inputs)
    monkeypatch.setattr(worker, "run", lambda *a, **kw: SimpleNamespace(timed_out=True))
    with pytest.raises(RuntimeError, match="Compilation timed out"):
        worker.compile("example")


def test_section_fit_respects_tex_boundaries_and_protected_numbers(tmp_path):
    from scientisttwo.revision.fit import section_fit, prose_blocks

    draft = "\n".join([r"\begin{document}", LONG, r"\section{Introduction}", LONG, "", LONG,
                       r"\begin{table}", LONG, r"\end{table}", r"\[", LONG, r"\]",
                       r"\section{Next}", LONG, r"\begin{thebibliography}{99}", LONG, r"\end{document}"])
    assert prose_blocks(draft) == {4: (r"\section{Introduction}", [4, 6]), 14: (r"\section{Next}", [14])}

    def ask(key, role, data, schema):
        assert len(data["blocks"]) == 2 and role == "draft_enhancer"
        return Fit(alternatives=[Condensation(line=4, text=SHORT + " " + SHORT),
                                 Condensation(line=14, text=SHORT.replace("42", "73")),
                                 Condensation(line=8, text=SHORT)])
    expected = draft.replace(LONG + "\n\n" + LONG, SHORT + " " + SHORT) + "\n"
    def build(ledger, worker, candidate):
        assert candidate == expected
        return b"verified"

    with closing(Store(tmp_path / "ledger")) as store:
        ledger = SimpleNamespace(store=store, replay=False, ask=ask)
        cfg = SimpleNamespace(job=lambda candidate: None, author_guidelines="", pages=10)
        args = (ledger, None, tmp_path, "round-000", draft, draft, "parent", cfg, [], build, visible)
        assert section_fit(*args) == (expected, b"verified")
        ledger.replay = True
        assert section_fit(*args) == (expected, b"verified")
