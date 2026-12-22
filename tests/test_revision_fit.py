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
