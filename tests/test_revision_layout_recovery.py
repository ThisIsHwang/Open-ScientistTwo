from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.revision import focused
from scientisttwo.revision.appendix import Move
from scientisttwo.revision.layout_recovery import OverflowHistory, best_fit, too_long
from scientisttwo.store import Store, IntegrityError


def overflow(count):
    return f"Compiled {count} pages, require 10. Rebalance the text."


def test_verified_middle_and_nonmonotone_float_pages():
    def render(n):
        if n == 10:
            return b"pdf"
        raise ValueError(overflow(n))

    assert best_fit([11, 11, 10, 9, 9], 10, render) == (2, b"pdf")
    assert best_fit([11, 10, 11, 9, 9], 10, render) == (1, b"pdf")
    assert best_fit([11, 9], 10, render) is None
    assert best_fit([11] * 300, 10, render, limit=3) is None
    with pytest.raises(ValueError, match="font error"):
        best_fit([10], 10, lambda _: (_ for _ in ()).throw(ValueError("font error")))
    assert not too_long(overflow(9), 10)
    assert not too_long(overflow(11), 12)
    assert too_long(overflow(11) + " Supply additional independent optional moves.", 10)


def fixture():
    lines = ["The secondary subgroup has an exploratory measurement of forty percent.",
             "The complementary subgroup also provides a supporting exploratory breakdown.",
             "The archived implementation details give additional reproduction instructions."]
    text = "\n".join([r"\begin{document}", r"\section{Study}", *lines,
                     "Primary observation 40.", r"\end{document}"]) + "\n"
    docs = dict(main=(text, {6: ["p1/results/rate"]}),
                appendix=("\\begin{document}\n\\section*{Supplement}\n\\end{document}\n", {}))
    moves = [Move(line=i, heading="Details", bridge="Optional context.") for i in (3, 4, 5)]
    draft = focused.Response(changes=[dict(document="main", line=6, text=None, refs=["="], issues=[1])],
                             confirm_retained=True, unresolved=[], rationale="results", optional_moves=moves)
    return docs, draft


def test_repeated_variants_use_real_pair_checks_without_reasking_the_writer(tmp_path, monkeypatch):
    docs, draft = fixture()
    records = [dict(id="trial", measured={"results": {"rate": .4}}, source="verified")]
    history = OverflowHistory()
    history.record(docs, draft, overflow(11), 10)
    history.record(docs, draft.model_copy(update={"optional_moves": draft.optional_moves[:1]}), overflow(11), 10)
    cfg = SimpleNamespace(job=lambda _: None, pages=10)
    counts = []

    def compile_tex(ledger, worker, tex):
        n = tex.count("Optional context.")
        counts.append(n)
        if n != 1:
            raise ValueError(overflow(9 if not n else 11))
        return b"primary"

    monkeypatch.setattr(focused, "compile_once", compile_tex)
    monkeypatch.setattr(focused, "compile_extra", lambda *args: b"appendix")
    with closing(Store(tmp_path / "s")) as store:
        ledger = SimpleNamespace(store=store, replay=False)
        args = (ledger, None, tmp_path, "round-001/focused-3", docs, records, cfg)
        choice, (pair, receipts, pdfs, _) = history.recover(*args)
        assert choice == draft
        assert pdfs == {"main": b"primary", "appendix": b"appendix"}
        assert receipts["main"]["verified"] and receipts["appendix"]["verified"]
        assert "Primary observation 40" in pair["main"][0]
        assert "complementary subgroup" in pair["appendix"][0]
        assert pair["main"][0].count("Optional context.") == 1
        ledger.replay = True
        assert history.recover(*args)[1][1] == receipts
        assert counts.count(2) == 1  # cached overflow
        history.record(docs, draft, overflow(11), 10)
        with pytest.raises(IntegrityError):
            history.recover(*args)


def test_old_turns_and_changed_evidence_do_not_select_a_stale_plan(tmp_path):
    docs, draft = fixture()
    history = OverflowHistory()
    for _ in range(2):
        history.record(docs, draft, overflow(11), 10)
    with closing(Store(tmp_path / "s")) as store:
        ledger = SimpleNamespace(store=store, replay=False)
        store.set("request/model/round-000/focused-2/repair/0", "recorded")
        assert history.recover(ledger, None, tmp_path, "round-000/focused-2", docs, [], None) is None
    changed = dict(docs, main=(docs["main"][0], {6: ["p1/results/other"]}))
    history.record(changed, draft, overflow(11), 10)
    assert history.count == 1
    history.record(docs, draft, "Bad source", 10)
    assert history.count == 0 and not history.plans


def test_no_review_or_unlimited_repairs_when_every_proposal_overflows(tmp_path, monkeypatch):
    docs, draft = fixture()
    history = OverflowHistory()
    cfg = SimpleNamespace(pages=10)
    attempts = []

    def reject(*args, **kwargs):
        attempts.append(1)
        assert kwargs["exact"]
        raise ValueError(overflow(11))

    monkeypatch.setattr(focused, "build", reject)
    with closing(Store(tmp_path / "s")) as store:
        args = (SimpleNamespace(store=store, replay=False), None, tmp_path, "round-001/focused-2",
                docs, [{}], cfg)
        history.record(docs, draft, overflow(11), 10)
        assert history.recover(*args) is None
        history.record(docs, draft, overflow(11), 10)
        assert history.recover(*args) == "rewrite"
        count = len(attempts)
        assert 0 < count <= 12
        history.record(docs, draft, overflow(11), 10)
        assert history.recover(*args) == "stop" and len(attempts) == count
