"""A §3.5 draft draws from the study budget, including the final allowed call."""

from contextlib import closing

import pytest

from test_scientisttwo_v1 import make, verify_paper


@pytest.mark.parametrize("calls", [91, 92])
def test_short_draft_uses_actual_remaining_calls(tmp_path, monkeypatch, calls):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    controller, store, roles = make(tmp_path)
    controller.config.max_calls = calls
    with closing(store):
        state = controller.run()
        assert controller.writing_calls() == 3
        assert controller.writing_calls(revision=True) == 1
        assert "paperorchestra_bindings" not in roles
        assert len(roles) == calls
        assert len([r for r in controller.budget.summary() if r["kind"] == "model"]) == calls
        if calls == 91:
            assert state["outcome"] == "budget_exhausted"
            assert roles[-2:] == ["paper_meta", "paper_references"]
            assert not store.get("paper/result")
        else:
            assert state["outcome"] == "development_improvement", state
            assert roles[-3:] == ["paper_meta", "paper_references", "paper_alignment"]
            assert verify_paper(store, controller.config)
