"""A §3.5 draft draws from the study budget, including the final allowed call."""

from contextlib import closing

import pytest

from test_scientisttwo_v1 import make, verify_paper


@pytest.mark.parametrize("calls", [92, 93])
def test_short_draft_uses_actual_remaining_calls(tmp_path, monkeypatch, calls):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    controller, store, roles = make(tmp_path)
    controller.config.max_calls = calls
    with closing(store):
        state = controller.run()
        assert controller.writing_calls() == 4
        assert controller.writing_calls(revision=True) == 2
        assert len(roles) == calls
        assert len([r for r in controller.budget.summary() if r["kind"] == "model"]) == calls
        if calls == 92:
            assert state["outcome"] == "budget_exhausted"
            assert "paper_meta" not in roles
            assert not store.get("live_frozen")
        else:
            assert state["outcome"] == "development_improvement", state
            assert roles[-1] == "paper_meta"
            assert verify_paper(store, controller.config)
