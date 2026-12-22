"""Direct paper figure accounting, using a fake local CLI and no external services."""

import json
from pathlib import Path
import sys
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from scientisttwo.integrations.paperorchestra.controller_writer import ControllerTransport
from scientisttwo.integrations.paperorchestra.figure_calls import dispatch_figures
from scientisttwo.integrations.paperorchestra.plotting import Plotting
from scientisttwo.integrations.paperorchestra.runtime import RuntimeConfig, _Runtime, bundled_upstream_root
from scientisttwo.live.runtime import Budget, LiveBudgetExhausted
from scientisttwo.process import ProcessResult
from scientisttwo.research import codex_retry, live_pilot
from scientisttwo.research.controller import ResearchController
from scientisttwo.store import IntegrityError, Store, canonical

from test_native_live_execution import paper_config
from test_paperbanana_writer import png


@pytest.fixture
def paired(tmp_path, monkeypatch):
    config = paper_config(tmp_path)
    store = Store(tmp_path / "campaign")
    store.set("paper/current_attribution", store.put_json({}))
    runner = SimpleNamespace(budget=Budget(store, config))
    overlap, right = Barrier(2, timeout=10), Event()
    invocations = []
    faults = []

    def cli(argv, timeout, *, stdin, max_output_bytes):
        inputs = json.loads(stdin)["inputs"]
        which = inputs["prompt"]
        assert inputs["upstream_role"] == "figure_caption"
        assert Path(argv[argv.index("--image") + 1]).read_bytes() == png(int(which))
        invocations.append(which)
        if config.max_calls > 1 and invocations.count(which) == 1:
            overlap.wait()
        if which == "2":
            right.set()
        elif config.max_calls > 1:
            assert right.wait(5)
        completed = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": int(which)}}
        if faults in (["completed_error"], ["reconnect"]) and which == invocations[1]:
            fault = faults.pop()
            discarded = json.dumps({"output": "discard this caption"})
            Path(argv[argv.index("--output-last-message") + 1]).write_text(discarded)
            events = [
                {"type": "thread.started"}, {"type": "turn.started"},
                {"type": "error", "message": "uncategorized", "item": None},
                {"type": "item.completed", "item": {"type": "agent_message", "text": discarded}},
                completed,
            ]
            if fault == "reconnect":
                events[2:3] = [{"type": "error", "message": f"Reconnecting... {i}/5"} for i in (1, 2)]
                stderr = codex_retry._STARTUP_WARNINGS[1]
                return ProcessResult(0, "\n".join(map(json.dumps, events)), stderr, .05,
                                     stderr_bytes=len(stderr.encode()))
            return ProcessResult(0, "\n".join(map(json.dumps, events)), "logging started", 0.05)
        if which == "2" and faults and faults not in (["completed_error"], ["reconnect"]):
            failure = faults.pop()
            if failure == "unknown":
                return ProcessResult(1, "", "", 0.05)
            assert failure == "transient"
            events = [{"type": "error", "message": "transport failure"}, completed]
            return ProcessResult(0, "\n".join(map(json.dumps, events)), "", 0.05)
        Path(argv[argv.index("--output-last-message") + 1]).write_bytes(canonical({"output": "caption-" + which}))
        return ProcessResult(0, json.dumps(completed), "", 0.05)

    def figures(self):
        self.store.set("live_spec_ref", self.store.put_json(self.config))
        ledger = {"includes_final": False, "entries": {}, "sources": {}}
        transport = ControllerTransport(self, "draft", ledger, None)
        runtime = _Runtime(bundled_upstream_root(), tmp_path, transport, None,
                           RuntimeConfig(model_name=self.config.model))
        plotter = Plotting(render=None, image=None)
        plotter.runtime, plotter.revision_context = runtime, ""
        messages = []
        for n in (1, 2):
            path = tmp_path / f"{n}.png"
            path.write_bytes(png(n))
            messages.append((("figure_caption", str(n)), {"images":[path]}))
        values = dispatch_figures(plotter, messages)
        assert [v["prompt"] for v in runtime.calls] == ["1", "2"]
        assert runtime.observed_tokens == 23
        return values

    monkeypatch.setattr(ResearchController, "run", figures)

    def run():
        return live_pilot.run_prepared_live(store, config, SimpleNamespace(context=dict), runner,
            allow_live=True, executable=sys.executable, process_executor=cli)

    try:
        yield SimpleNamespace(store=store, config=config, calls=invocations,
                              budget=runner.budget, run=run, faults=faults)
    finally:
        store.close()


def test_direct_concurrent_figures_preserve_keys_receipts_and_observed_threshold(paired):
    p = paired
    p.config.token_stop_threshold = 11
    expected = [("caption-1", 1), ("caption-2", 2)]
    assert p.run() == expected
    assert sorted(p.calls) == ["1", "2"]
    prior = p.budget.summary()
    assert {r["key"]: r["tokens"] for r in prior} == {
        "model/draft/upstream/0001/0": 11, "model/draft/upstream/0002/0": 12}
    live_pilot.paper_dispatches(p.store, p.config, completed=True)
    assert p.run() == expected and p.budget.summary() == prior and len(p.calls) == 2
    with pytest.raises(LiveBudgetExhausted, match="threshold"):
        p.budget.reserve("model/next", "model", {})
    receipts = sorted((p.store.root / "model-ledger/claims").glob("*/dispatch.json"))
    data = [json.loads(f.read_bytes()) for f in receipts]
    assert [r["prior_observed_tokens"] for r in data] == [0, 0]
    overlap, = [i for i, r in enumerate(data) if r.get("concurrent_figures")]
    assert data[overlap]["concurrent_figures"] == [receipts[1 - overlap].parent.name]
    data[overlap]["concurrent_figures"] = []
    receipts[overlap].write_bytes(canonical(data[overlap]))
    with pytest.raises(IntegrityError):
        p.run()
    assert len(p.calls) == 2


def test_resumed_figure_wave_records_just_one_running_event(paired):
    store = paired.store
    store.set("live_state", {"stage": "draft", "status": "blocked", "outcome": "blocked"})
    assert paired.run() == [("caption-1", 1), ("caption-2", 2)]
    assert store.get("live_state")["status"] == "running"
    event, = store.db.execute("SELECT * FROM events WHERE key GLOB 'live/resumed/*'")
    assert event["stage"] == "draft" and event["key"].startswith("live/resumed/model/draft/upstream/")


def test_one_remaining_call_is_never_reserved_twice(paired):
    p = paired
    p.config.max_calls = 1
    with pytest.raises(BaseException, match="operation limit exhausted"):
        p.run()
    assert p.calls == ["1"]
    assert len(p.budget.summary()) == 1
    live_pilot.paper_dispatches(p.store, p.config, completed=True)


def test_retry_keeps_the_same_figure_and_does_not_repeat_its_sibling(paired):
    p = paired
    p.faults.append("transient")
    expected = [("caption-1", 1), ("caption-2", 2)]
    assert p.run() == expected
    assert sorted(p.calls) == ["1", "2", "2"]
    assert {r["key"]: (r["status"], r["tokens"]) for r in p.budget.summary()} == {
        "model/draft/upstream/0001/0": ("success", 11),
        "model/draft/upstream/0002/0": ("failed", 12),
        "model/draft/upstream/0002/1": ("success", 12),
    }
    live_pilot.paper_dispatches(p.store, p.config, completed=True)
    assert p.run() == expected and len(p.calls) == 3


def test_unknown_completion_keeps_successful_sibling_and_blocks_resume(paired):
    from scientisttwo.integrations.paperorchestra.runtime import _Abort

    p = paired
    p.faults.append("unknown")
    with pytest.raises(_Abort):
        p.run()
    assert sorted(p.calls) == ["1", "2"]
    assert {r["key"]: (r["status"], r["tokens"]) for r in p.budget.summary()} == {
        "model/draft/upstream/0001/0": ("success", 11),
        "model/draft/upstream/0002/0": ("failed", None),
    }
    with pytest.raises(IntegrityError):
        p.run()
    assert len(p.calls) == 2


@pytest.mark.parametrize("fault", ["completed_error", "reconnect"])
def test_accounted_response_error_retries_only_the_affected_figure_with_unchanged_media(paired, fault):
    p = paired
    p.faults.append(fault)
    expected = [("caption-1", 1), ("caption-2", 2)]
    assert p.run() == expected
    assert len(p.calls) == 3 and p.calls[0] != p.calls[1] == p.calls[2]
    failed, = [row for row in p.budget.summary() if row["status"] == "failed"]
    assert failed["tokens"] == 10 + int(p.calls[1])
    identifier = p.store.json(failed["result_ref"])["dispatch_id"]
    folder = p.store.root / "model-ledger/claims" / identifier
    dispatch = json.loads((folder / "dispatch.json").read_bytes())
    assert len(dispatch["concurrent_figures"]) == 1 and len(dispatch["media"]) == 1
    marker = dispatch["cli_diagnostics"]["paper_transient"]
    if fault == "reconnect":
        assert marker["kind"] == "completed_cli_error" and marker["notice_count"] == 2
        assert marker["startup_warning"] == "approval_policy_advisory"
    else:
        assert marker["kind"] == "completed_response_error"
    live_pilot.paper_dispatches(p.store, p.config, completed=True)
    assert p.run() == expected and len(p.calls) == 3
