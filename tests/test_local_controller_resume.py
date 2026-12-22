"""Local paper controller recovery with durable receipts and a fake Codex CLI."""

from contextlib import closing
import errno
import sys
import time
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.cli import locked
from scientisttwo.live.runtime import AmbiguousCall, Budget
from scientisttwo.research import controller_resume, live_pilot
from scientisttwo.research.controller import ResearchController
from scientisttwo.store import IntegrityError, Store
from test_local_codex_retries import MockCLI
from test_native_live_execution import native_config, paper_config
from test_study_media_relay import Answer
from test_watch_live_pilot import watcher as watcher_fixture


watcher = watcher_fixture


@pytest.fixture
def local(tmp_path, monkeypatch):
    with closing(Store(tmp_path / "campaign")) as store:
        config = paper_config(tmp_path)
        cli = MockCLI()
        cli.failures = 0
        adapter = SimpleNamespace(context=dict, identity=dict)
        runner = SimpleNamespace(budget=Budget(store, config))
        waits = []
        clock = SimpleNamespace(time=time.time, sleep=waits.append)
        monkeypatch.setattr(controller_resume, "time", clock)

        def run():
            with locked(store.root):
                return live_pilot.run_prepared_live(
                    store, config, adapter, runner, allow_live=True, allow_network_literature=True,
                    executable=sys.executable, process_executor=cli)

        attempts = []

        def checkpoint(self):
            self.store.set("live_spec_ref", self.store.put_json(self.config))
            self.store.set("live_state", {"status": "running", "stage": "draft"})
            attempts.append((self, self.store.get("live_deadline")))

        yield SimpleNamespace(store=store, config=config, run=run, cli=cli, budget=runner.budget,
                              waits=waits, clock=clock, checkpoint=checkpoint, attempts=attempts)


def ask(controller):
    return controller.ask("first", "verify_limitations", {"evidence": "fixed"}, Answer)


@pytest.mark.parametrize("status", ["blocked", "interrupted"])
def test_resumed_stage_stays_stopped_until_fresh_dispatch(local, monkeypatch, watcher, status):
    store = local.store
    store.set("live_spec_ref", store.put_json(local.config))
    store.set("paper/protocol", store.put_json({"fixture": True}))
    store.set("live_backend", {"backend": "codex", "model": local.config.model, "synthetic": False})
    store.event("live/review", "review", "Original review")
    prior = {"status": status, "outcome": status, "stage": "review", "reason": "private diagnostics"}
    store.set("live_state", prior)
    invoke = MockCLI.__call__

    def inspect_dispatch(cli, *args, **kwargs):
        state = store.get("live_state")
        assert state["stage"] == "review" and state["status"] == "running"
        assert not state.get("outcome") and prior["reason"] not in state["reason"]
        assert watcher.inspect(store.root, paper=True).action == "active"
        assert watcher.diagnose(store.root, store.db, paper=True).reason == "model_outcome_uncommitted"
        return invoke(cli, *args, **kwargs)

    def run(self):
        self.transition("review", "review", "Cached transition")
        if not local.cli.calls:
            assert store.get("live_state") == prior
        answer = ask(self)
        if not local.waits:
            raise ConnectionResetError("after committed attempt")
        return answer

    monkeypatch.setattr(MockCLI, "__call__", inspect_dispatch)
    monkeypatch.setattr(ResearchController, "run", run)
    assert local.run().answer == "paid-once"
    assert local.waits == [1] and controller_resume.resume_count(store.db) == 1
    assert watcher.inspect(store.root, paper=True).action == "resume"
    event, = store.db.execute("SELECT * FROM events WHERE key GLOB 'live/resumed/*'")
    assert event["key"] == "live/resumed/model/first/0"
    (prior_ref,), = store.db.execute("SELECT path FROM artifacts WHERE kind='prior-live-state'")
    assert prior_ref in event["reason"] and prior["reason"] not in event["reason"]
    assert store.json(prior_ref) == prior
    # A second operator resume that only reads settled work cannot clear a new stop.
    store.set("live_state", prior)
    assert local.run().answer == "paid-once"
    assert len(local.cli.calls) == 1 and store.get("live_state") == prior
    assert watcher.inspect(store.root, paper=True).reason == "paper_controller_stopped"


@pytest.mark.parametrize("outcome", ["invalid_agent_output", "manuscript_revision_limit", "baseline_alignment_failed"])
def test_terminal_replay_without_dispatch_preserves_stop(local, outcome):
    prior = {"stage": "review", "status": "blocked", "outcome": outcome, "reason": "terminal"}
    local.store.set("live_state", prior)
    assert local.run() == prior and local.store.get("live_state") == prior
    assert not local.cli.calls and not local.store.db.execute("SELECT 1 FROM events").fetchone()


def test_relay_rejection_before_cli_keeps_prior_stop(local, monkeypatch):
    prior = {"stage": "review", "status": "blocked", "outcome": "blocked", "reason": "earlier stop"}
    local.store.set("live_state", prior)

    def run(self):
        self.store.set("live_spec_ref", self.store.put_json(self.config))
        self.paper_attempts.service.executable_sha256 = "0" * 64
        return ask(self)

    monkeypatch.setattr(ResearchController, "run", run)
    with pytest.raises(live_pilot.relay.RelayError, match="executable changed"):
        local.run()
    assert not local.cli.calls and local.store.get("live_state") == prior
    assert not local.store.db.execute("SELECT 1 FROM events WHERE key GLOB 'live/resumed/*'").fetchone()


def test_fresh_stage_clears_stale_outcome_and_archives_stop(local, monkeypatch):
    prior = {"stage": "draft", "status": "interrupted", "outcome": "interrupted", "reason": "private"}
    local.store.set("live_state", prior)

    def run(self):
        self.transition("review", "review", "Review")
        return self.store.get("live_state")

    monkeypatch.setattr(ResearchController, "run", run)
    assert local.run() == {"stage": "review", "status": "running", "reason": "Review"}
    event, = local.store.db.execute("SELECT * FROM events WHERE key='live/review'")
    (ref,), = local.store.db.execute("SELECT path FROM artifacts WHERE kind='prior-live-state'")
    assert ref in event["reason"] and "private" not in event["reason"]
    assert local.store.json(ref) == prior


@pytest.mark.parametrize("point", ["before", "after", "memoizing"])
def test_committed_boundary_reuses_call_and_deadline(local, monkeypatch, point):
    def run(self):
        local.checkpoint(self)
        with pytest.raises(ValueError, match="Another process"):
            with locked(self.store.root):
                pytest.fail("controller lost the campaign lock")
        if point == "before" and len(local.attempts) == 1:
            raise ConnectionRefusedError("fixture")
        answer = ask(self)
        if point == "after" and len(local.attempts) == 1:
            raise TimeoutError("fixture")
        return answer

    cache = local.store.cache

    def cache_once(key, *args, **kwargs):
        if point == "memoizing" and key == "live-agent/first" and len(local.attempts) == 1:
            raise OSError(errno.EAGAIN, "fixture")
        return cache(key, *args, **kwargs)

    monkeypatch.setattr(local.store, "cache", cache_once)
    monkeypatch.setattr(ResearchController, "run", run)
    assert local.run().answer == "paid-once"
    (first, before), (second, after) = local.attempts
    assert first is not second and first.backend is not second.backend
    assert first.budget is second.budget is local.budget
    assert before == after == local.store.get("live_deadline")
    assert len(local.cli.calls) == len(local.budget.summary()) == 1
    assert local.waits == [1] and controller_resume.resume_count(local.store.db) == 1
    live_pilot.paper_dispatches(local.store, local.config, completed=True)


def test_real_controller_catches_service_exception_and_stops_after_three(local, monkeypatch):
    def require_grid(config):
        raise ConnectionResetError("service interrupted")

    monkeypatch.setattr("scientisttwo.live.benchmark_grid.require_paper_grid", require_grid)
    monkeypatch.setattr("scientisttwo.research.literature.require_search_credentials", lambda *_: None)
    monkeypatch.setattr("scientisttwo.live.reporting.write_report", lambda *_: None)
    for _ in range(2):
        state = local.run()
        assert state["outcome"] == state["status"] == "blocked"
        assert controller_resume.resume_count(local.store.db) == 3
    assert local.waits == [1, 2, 4] and not local.cli.calls


def test_resume_between_verified_failure_and_next_reservation(local, monkeypatch):
    def run(self):
        local.checkpoint(self)
        return ask(self)

    reserve = local.budget.reserve

    def reserve_once(key, *args, **kwargs):
        if key == "model/first/1" and len(local.attempts) == 1:
            raise ConnectionResetError("service failure between two attempts")
        return reserve(key, *args, **kwargs)

    monkeypatch.setattr(local.budget, "reserve", reserve_once)
    monkeypatch.setattr(ResearchController, "run", run)
    local.cli.failures = 1
    assert local.run().answer == "paid-once"
    assert len(local.attempts) == len(local.cli.calls) == 2
    assert local.cli.calls[0] == local.cli.calls[1]
    assert [r["status"] for r in local.budget.summary()] == ["failed", "success"]
    live_pilot.paper_dispatches(local.store, local.config, completed=True)


def test_paper_watcher_reuses_recovered_group_and_shares_restart_limit(local, watcher, monkeypatch):
    def run(self):
        local.checkpoint(self)
        self.store.set("paper/protocol", self.store.put_json({"fixture": True}))
        self.store.set("live_backend", {"backend": "codex", "model": self.config.model, "synthetic": False})
        answer = ask(self)
        if len(local.attempts) == 1:
            raise TimeoutError("fixture")
        return answer

    monkeypatch.setattr(ResearchController, "run", run)
    local.cli.failures = 1
    assert local.run().answer == "paid-once"
    root = local.store.root
    decision = watcher.inspect(root, paper=True)
    assert decision.action == "resume"
    assert controller_resume.resume_count(local.store.db) == 1
    stop = root / ".no-auto-resume"
    stop.symlink_to(root / "absent")
    assert watcher.inspect(root, paper=True, reserve=decision).reason == "operator_stop"
    stop.unlink()
    with locked(root):
        assert watcher.inspect(root, paper=True, reserve=decision).action == "active"
    assert controller_resume.resume_count(local.store.db) == 1
    launches = []

    def launch(command, **kwargs):
        launches.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(watcher.subprocess, "run", launch)
    for _ in range(3):
        assert watcher.supervise(root, ["fake"], delay=0, paper=True) == 2
    assert len(launches) == 2 and controller_resume.resume_count(local.store.db) == 3
    assert watcher.inspect(root, paper=True).reason == "paper_controller_restart_limit"


@pytest.mark.parametrize("obstacle", [
    "job", "experiment", "pending_search", "missing_dispatch", "missing_usage",
    "denied", "exhausted", "operator_stop", "stop_during_wait", "deadline", "calls", "tokens",
])
def test_uncertain_or_terminal_checkpoint_never_restarts(local, obstacle, monkeypatch):
    if obstacle == "calls":
        local.config.max_calls = 1
    if obstacle == "tokens":
        local.config.token_stop_threshold = 12
    if obstacle == "denied":
        local.cli.failures = 1
        local.cli.events[0] = {"type": "error", "message": "Authentication required"}
    if obstacle == "exhausted":
        local.cli.failures = 10

    def run(self):
        local.checkpoint(self)
        store = self.store
        if obstacle in {"denied", "exhausted"}:
            with pytest.raises(BackendError):
                ask(self)
        else:
            ask(self)
        if obstacle == "job":
            with store.db:
                store.db.execute("INSERT INTO jobs VALUES ('task', 'hash', 'running', 1, 1, 0, NULL)")
        if obstacle == "experiment":
            self.budget.reserve("experiment/pending", "experiment", {})
        if obstacle == "pending_search":
            store.set("research/literature/request/pending", {"started": True})
        if obstacle == "missing_usage":
            with store.db:
                store.db.execute("UPDATE live_operations SET tokens=NULL")
        if obstacle == "missing_dispatch":
            next((store.root / "model-ledger/claims").glob("*/dispatch.json")).unlink()
        if obstacle == "operator_stop":
            (store.root / ".no-auto-resume").touch()
        if obstacle == "stop_during_wait":
            local.clock.sleep = lambda _: (store.root / ".no-auto-resume").touch()
        if obstacle == "deadline":
            local.clock.time = lambda: store.get("live_deadline") - 0.5
        raise TimeoutError("transient fixture")

    monkeypatch.setattr(ResearchController, "run", run)
    with pytest.raises(TimeoutError):
        local.run()
    assert len(local.attempts) == 1
    assert len(local.cli.calls) == (4 if obstacle == "exhausted" else 1)
    assert controller_resume.resume_count(local.store.db) == 0


@pytest.mark.parametrize("error", [
    ValueError, BackendError, PermissionError, IntegrityError, FileNotFoundError, AmbiguousCall,
    KeyboardInterrupt, OSError,
])
def test_free_text_and_operator_interrupt_never_authorize_restart(local, monkeypatch, error):
    def run(self):
        local.checkpoint(self)
        raise error("connection refused, temporarily unavailable")

    monkeypatch.setattr(ResearchController, "run", run)
    with pytest.raises(error):
        local.run()
    assert len(local.attempts) == 1 and not local.waits


def test_changed_receipt_after_wait_blocks_replay(local, monkeypatch):
    def run(self):
        local.checkpoint(self)
        ask(self)
        raise BrokenPipeError("temporary service failure")

    monkeypatch.setattr(ResearchController, "run", run)
    folder = local.store.root / "model-ledger/claims"
    local.clock.sleep = lambda _: next(folder.glob("*/response.json")).unlink()
    with pytest.raises(IntegrityError):
        local.run()
    assert len(local.attempts) == len(local.cli.calls) == 1


def test_non_paper_controller_does_not_restart(tmp_path, monkeypatch):
    config = native_config(tmp_path)
    runs = []

    def run(self):
        self.store.set("live_spec_ref", self.store.put_json(self.config))
        runs.append(self)
        raise ConnectionResetError()

    monkeypatch.setattr(ResearchController, "run", run)
    with closing(Store(tmp_path / "campaign")) as store, pytest.raises(ConnectionResetError):
        live_pilot.run_prepared_live(store, config, SimpleNamespace(context=dict),
                                     SimpleNamespace(budget=Budget(store, config)),
                                     allow_live=True, executable=sys.executable, process_executor=MockCLI())
    assert len(runs) == 1
