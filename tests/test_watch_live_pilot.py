"""Use synthetic receipts and a local runner to exercise recovery without inference."""

import fcntl
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from scientisttwo.backends import CodexBackend
from scientisttwo.research.live_pilot import DirectPilotExecutor
from test_live_pilot import setup
import test_study_media_relay as relay_tests

fake_cli = relay_tests.fake_cli
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def watcher(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("watch_live_pilot")


@pytest.fixture
def pilot(tmp_path, fake_cli):
    store, config, _, runner, _ = setup(tmp_path)
    (store.root / ".campaign.lock").touch()
    store.set("live_pilot_launch_ref", store.put_json({"example": "synthetic"}))
    store.set("live_state", {"status": "interrupted", "stage": "draft"})
    store.set("live_backend", {"backend": "codex", "model": config.model, "synthetic": False})
    runner.budget.remaining()
    deadline = store.get("live_deadline")
    direct = DirectPilotExecutor(store.root / "model-ledger", config, deadline,
                                 executable=fake_cli[0], allow_live=True)
    runner.budget.reserve("model/example/0", "model", {})
    backend = CodexBackend(store.root / "agent", config.model, allow_live=True, timeout=30, executor=direct)
    response = backend.invoke("critic", {}, relay_tests.Answer)
    runner.budget.finish("model/example/0", "success", response, 0.1, 12)
    try:
        yield store
    finally:
        store.close()


def test_watch_uses_lock_and_never_resumes_busy_or_finished_work(watcher, pilot):
    with (pilot.root / ".campaign.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert watcher.inspect(pilot.root).action == "active"
    assert watcher.inspect(pilot.root).action == "resume"
    pilot.set("live_state", {"status": "complete"})
    assert watcher.supervise(pilot.root, ["must-not-run"], delay=0) == 0


@pytest.mark.parametrize("problem", [
    "unknown_receipt", "pending_call", "mismatched_tokens", "deadline", "frozen", "blocked", "operator_stop"
])
def test_no_retry_with_uncertain_or_terminal_state(watcher, pilot, problem):
    if problem == "unknown_receipt":
        next((pilot.root / "model-ledger/claims").glob("*/dispatch.json")).unlink()
    elif problem == "pending_call":
        with pilot.db:
            pilot.db.execute("UPDATE live_operations SET status='running' WHERE kind='model'")
    elif problem == "mismatched_tokens":
        with pilot.db:
            pilot.db.execute("UPDATE live_operations SET tokens=0")
    elif problem == "deadline":
        pilot.set("live_deadline", time.time() - 1)
    elif problem == "frozen":
        pilot.set("live_frozen", {"id": "chosen"})
    elif problem == "blocked":
        pilot.set("live_state", {"status": "blocked", "outcome": "invalid_agent_output"})
    else:
        (pilot.root / ".no-auto-resume").touch()
    assert watcher.inspect(pilot.root).action == "hold"


def test_clean_restart_preserves_completed_work_and_deadline(watcher, pilot, fake_cli):
    deadline = pilot.get("live_deadline")
    code = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    db.execute("UPDATE metadata SET value=? WHERE key='live_state'", ('{"status":"complete"}',))
"""
    command = [sys.executable, "-c", code, str(pilot.root / "campaign.sqlite")]
    assert watcher.supervise(pilot.root, command, delay=0) == 0
    assert pilot.get("live_deadline") == deadline
    assert pilot.get("live_state")["status"] == "complete"
    assert len(fake_cli[1].read_text().splitlines()) == 1


def test_repeated_no_progress_stops(watcher, pilot, monkeypatch):
    attempts = []

    def fail(command, **kwargs):
        attempts.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(watcher.subprocess, "run", fail)
    assert watcher.supervise(pilot.root, ["fake"], delay=0) == 2
    assert attempts == [["fake"]] * 3


def test_legacy_wrapper_forwards_stdin_and_enforces_effort(tmp_path, monkeypatch):
    cli = tmp_path / "codex"
    cli.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps([sys.argv[1:], sys.stdin.read()]))\n")
    cli.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    wrapper = str(SCRIPTS / "codex-max")
    args = ["--ignore-user-config", "--model", "fixture", "--sandbox", "read-only", "-"]
    result = subprocess.run([wrapper, "exec", *args], input="test", capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [["exec", "-c", 'model_reasoning_effort="max"', *args], "test"]
    assert subprocess.run([wrapper, "exec", "-c", 'model_reasoning_effort="low"']).returncode == 2

def test_native_paper_watcher_requires_opt_in_and_resolved_search(watcher, pilot):
    assert watcher.inspect(pilot.root, paper=True).action == "hold"
    pilot.set("live_pilot_launch_ref", None)
    pilot.set("paper/protocol", pilot.put_json({"fixture": True}))
    assert watcher.inspect(pilot.root).action == "hold"
    assert watcher.inspect(pilot.root, paper=True).action == "hold"
    pilot.set("live_state", {"status": "blocked", "reason": "connection reset"})
    assert watcher.inspect(pilot.root, paper=True).action == "hold"
    pilot.set("live_state", {"status": "running", "stage": "draft"})
    assert watcher.inspect(pilot.root, paper=True).reason == "missing_live_spec"
    pilot.set("research/literature/request/example", {"started": "fixture"})
    assert watcher.inspect(pilot.root, paper=True).reason == "literature_request_uncommitted"
    pilot.set("live_state", {"status": "complete", "outcome": "no_successful_idea"})
    assert watcher.inspect(pilot.root, paper=True).action == "done"
