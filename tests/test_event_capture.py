"""Offline subprocess and ledger regression tests. No paid service."""
import json
import sys

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.research import codex_retry, live_pilot, observer
from scientisttwo.research.event_capture import ToolEventCapture
from scientisttwo.store import IntegrityError
from test_local_codex_retries import campaign as campaign, KEY


def script(c, first):
    c.config.call_seconds = 30
    cmd = c.store.root.parent / "local-cli"
    cmd.write_text("#!" + sys.executable + "\nfirst=" + repr(first) + "\n" + '''
import sys, json, hashlib, pathlib
cmd=pathlib.Path(sys.argv[0])
count=cmd.with_suffix('.count')
n=int(count.read_text()) if count.exists() else 0
count.write_text(str(n+1))
sys.stdin.read()
out=pathlib.Path(sys.argv[sys.argv.index('--output-last-message')+1])
def emit(**event):
    print(json.dumps(event))
def tool(name, result='ok'):
    emit(type='item.completed',item=dict(type='mcp_tool_call',server='scientisttwo',tool=name,
        status='completed',result=result))
if not n and first=='large':
    for i in range(42): tool('read_file','PRIVATE'*150000)
elif first=='always' or (not n and first=='overflow'):
    for i in range(20): tool('read_file')
elif not n and first=='malformed':
    print('not-json')
tool('read_file')
artifact=b'{"answer":"checked"}'
(out.parent/'staged.json').write_bytes(artifact)
out.write_text(json.dumps(dict(artifact_sha256=hashlib.sha256(artifact).hexdigest())))
tool('stage_artifact')
emit(type='turn.completed',usage=dict(input_tokens=3,output_tokens=4))
''')
    cmd.chmod(0o700)
    return cmd


def test_streamed_tool_events_beyond_40_mib_keep_usage_and_trace(campaign):
    c = campaign
    cmd = script(c, "large")
    assert c.run(role="paper_alignment", executable=cmd).answer == "checked"
    assert cmd.with_suffix(".count").read_text() == "1"
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    d = json.loads((folder / "dispatch.json").read_text())
    info = d["cli_diagnostics"]
    assert d["observed_tokens"] == 7 and info["original_process"]["stdout_bytes"] > 40*1024**2
    assert not info["original_process"]["stdout_truncated"]
    assert info["paper_harness"]["tools"] == ["read_file"] * 43 + ["stage_artifact"]
    assert "PRIVATE" not in (folder / "response.json").read_text()
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("mode", ["overflow", "always"])
def test_projected_overflow_only_retries_complete_charged_workspace(campaign, monkeypatch, mode):
    c = campaign
    cmd = script(c, mode)
    monkeypatch.setattr(ToolEventCapture, "COMPACT_LIMIT", 900)
    monkeypatch.setattr(live_pilot.relay, "OUTPUT_LIMIT", 900)
    if mode == "always":
        with pytest.raises(BackendError, match="retry limit"):
            c.run(role="paper_alignment", executable=cmd)
        assert len(c.budget.summary()) == 4
    else:
        assert c.run(role="paper_alignment", executable=cmd).answer == "checked"
        assert len(c.budget.summary()) == 2
        live_pilot.paper_dispatches(c.store, c.config, completed=True)
    assert all(row["tokens"] == 7 for row in c.budget.summary())


def test_uncertain_cost_observable_but_never_grants_redispatch(campaign):
    c = campaign
    cmd = script(c, "malformed")
    with pytest.raises(BackendError):
        c.run(role="paper_alignment", executable=cmd)
    rows = codex_retry._attempt_rows(c.store, KEY)
    request = c.store.json(c.store.get("request/" + KEY))
    proof = codex_retry._check_rows(c.store, request, rows)
    assert not proof["retryable"] and proof["observed_tokens"] is None
    with pytest.raises(IntegrityError):
        c.run(role="paper_alignment", executable=cmd)
    assert cmd.with_suffix(".count").read_text() == "1"


def test_observer_recovers_and_publishes_terminal_state_even_on_error(campaign):
    c = campaign
    c.store.set("live_state", {"stage": "draft", "status": "running"})
    states = iter([True, True, False, False])
    results = []
    def audit():
        if len(results) in (0, 2):
            raise IntegrityError("private detail")
        return "checked"
    observer.observe(c.store.root, lambda: next(states), audit, results.append, sleep=lambda _: None)
    assert results[0]["audit_error"] == "IntegrityError"
    assert results[1]["audit"] == "checked"
    assert results[2]["state"] == results[3]["state"] == "controller_exited"
    assert "private detail" not in str(results)


def test_observer_retries_liveness_and_publication_then_gets_fresh_exit_retries(campaign):
    states = iter([None, True, True, True, False, False])
    results, delays = [], []

    def alive():
        value = next(states)
        if value is None:
            raise FileNotFoundError("private pid path")
        return value

    def publish(data):
        results.append(dict(data))
        if 2 <= len(results) <= 5:
            raise ValueError("private output")

    end = observer.observe(campaign.store.root, alive, lambda: "checked", publish, sleep=delays.append)
    assert results[0] == dict(controller=None, state="unavailable", liveness_error="FileNotFoundError")
    assert end == results[-1] and end["controller"] is False and end["audit"] == "checked"
    assert len(results) == 6 and delays == [1, 2, 4, 4, 4]
    assert "private" not in str(results)


def test_observer_limits_terminal_publication_retries(campaign):
    delays = []

    def broken(_):
        raise OSError("private output")

    end = observer.observe(campaign.store.root, lambda: False, lambda: None, broken, sleep=delays.append)
    assert end["publish_error"] == "OSError" and delays == [1, 2, 4]
    assert "private" not in str(end)
