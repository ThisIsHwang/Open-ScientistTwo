import signal

import pytest

from scientisttwo.process import ProcessResult, UNBOUNDED_OPERATION
from scientisttwo.research.codex_retry import _APPROVAL_ADVISORY
from scientisttwo.revision import ledger


def test_advisory_on_real_deadline_needs_verified_group_and_no_output(tmp_path, monkeypatch):
    raw = ProcessResult(-signal.SIGKILL, '{"type":"turn.started"}\n', _APPROVAL_ADVISORY,
                        5400.1, timed_out=True)
    response = tmp_path / "response"
    args = ["codex", "--output-last-message", str(response)]
    reaped = []

    def run(*args, on_timeout_reaped, **kwargs):
        for pgid in reaped:
            on_timeout_reaped(pgid)
        return raw

    monkeypatch.setattr(ledger, "run_process", run)
    assert ledger._local_execution(args, 5400, stdin="") is raw
    reaped.append(12345)
    with pytest.raises(ledger._CancelledTurn):
        ledger._local_execution(args, 5400, stdin="")
    for timeout in (5401, UNBOUNDED_OPERATION):
        assert ledger._local_execution(args, timeout, stdin="") is raw
    raw.stderr += "permission denied"
    assert ledger._local_execution(args, 5400, stdin="") is raw
    raw.stderr = _APPROVAL_ADVISORY
    response.write_text("partial")
    assert ledger._local_execution(args, 5400, stdin="") is raw


def test_reconnect_watch_reaps_local_group_and_stops_after_three_retries(tmp_path, monkeypatch):
    import os
    import sys
    from contextlib import closing
    from types import SimpleNamespace

    from scientisttwo.backends import CodexBackend
    from scientisttwo.research.paper import MetaVerdict
    from scientisttwo.revision import progress
    from scientisttwo.store import Store

    command = tmp_path / "offline-cli"
    command.write_text(f"""#!{sys.executable}
import sys, time
sys.stdin.read()
print('{{"type":"thread.started"}}')
print('{{"type":"turn.started"}}')
for n in (1, 2):
    print('{{"type":"error","message":"Reconnecting... %d/5"}}' % n, flush=True)
time.sleep(15)
""")
    command.chmod(0o700)
    monkeypatch.setattr(progress, "GRACE", 0.1)
    monkeypatch.setattr(ledger.time, "sleep", lambda _: None)
    cfg = SimpleNamespace(model="fixture", campaign_seconds=60, model_seconds=6,
                          token_stop_threshold=250, max_calls=10)
    with closing(Store(tmp_path / "campaign")) as store:
        backend = CodexBackend(store.root, cfg.model, executable=str(command), allow_live=True)
        with pytest.raises(ledger._CancelledTurn):
            ledger.Ledger(store, cfg, backend).ask("meta", "paper_meta", {}, MetaVerdict)
        rows = ledger.verify_operations(store)
        assert len(rows) == 4 and len({r["request_hash"] for r in rows}) == 1
        for r in rows:
            receipt = store.json(r["result_ref"])
            assert r["status"] == "failed" and r["seconds"] < cfg.model_seconds
            assert receipt["retry"] and receipt["usage"] is None
            with pytest.raises(ProcessLookupError):
                os.killpg(receipt["cancelled_group"], 0)
        with pytest.raises(ledger.BackendError, match="exhausted"):
            ledger.Ledger(store, cfg, backend).ask("meta", "paper_meta", {}, MetaVerdict)
        assert ledger.verify_operations(store) == rows


def test_open_watch_never_cancels_silence_or_partial_output(tmp_path, monkeypatch):
    from scientisttwo.revision import progress
    monkeypatch.setattr(progress, "GRACE", 0)
    path = tmp_path / "response"
    watch = progress.Watch(tmp_path, "x", path)
    start = b'{"type":"thread.started"}\n{"type":"turn.started"}\n'
    notices = b'{"type":"error","message":"Reconnecting... 1/5"}\n' * 2
    for stdout in (b"", start, start + notices + b'{"type":"item.started"}\n'):
        assert not watch((len(stdout), 0), stdout, b"")
    data = start + notices
    path.write_bytes(b"partial")
    assert not watch((len(data), 0), data, b"")
    path.unlink()
    assert watch((len(data), 0), data, b"")
    assert not watch((len(data), 6), data, b"denied")
