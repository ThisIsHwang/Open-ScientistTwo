"""Local, response-only revision deadlines. No model or service is needed."""

from contextlib import closing
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError, CodexBackend
from scientisttwo.live.runtime import LiveBudgetExhausted
from scientisttwo.process import ProcessResult, run_process
from scientisttwo.research.paper import MetaVerdict
from scientisttwo.revision import ledger as revision
from scientisttwo.store import IntegrityError, Store


START = '{"type":"thread.started"}\n{"type":"turn.started"}\n'


def timeout(stdout=START, stderr="", **kwargs):
    return ProcessResult(-signal.SIGKILL, stdout, stderr, 1, timed_out=True, **kwargs)


def test_only_confirmed_empty_local_turns(tmp_path):
    output = tmp_path / "response.json"

    def safe(raw, reaped=(42,)):
        return revision._empty_turn(raw, reaped, output)

    assert safe(timeout())
    assert safe(timeout(START + '{"type":"error","message":"Reconnecting... 1/5"}\n'))
    assert not safe(timeout(), ())
    assert not safe(timeout(stderr="permission denied"))
    assert not safe(timeout(stderr="usage limit reached"))
    assert not safe(timeout(stderr="billing status unknown"))
    assert not safe(timeout(stdout_truncated=True))
    assert not safe(timeout(limit_exceeded="process output"))
    for tail in ["invalid", '{"type":"turn.failed"}', '{"type":"error","message":"authentication failed"}',
                 '{"type":"item.completed","item":{"type":"agent_message","text":"partial"}}',
                 '{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":2}}',
                 '{"type":"item.started","item":{"type":"command_execution"}}',
                 '{"type":"error","message":"Reconnecting... 1/5","extra":"quota exceeded"}']:
        assert not safe(timeout(START + tail))
    output.write_text("partial")
    assert not safe(timeout())
    output.unlink()
    output.symlink_to("missing")
    assert not safe(timeout())


@pytest.fixture
def local(tmp_path, monkeypatch):
    calls = tmp_path / "calls"
    command = tmp_path / "fixture"
    command.write_text(f"""#!{sys.executable}
import os, pathlib, sys, time
sys.stdin.read()
calls = pathlib.Path({str(calls)!r})
if not calls.exists():
    calls.write_text(str(os.getpid()))
    print({START!r}, end="", flush=True)
    time.sleep(15)
else:
    calls.write_text("retried")
    pathlib.Path(sys.argv[sys.argv.index("--output-last-message") + 1]).write_text(
        '{{"decision":"Refine","reason":"fixture"}}')
    print('{{"type":"turn.completed","usage":{{"input_tokens":3,"output_tokens":2}}}}')
""")
    command.chmod(0o700)
    config = SimpleNamespace(model="fixture", campaign_seconds=60, model_seconds=3,
                             token_stop_threshold=250, max_calls=6)
    monkeypatch.setattr(revision.time, "sleep", lambda _: None)
    with closing(Store(tmp_path / "campaign")) as store:
        backend = CodexBackend(store.root, config.model, executable=str(command), allow_live=True)
        yield store, config, backend, calls


def test_reaped_turn_consumes_call_and_can_replay_without_rerunning(local):
    store, config, backend, calls = local
    ledger = revision.Ledger(store, config, backend)
    assert ledger.ask("a", "paper_meta", {}, MetaVerdict).decision == "Refine"
    assert backend.executor is run_process and calls.read_text() == "retried"
    failed, success = revision.verify_operations(store)
    receipt = store.json(failed["result_ref"])
    assert receipt["retry"] and receipt["usage"] is None
    assert (failed["key"], success["key"], success["tokens"]) == ("model/a/0", "model/a/1", 5)
    assert failed["request_hash"] == success["request_hash"]
    assert json.loads((store.root / "status.json").read_text())["unknown_usage"] == 1
    with pytest.raises(ProcessLookupError):
        os.killpg(receipt["cancelled_group"], 0)
    Path(backend.executable).unlink()
    assert revision.Ledger(store, config, backend).ask("a", "paper_meta", {}, MetaVerdict).decision == "Refine"
    corrupt = store.put_json(dict(receipt, cancelled_group=receipt["cancelled_group"] + 1))
    with store.db:
        store.db.execute("UPDATE live_operations SET result_ref=? WHERE key='model/a/0'", (corrupt,))
    with pytest.raises(IntegrityError, match="cancellation"):
        revision.verify_operations(store)


def test_timeout_does_not_extend_call_budget(local):
    store, config, backend, calls = local
    config.max_calls = 1
    for _ in range(2):
        with pytest.raises(LiveBudgetExhausted):
            revision.Ledger(store, config, backend).ask("a", "paper_meta", {}, MetaVerdict)
    assert calls.read_text().isdigit() and len(revision.verify_operations(store)) == 1


def test_bare_timeout_hash_is_never_authority_to_retry(local):
    store, config, backend, _ = local
    calls = []

    def unconfirmed(*args, **kwargs):
        calls.append(1)
        return timeout()

    backend.executor = unconfirmed
    with pytest.raises(BackendError, match="timed out"):
        revision.Ledger(store, config, backend).ask("a", "paper_meta", {}, MetaVerdict)
    backend.executor = run_process
    with pytest.raises(BackendError, match="Blocked Codex"):
        revision.Ledger(store, config, backend).ask("a", "paper_meta", {}, MetaVerdict)
    row, = revision.verify_operations(store)
    assert len(calls) == 1 and store.json(row["result_ref"])["retry"] is False
