"""Offline CLI dispatch and replay across an explicit reasoning change."""
from contextlib import closing
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError, CodexBackend, failure_diagnostic
from scientisttwo.process import ProcessResult
from scientisttwo.research.paper import MetaVerdict
from scientisttwo.revision.dispatch import confirm_limit, enable_high
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.store import IntegrityError, Store


@pytest.fixture
def local(tmp_path):
    calls = []
    def execute(argv, timeout, *, stdin):
        calls.append(next(x for x in argv if x.startswith("model_reasoning_effort=")))
        if len(calls) == 2:
            return ProcessResult(1, "", "usage limit", 1)
        Path(argv[argv.index("--output-last-message") + 1]).write_text('{"decision":"Refine","reason":"test"}')
        return ProcessResult(0, '{"type":"turn.completed","usage":{"input_tokens":3,"output_tokens":2}}', "", 1)

    config = SimpleNamespace(model="gpt-6.3-astra", campaign_seconds=60, model_seconds=3,
                             token_stop_threshold=250, max_calls=12)
    with closing(Store(tmp_path / "campaign")) as store:
        backend = CodexBackend(store.root, config.model, executor=execute, route_writing=True, allow_live=True)
        ledger = Ledger(store, config, backend)
        ledger.ask("before", "paper_meta", {}, MetaVerdict)
        with pytest.raises(BackendError, match="rate_or_usage_limit"):
            ledger.ask("work", "rebuttal_coder", {}, MetaVerdict)
        diagnostic = json.loads(failure_diagnostic("", "usage limit"))
        yield store, config, backend, calls, dict(operation="model/work/0", diagnostic=diagnostic)


def test_new_effort_reaches_cli_and_keeps_prior_calls(local, tmp_path):
    store, config, backend, calls, data = local
    rows = verify_operations(store)
    path = tmp_path / "limit.json"
    path.write_text(json.dumps(data))
    enable_high(store, rows)
    with pytest.raises(BackendError, match="Blocked"):
        Ledger(store, config, backend).ask("work", "rebuttal_coder", {}, MetaVerdict)
    confirm_limit(store, rows, path)
    for _ in range(2):
        ledger = Ledger(store, config, backend)
        for key, role in (("before", "paper_meta"), ("work", "rebuttal_coder"),
                          ("review", "experiment_critic"), ("draft", "draft_enhancer"), ("meta", "paper_meta")):
            assert ledger.ask(key, role, {}, MetaVerdict).decision == "Refine"
    assert calls == ['model_reasoning_effort="max"'] * 2 + ['model_reasoning_effort="high"'] * 4
    assert backend.effort_for_request("paper_meta", {}) == "max"
    assert verify_operations(store)[:2] == rows
    with store.db:
        store.db.execute("UPDATE live_operations SET seconds=seconds+1 WHERE key='model/before/0'")
    with pytest.raises(IntegrityError, match="effort boundary"):
        verify_operations(store)


@pytest.mark.parametrize("field,value", [
    ("operation", "model/before/0"), ("diagnostic_categories", ["auth"]),
    ("event_error_codes", ["insufficient_quota"]), ("stdout_sha256", "a"*64),
])
def test_bad_limit_receipt_cannot_reopen_calls(local, tmp_path, field, value):
    store, config, backend, calls, data = local
    target = data if field == "operation" else data["diagnostic"]
    target[field] = value
    path = tmp_path / "limit.json"
    path.write_text(json.dumps(data))
    with pytest.raises(IntegrityError):
        confirm_limit(store, verify_operations(store), path)
    with pytest.raises(BackendError, match="Blocked"):
        Ledger(store, config, backend).ask("work", "rebuttal_coder", {}, MetaVerdict)
    assert len(calls) == 2
