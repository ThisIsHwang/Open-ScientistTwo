"""Offline operation recovery for existing papers, without Docker or Codex."""
from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.integrations.paperorchestra.cli import readonly_campaign
from scientisttwo.models import AgentResult
from scientisttwo.research.paper import MetaVerdict
from scientisttwo.revision.ledger import Ledger, verify_operations
from scientisttwo.store import IntegrityError, Store, digest


class Backend:
    synthetic = True

    def __init__(self):
        self.calls = []

    def invoke(self, role, inputs, schema):
        self.calls.append(role)
        return AgentResult(payload={"decision": "Refine", "reason": "Fixture"},
                           model="fixture", backend="fixture", synthetic=True,
                           usage={"input_tokens": 3, "output_tokens": 2})

    def experiment(self, code, seconds):
        self.calls.append("experiment")
        return dict(source=digest(code.encode()), ok=True, output={"results": [1]})


@pytest.fixture
def ledger(tmp_path):
    config = SimpleNamespace(model="fixture", campaign_seconds=60, model_seconds=20,
                             python_image="test-image", experiment_seconds=30,
                             token_stop_threshold=250, max_calls=6, max_experiments=2)
    with closing(Store(tmp_path / "campaign")) as store:
        yield Ledger(store, config, Backend())


def test_inspection_and_replay_never_reserve_or_extend_budget(ledger, monkeypatch):
    store = ledger.store
    assert verify_operations(store) == [] and store.get("live_deadline") is None
    review = ledger.ask("a", "paper_meta", {}, MetaVerdict)
    receipt = ledger.experiment("b", ledger.backend, "print(1)", {})
    store.set("live_deadline", 1.0)  # Expired budgets still allow reading existing evidence.
    ledger.replay = True
    monkeypatch.setattr(ledger.budget, "reserve", lambda *args: pytest.fail("offline reservation"))
    before = store.db.total_changes
    assert ledger.ask("a", "paper_meta", {}, MetaVerdict) == review
    assert ledger.experiment("b", ledger.backend, "print(1)", {}) == receipt
    with pytest.raises(IntegrityError, match="offline replay"):
        ledger.ask("new", "paper_meta", {}, MetaVerdict)
    with pytest.raises(IntegrityError, match="offline replay"):
        ledger.experiment("new", ledger.backend, "print(2)", {})
    assert [r["key"] for r in verify_operations(store)] == ["model/a/0", "experiment/b"]
    assert store.db.total_changes == before
    assert ledger.backend.calls == ["paper_meta", "experiment"]


@pytest.mark.parametrize("damage", ["request", "row", "status", "hash", "tokens", "result", "deadline"])
def test_corrupt_model_claim_blocks_recovery_before_dispatch(ledger, damage):
    ledger.ask("a", "paper_meta", {}, MetaVerdict)
    store = ledger.store
    with store.db:
        store.db.execute({
            "request": "DELETE FROM metadata WHERE key='request/model/a/0'",
            "row": "DELETE FROM live_operations",
            "status": "UPDATE live_operations SET status='running'",
            "hash": "UPDATE live_operations SET request_hash='unrelated'",
            "tokens": "UPDATE live_operations SET tokens=0",
            "result": "UPDATE live_operations SET result_ref=NULL",
            "deadline": "DELETE FROM metadata WHERE key='live_deadline'",
        }[damage])
    before = store.db.total_changes
    with pytest.raises(IntegrityError):
        Ledger(store, ledger.config, ledger.backend)
    assert store.db.total_changes == before
    assert ledger.backend.calls == ["paper_meta"]


@pytest.mark.parametrize("replay", [True, False])
def test_orphaned_request_never_creates_a_replacement_claim(ledger, replay):
    ledger.ask("a", "paper_meta", {}, MetaVerdict)
    ledger.replay = replay
    with ledger.store.db:
        ledger.store.db.execute("DELETE FROM live_operations")
    with pytest.raises(IntegrityError, match="Unknown completion"):
        ledger.ask("a", "paper_meta", {}, MetaVerdict)
    assert ledger.backend.calls == ["paper_meta"] and not ledger.budget.summary()


def test_recorded_failure_cannot_be_relabelled_as_a_retry(ledger, monkeypatch):
    def deny(*args):
        ledger.backend.calls.append("denied")
        raise BackendError("Unavailable")

    monkeypatch.setattr(ledger.backend, "invoke", deny)
    with pytest.raises(BackendError, match="Unavailable"):
        ledger.ask("a", "paper_meta", {}, MetaVerdict)
    row, = verify_operations(ledger.store)
    with pytest.raises(BackendError, match="Blocked Codex"):
        ledger.ask("a", "paper_meta", {}, MetaVerdict)
    receipt = ledger.store.json(row["result_ref"])
    changed = ledger.store.put_json(dict(receipt, retry="yes"))
    with ledger.store.db:
        ledger.store.db.execute("UPDATE live_operations SET result_ref=?", (changed,))
    with pytest.raises(IntegrityError):
        ledger.ask("a", "paper_meta", {}, MetaVerdict)
    assert ledger.backend.calls == ["denied"]


def test_unresolved_call_stops_other_work_in_same_process(ledger, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(ledger.backend, "invoke", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ledger.ask("a", "paper_meta", {}, MetaVerdict)
    with pytest.raises(IntegrityError, match="Unknown completion"):
        ledger.experiment("b", ledger.backend, "print(2)", {})
    with pytest.raises(IntegrityError, match="Unknown completion"):
        verify_operations(ledger.store)
    assert not ledger.backend.calls and len(ledger.budget.summary()) == 1


def test_retry_chain_resumes_without_spending_attempts_again(ledger, monkeypatch):
    invoke = ledger.backend.invoke

    def fail_once(*args):
        monkeypatch.setattr(ledger.backend, "invoke", invoke)
        raise BackendError("Codex reported a failed turn")

    monkeypatch.setattr("scientisttwo.revision.ledger.time.sleep", lambda _: None)
    monkeypatch.setattr(ledger.backend, "invoke", fail_once)
    answer = ledger.ask("a", "paper_meta", {}, MetaVerdict)
    recovered = Ledger(ledger.store, ledger.config, ledger.backend)
    assert recovered.ask("a", "paper_meta", {}, MetaVerdict) == answer
    assert ledger.backend.calls == ["paper_meta"]
    assert [r["status"] for r in verify_operations(ledger.store)] == ["failed", "success"]
    with ledger.store.db:
        ledger.store.db.execute("DELETE FROM live_operations WHERE key='model/a/0'")
        ledger.store.db.execute("DELETE FROM metadata WHERE key='request/model/a/0'")
    with pytest.raises(IntegrityError, match="attempts"):
        verify_operations(ledger.store)


def test_old_writer_epoch_can_be_inspected_but_cannot_supply_a_new_edit(ledger):
    store = ledger.store
    store.set("revision/input", store.put_json({"project": {"config": {"model": "gpt-6.3-astra"}}}))
    store.set("revision/versions", [store.put_json({"research/writer_models.py": "prior"})])
    request = dict(model="gpt-6.2-sol", role="draft_enhancer", inputs={},
                   schema=MetaVerdict.model_json_schema())
    operation = "model/edit/0"
    ledger.budget.reserve(operation, "model", request)
    store.set("request/" + operation, store.put_json(request))
    result = AgentResult(payload={"decision": "Refine", "reason": "Fixture"},
                         model=request["model"], backend="codex", synthetic=False,
                         usage={"input_tokens": 4, "output_tokens": 3, "cached_input_tokens": 1})
    ledger.budget.finish(operation, "success", result, 0, 7)
    with readonly_campaign(store.root) as inspection:
        row, = verify_operations(inspection)
    assert row["tokens"] == 7
    with pytest.raises(IntegrityError, match="changed"):
        ledger.ask("edit", "draft_enhancer", {}, MetaVerdict)
    assert not ledger.backend.calls


@pytest.mark.parametrize("changes", [{"ok": False}, {"source": "other"}, {"output": {}},
                                     {"timeout": True}, {"truncated": True}, {"code": 1}])
def test_corrupt_experiment_result_is_not_reused_or_rerun(ledger, changes):
    result = ledger.experiment("b", ledger.backend, "print(1)", {})
    ref = ledger.store.put_json(dict(result, **changes))
    with ledger.store.db:
        ledger.store.db.execute("UPDATE live_operations SET result_ref=?", (ref,))
    with pytest.raises(IntegrityError):
        verify_operations(ledger.store)
    with pytest.raises(IntegrityError):
        ledger.experiment("b", ledger.backend, "print(1)", {})
    assert ledger.backend.calls == ["experiment"]


@pytest.mark.parametrize("message,elapsed,eligible", [
    ("Codex invocation timed out. Response discarded.", 20.1, True),
    ("Codex invocation timed out. Response discarded.", 10, False),
    ("Codex invocation timeout. Response discarded.", 20.1, False),
    ("Codex invocation timed out. CLI diagnostic categories auth. Response discarded.", 20.1, False),
])
def test_operator_confirmation_preserves_failed_record_and_retry_budget(ledger, message, elapsed, eligible):
    from scientisttwo.revision.ledger import confirm_timeout

    store = ledger.store
    store.set("revision/input", store.put_json({"project": {"config": vars(ledger.config)}}))
    key = "model/old/0"
    # The earlier engine did not record effort for max-effort calls.
    request = dict(model="fixture", role="paper_meta", inputs={}, schema=MetaVerdict.model_json_schema())
    ledger.budget.reserve(key, "model", request)
    store.set("request/" + key, store.put_json(request))
    ledger.budget.finish(key, "failed", dict(retry=False, usage=None, reason_sha256=digest(message.encode())), elapsed)
    before, = verify_operations(store)
    deadline = store.get("live_deadline")
    with pytest.raises(BackendError):
        ledger.ask("old", "paper_meta", {}, MetaVerdict)
    with pytest.raises(IntegrityError):
        confirm_timeout(store, key + "1")
    if not eligible:
        with pytest.raises(IntegrityError):
            confirm_timeout(store, key)
        assert not ledger.backend.calls
        return
    confirm_timeout(store, key)
    recovered = Ledger(store, ledger.config, ledger.backend)
    with pytest.raises(IntegrityError, match="changed"):
        recovered.ask("old", "paper_meta", {"changed": 1}, MetaVerdict)
    result = recovered.ask("old", "paper_meta", {}, MetaVerdict)
    assert Ledger(store, ledger.config, ledger.backend).ask("old", "paper_meta", {}, MetaVerdict) == result
    first, second = verify_operations(store)
    assert first == before and second["key"] == "model/old/1" and second["status"] == "success"
    assert store.get("live_deadline") == deadline and ledger.backend.calls == ["paper_meta"]
    with pytest.raises(IntegrityError):
        confirm_timeout(store, key)
