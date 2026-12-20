"""Direct paper dispatch with deterministic fake CLI events. No external services."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError, FixtureBackend, StructuredOutputCodec
from scientisttwo.integrations.paperorchestra.controller_writer import failed_writer_receipts
from scientisttwo.live.models import LiveSpec
from scientisttwo.live.runtime import AmbiguousCall, Budget, LiveBudgetExhausted
from scientisttwo.process import ProcessResult
from scientisttwo.research import codex_retry, live_pilot
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.paper import AblationFinding
from scientisttwo.research.paper_audit import _verify_tool_calls
from scientisttwo.research.policy import profile_updates
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_native_live_execution import native_config
from test_scientisttwo_v1 import PROBLEM
from test_study_media_relay import Answer


COMPLETED = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}
ERROR = {"type": "error", "message": "mock private transport text"}
KEY = "test/0/logical"


class MockCLI:
    def __init__(self):
        self.calls = []
        self.events = [ERROR, COMPLETED]
        self.failures = 1
        self.code = 0
        self.failed_output = None
        self.options = {}
        self.output = {"answer": "paid-once"}

    def __call__(self, argv, timeout, *, stdin, max_output_bytes):
        self.calls.append(stdin)
        path = Path(argv[argv.index("--output-last-message") + 1])
        events = list(self.events if len(self.calls) <= self.failures else [COMPLETED])
        if self.failed_output is not None:
            path.write_text(self.failed_output)
        if len(self.calls) > self.failures:
            output = self.output
            if json.loads(stdin)["role"] == "paper_alignment":
                (path.parent / "staged.json").write_bytes(canonical(output))
                output = {"artifact_sha256": digest(canonical(output))}
                events[:0] = [
                    {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "scientisttwo",
                                                          "tool": tool, "status": "completed"}}
                    for tool in ("read_file", "stage_artifact")
                ]
            path.write_bytes(canonical(output))
        return ProcessResult(self.code, "\n".join(map(json.dumps, events)), "", 0.05, **self.options)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    spec = native_config(tmp_path).model_dump()
    changes = profile_updates(problem=PROBLEM.model_copy(update={"metric": "process_seconds"}))
    workflow = changes.pop("workflow").model_dump()
    workflow.update(writer_backend="paperorchestra", compiler_image="sha256:" + "1" * 64)
    config = LiveSpec.model_validate({**spec, **changes, "workflow": workflow})
    store = Store(tmp_path / "campaign")
    cli = MockCLI()
    runner = SimpleNamespace(budget=Budget(store, config))

    def run(*, inputs=None, role="verify_limitations", key=KEY, schema=Answer):
        def one_role(self):
            self.store.set("live_spec_ref", self.store.put_json(self.config))
            return self.ask(key, role, inputs or {"evidence": "same"}, schema)

        monkeypatch.setattr(ResearchController, "run", one_role)
        return live_pilot.run_prepared_live(
            store, config, SimpleNamespace(context=dict), runner, allow_live=True,
            executable=sys.executable, process_executor=cli)

    try:
        yield SimpleNamespace(store=store, cli=cli, config=config, run=run, budget=runner.budget)
    finally:
        store.close()


def test_three_errors_then_tool_success_and_cache(campaign):
    c = campaign
    c.cli.failures = 3
    answer = c.run(role="paper_alignment")
    assert answer.answer == "paid-once"
    rows = c.budget.summary()
    assert [row["key"] for row in rows] == [f"model/{KEY}/{i}" for i in range(4)]
    assert [row["status"] for row in rows] == ["failed"] * 3 + ["success"]
    assert [row["tokens"] for row in rows] == [12] * 4
    assert len(c.cli.calls) == 4 and len(set(c.cli.calls)) == 1
    assert all(c.store.json(r["result_ref"])["retryable"] for r in rows[:3])
    completed = c.store.json(c.store.get("live_pilot_model_accounting"))
    assert completed["known_observed_tokens"] == 48 and completed["completed_receipts"] == 4
    assert _verify_tool_calls(c.store, c.config) == 1
    assert c.run(role="paper_alignment") == answer and len(c.cli.calls) == 4
    assert c.budget.summary() == rows
    for path in (c.store.root / "model-ledger/claims").glob("*/*.json"):
        assert "mock private transport text" not in path.read_text()
    c.store.set("events/" + rows[-1]["key"], c.store.put_json([]))
    with pytest.raises(IntegrityError):
        _verify_tool_calls(c.store, c.config)


def test_resume_uses_actual_wire_field_order_for_nested_schema(campaign):
    c = campaign
    c.cli.output = {"supported": True, "reason": "matched", "corrections": [],
                    "control_review": {"decision": "Accept", "reason": "valid", "confounds": []}}
    expected = c.run(schema=AblationFinding)
    stored = c.store.json(c.store.get("request/" + KEY))["schema"]
    original = AblationFinding.model_json_schema()
    assert original == stored and StructuredOutputCodec(stored).identity != StructuredOutputCodec(original).identity
    assert c.run(schema=AblationFinding) == expected
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    assert len(c.cli.calls) == 2
    ref = "events/model/" + KEY + "/1"
    events = c.store.json(c.store.get(ref))
    events[-1]["codec_identity"] = StructuredOutputCodec(stored).identity
    c.store.set(ref, c.store.put_json(events))
    with pytest.raises(IntegrityError):
        c.run(schema=AblationFinding)
    assert len(c.cli.calls) == 2


def test_failure_limit_persists_and_new_ordinal_is_rejected(campaign):
    c = campaign
    c.cli.failures = 20
    for _ in range(2):
        with pytest.raises(BackendError, match="retry limit"):
            c.run()
    assert len(c.cli.calls) == len(c.budget.summary()) == 4
    c.store.db.execute("UPDATE live_operations SET key=? WHERE key=?", (f"model/{KEY}/4", f"model/{KEY}/3"))
    with pytest.raises(IntegrityError):
        c.run()
    assert len(c.cli.calls) == 4


@pytest.mark.parametrize("bad", [
    [{"type": "error", "code": "insufficient_quota"}, COMPLETED],
    [{"type": "error", "message": "Content policy refusal"}, COMPLETED],
    [{"type": "error", "message": "Authentication required"}, COMPLETED],
    [{"type": "error", "message": "Invalid response schema"}, COMPLETED],
    [{"type": "turn.failed"}, COMPLETED],
    [ERROR, {"type": "item.completed", "item": {"type": "command_execution"}}, COMPLETED],
    [ERROR, {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "unknown"}}, COMPLETED],
    [ERROR, {"type": "unknown"}, COMPLETED],
    [ERROR, {"type": "turn.failed"}, COMPLETED],
])
def test_denials_and_protocol_violations_are_charged_once(campaign, bad):
    c = campaign
    c.cli.events = bad
    for _ in range(2):
        with pytest.raises(BackendError):
            c.run()
    assert len(c.cli.calls) == 1
    row, = c.budget.summary()
    assert row["tokens"] == 12 and not c.store.json(row["result_ref"])["retryable"]


@pytest.mark.parametrize("events", [[ERROR], [ERROR, COMPLETED, COMPLETED],
                                     [ERROR, {"type": "turn.completed", "usage": {"input_tokens": 0}}]])
def test_unknown_cost_blocks_later_dispatch(campaign, events):
    c = campaign
    c.cli.events = events
    with pytest.raises(BackendError):
        c.run()
    assert not c.store.json(c.store.get("live_pilot_model_accounting"))["usage_complete"]
    with pytest.raises(IntegrityError):
        c.run(key="different")
    assert len(c.cli.calls) == 1


@pytest.mark.parametrize("limit", ["max_calls", "token_stop_threshold"])
def test_failed_cli_count_and_tokens_constrain_retry(campaign, limit):
    c = campaign
    setattr(c.config, limit, 1 if limit == "max_calls" else 12)
    with pytest.raises(LiveBudgetExhausted):
        c.run()
    assert len(c.cli.calls) == 1 and c.budget.summary()[0]["tokens"] == 12


@pytest.mark.parametrize("option", [{"timed_out": True}, {"stdout_truncated": True},
                                    {"stderr_truncated": True}, {"limit_exceeded": "capture"}])
def test_timeout_or_truncation_prevents_retry(campaign, option):
    c = campaign
    c.cli.options = option
    with pytest.raises(BackendError):
        c.run()
    assert len(c.cli.calls) == 1


@pytest.mark.parametrize("output", ["{", '{"unexpected":1}', '{"answer":1}'])
def test_failed_event_does_not_hide_malformed_answer(campaign, output):
    c = campaign
    c.cli.failed_output = output
    with pytest.raises(BackendError):
        c.run()
    assert len(c.cli.calls) == 1 and c.budget.summary()[0]["tokens"] == 12


def test_nonzero_cli_with_known_usage_is_charged_without_retry(campaign):
    c = campaign
    c.cli.code = 1
    c.cli.events = [{"type": "error", "code": "connection_error"}, COMPLETED]
    with pytest.raises(BackendError):
        c.run()
    assert len(c.cli.calls) == 1 and c.budget.summary()[0]["tokens"] == 12


def test_completed_error_discards_raw_answer_and_retries_once(campaign):
    c = campaign
    c.cli.failed_output = '{"answer":"ignored"}'
    c.cli.events = [{"type": "error", "code": "connection_error"}, COMPLETED]
    assert c.run().answer == "paid-once" and len(c.cli.calls) == 2
    assert [row["tokens"] for row in c.budget.summary()] == [12, 12]


def test_domain_validation_never_retried(campaign):
    c = campaign
    c.cli.failures = 0
    c.cli.output = {"invalid": "schema"}
    with pytest.raises(BackendError):
        c.run()
    assert len(c.cli.calls) == 1 and c.budget.summary()[0]["tokens"] == 12


def interrupt_after_failure(c, monkeypatch):
    reserve = c.budget.reserve

    def interrupt(key, kind, request):
        if key.endswith("/1"):
            raise KeyboardInterrupt
        return reserve(key, kind, request)

    with monkeypatch.context() as patch:
        patch.setattr(c.budget, "reserve", interrupt)
        with pytest.raises(KeyboardInterrupt):
            c.run()
    assert len(c.cli.calls) == 1


def test_interrupted_between_attempts_and_changed_request(campaign, monkeypatch):
    c = campaign
    interrupt_after_failure(c, monkeypatch)
    original = c.store.get("request/" + KEY)
    with pytest.raises(IntegrityError, match="request changed"):
        c.run(inputs={"evidence": "different"})
    assert c.store.get("request/" + KEY) == original and len(c.cli.calls) == 1
    assert c.run().answer == "paid-once" and len(c.cli.calls) == 2


@pytest.mark.parametrize("damage", ["dispatch", "response", "claim", "cost", "gap", "status", "missing"])
def test_missing_or_changed_receipts_cannot_authorize_resume(campaign, monkeypatch, damage):
    c = campaign
    interrupt_after_failure(c, monkeypatch)
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    if damage == "missing":
        (folder / "dispatch.json").unlink()
    elif damage in {"cost", "gap", "status"}:
        update = {"cost": "tokens=0", "gap": "key='model/other/1'", "status": "status='running'"}[damage]
        c.store.db.execute("UPDATE live_operations SET " + update)
    else:
        path = folder / (damage + ".json")
        info = json.loads(path.read_text())
        if damage == "dispatch":
            info["observed_tokens"] += 1
        elif damage == "claim":
            info["request"]["role"] = "critic"
        else:
            info["process"]["stderr"] = "{}"
        path.write_bytes(canonical(info))
    with pytest.raises((IntegrityError, AmbiguousCall)):
        c.run()
    assert len(c.cli.calls) == 1


def test_crash_between_success_and_cache_never_pays_twice(campaign, monkeypatch):
    c = campaign
    c.cli.failures = 0
    original = c.store.cache

    def crash(key, *args):
        if key == "live-agent/" + KEY:
            raise KeyboardInterrupt
        return original(key, *args)

    with monkeypatch.context() as patch:
        patch.setattr(c.store, "cache", crash)
        with pytest.raises(KeyboardInterrupt):
            c.run()
    assert c.run().answer == "paid-once" and len(c.cli.calls) == 1


def test_interrupted_cli_never_redispatched(campaign, monkeypatch):
    c = campaign
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(MockCLI, "__call__", interrupt)
        with pytest.raises(KeyboardInterrupt):
            c.run()
    with pytest.raises(AmbiguousCall):
        c.run()
    assert not c.cli.calls
    assert c.budget.summary()[0]["status"] == "running"


def test_unchanged_deadline_prevents_new_attempt(campaign, monkeypatch):
    c = campaign
    interrupt_after_failure(c, monkeypatch)
    deadline = c.store.get("live_deadline")
    monkeypatch.setattr("time.time", lambda: deadline + 1)
    with pytest.raises(LiveBudgetExhausted):
        c.run()
    assert len(c.cli.calls) == 1 and c.store.get("live_deadline") == deadline


def test_recovered_writer_call_still_counts_as_one_discarded_response(campaign):
    c = campaign
    name = "draft/manuscript/upstream/0001"
    inputs = {"prompt": "render", "upstream_role": "outline"}
    c.run(role="paperorchestra_model", key=name, inputs=inputs)
    inventory = {"upstream_role": "outline", "upstream_prompt_sha256": digest(b"render")}
    c.store.set("paperorchestra-evidence-inventory/" + name, c.store.put_json(inventory))
    records = failed_writer_receipts(c.store, "draft/manuscript")
    assert len(records) == 1 and records[0]["response_ref"] == c.budget.summary()[-1]["result_ref"]


def test_recovery_never_granted_to_other_transports(campaign):
    c = campaign
    assert codex_retry.enabled(c.store, c.config)
    c.config.development.adapter = "bundled-pilot"
    assert not codex_retry.enabled(c.store, c.config)
    c.config.development.adapter = "csv"
    c.store.set("live_pilot_options_ref", "pilot")
    assert not codex_retry.enabled(c.store, c.config)
    synthetic = FixtureBackend(lambda *_: {})
    synthetic.executor = SimpleNamespace(paper_attempts=object())
    controller = ResearchController(c.store, c.config, SimpleNamespace(context=dict), synthetic,
                                    None, literature_transport=object())
    assert controller.paper_attempts is None
