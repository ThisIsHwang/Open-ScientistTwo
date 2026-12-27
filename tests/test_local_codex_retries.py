"""Direct paper dispatch with deterministic fake CLI events. No external services."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError, FixtureBackend, StructuredOutputCodec
from scientisttwo.integrations.paperorchestra.controller_writer import failed_writer_receipts
from scientisttwo.live.runtime import AmbiguousCall, Budget, LiveBudgetExhausted
from scientisttwo.process import ProcessResult
from scientisttwo.research import codex_retry, live_pilot
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.paper import AblationFinding
from scientisttwo.research.paper_audit import _verify_tool_calls
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_native_live_execution import paper_config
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
        self.stderr = ""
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
        return ProcessResult(self.code, "\n".join(map(json.dumps, events)), self.stderr, 0.05, **self.options)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    config = paper_config(tmp_path)
    store = Store(tmp_path / "campaign")
    cli = MockCLI()
    runner = SimpleNamespace(budget=Budget(store, config))

    def run(*, inputs=None, role="verify_limitations", key=KEY, schema=Answer,
            executable=None, allow_timeout_retries=False, validator=None):
        def one_role(self):
            self.store.set("live_spec_ref", self.store.put_json(self.config))
            return self.ask(key, role, inputs or {"evidence": "same"}, schema, validator=validator)

        monkeypatch.setattr(ResearchController, "run", one_role)
        return live_pilot.run_prepared_live(
            store, config, SimpleNamespace(context=dict), runner, allow_live=True,
            allow_timeout_retries=allow_timeout_retries,
            **({"executable": str(executable)} if executable else
               {"executable": sys.executable, "process_executor": cli}))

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


def test_uncertified_timeout_reports_unknown_usage_without_enabling_a_retry(campaign):
    c = campaign
    secret = "private-connection-details"
    c.cli.events = [
        {"type": "thread.started"}, {"type": "turn.started"},
        {"type": "error", "message": "Reconnecting… 1/5 " + secret},
        {"type": "error", "message": "Idle timeout waiting for SSE " + secret},
        {"type": "error", "message": secret},
    ]
    c.cli.options = {"timed_out": True}
    c.cli.code = -9
    with pytest.raises(BackendError) as caught:
        c.run(allow_timeout_retries=True)
    message = str(caught.value)
    assert "invocation timeout" in message and "token usage is unknown" in message
    assert "capture" not in message and "cancelled" not in message
    row, = c.budget.summary()
    failure = c.store.json(row["result_ref"])
    assert failure["error"] == message and row["tokens"] is None
    assert not any(failure[key] for key in ("retryable", "timeout", "usage_known"))
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    dispatch = json.loads((folder / "dispatch.json").read_text())
    diagnostics = dispatch["cli_diagnostics"]
    assert dispatch["timed_out"] and dispatch["returncode"] == 125
    assert diagnostics["original_process"]["code"] == -9 and "paper_timeout" not in diagnostics
    assert diagnostics["timeout_error_counts"] == {
        "reconnect": 1, "idle_timeout": 1, "stream_ended": 0, "unknown": 1,
    }
    assert secret not in message + json.dumps(dispatch) + (folder / "response.json").read_text()
    with pytest.raises(IntegrityError):
        c.run(allow_timeout_retries=True)
    assert len(c.cli.calls) == 1


@pytest.mark.parametrize("completed", [True, False])
def test_usage_limit_is_distinct_from_local_capture_and_known_cost(campaign, completed):
    c = campaign
    c.cli.events = [{"type": "error", "code": "insufficient_quota", "message": "private-quota"}]
    if completed:
        c.cli.events.append(COMPLETED)
    with pytest.raises(BackendError) as caught:
        c.run(allow_timeout_retries=True)
    message = str(caught.value)
    assert "rate_or_usage_limit" in message and "rate or usage limit" in message
    assert ("token usage is unknown" in message) is not completed
    assert ("failed event" in message) is completed
    assert "capture" not in message and "private-quota" not in message
    row, = c.budget.summary()
    assert row["tokens"] == (12 if completed else None)
    assert not c.store.json(row["result_ref"])["retryable"]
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


@pytest.mark.parametrize("completed", [True, False])
def test_actual_relay_overflow_is_visible_even_with_missing_usage(campaign, completed):
    from scientisttwo.studies.media_relay import OUTPUT_LIMIT

    c = campaign
    c.cli.failed_output = "x" * (OUTPUT_LIMIT + 1)
    c.cli.events = [COMPLETED] if completed else [{"type": "turn.started"}]
    with pytest.raises(BackendError) as caught:
        c.run(allow_timeout_retries=True)
    assert "relay byte limit" in str(caught.value)
    assert ("token usage is unknown" in str(caught.value)) is not completed
    row, = c.budget.summary()
    assert row["tokens"] == (12 if completed else None)
    assert len(c.cli.calls) == 1 and not c.store.json(row["result_ref"])["retryable"]
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    receipt = json.loads((folder / "dispatch.json").read_text())
    assert receipt["cli_diagnostics"]["structured_response_overflow"] is True
    assert json.loads((folder / "response.json").read_text())["response"] is None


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


def response_turn(campaign, stderr, *, error=None, answer=None):
    cli = campaign.cli
    cli.failed_output = json.dumps(answer or {"answer": "discarded"})
    cli.events = [
        {"type": "thread.started"}, {"type": "turn.started"},
        error or {"type": "error", "message": "Reconnecting... 1/5"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": cli.failed_output}},
        COMPLETED,
    ]
    cli.stderr = stderr


@pytest.mark.parametrize("stderr", ["logging started", "retry in 429 milliseconds", ""])
def test_completed_reconnect_never_reuses_a_discarded_answer(campaign, stderr):
    c = campaign
    error = {"type": "error", "message": "Reconnecting... 1/5"}
    if not stderr:
        error["item"] = None
    response_turn(c, stderr, error=error)
    assert c.run().answer == "paid-once"
    assert len(c.cli.calls) == 2 and len(set(c.cli.calls)) == 1
    assert c.run().answer == "paid-once" and len(c.cli.calls) == 2
    first, last = c.budget.summary()
    assert [first["tokens"], last["tokens"]] == [12, 12]
    identifier = c.store.json(first["result_ref"])["dispatch_id"]
    folder = c.store.root / "model-ledger/claims" / identifier
    d = json.loads((folder / "dispatch.json").read_bytes())
    info = d["cli_diagnostics"]
    assert info["paper_transient"]["notice_count"] == info["failed_event_counts"]["reconnect"] == 1
    assert info["discarded_response"]["matches_message"]
    assert json.loads((folder / "response.json").read_bytes())["response"] is None
    assert "Reconnecting" not in json.dumps(d)
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    info["failed_event_counts"]["reconnect"] += 1
    with pytest.raises(IntegrityError, match="completed transport notice"):
        codex_retry._retryable(d, json.loads((folder / "response.json").read_bytes())["process"],
                               {"role": "verify_limitations", "inputs": {}})


def test_exact_approval_advisory_is_pinned_to_the_two_offline_cli_forms():
    # Both byte streams were independently reproduced with Codex exec 0.177.4.
    assert [digest(text.encode()) for text in codex_retry._STARTUP_WARNINGS] == [
        "18bb64a8388f492c4638fe8f387229b501668a762abf30c28b986e0ce4d569de",
        "fb55543e4f8332fbf0d7b1ac16468080b0add5a7e0950d4f3e793d6d769dd754",
    ]
    for text in codex_retry._STARTUP_WARNINGS:
        assert codex_retry.known_startup_warning(text)
        assert not codex_retry.known_startup_warning(text.rstrip())
        assert not codex_retry.known_startup_warning(text + "permission denied")


@pytest.mark.parametrize("variant", [0, 1])
def test_exact_startup_advisory_two_reconnects_and_billed_matching_file(campaign, variant):
    c = campaign
    c.config.token_stop_threshold = 200_000
    stderr = codex_retry._STARTUP_WARNINGS[variant]
    response_turn(c, stderr)
    c.cli.options = {"stderr_bytes": len(stderr.encode())}
    c.cli.events.insert(3, {"type": "error", "message": "Reconnecting... 2/5"})
    c.cli.events[-1] = {"type": "turn.completed", "usage": {"input_tokens": 147700, "output_tokens": 56}}
    kwargs = {"role": "paperorchestra_model", "inputs": {"upstream_role": "figure_critic", "prompt": "review"}}
    assert c.run(**kwargs).answer == "paid-once"
    assert c.run(**kwargs).answer == "paid-once" and len(c.cli.calls) == 2
    first, last = c.budget.summary()
    assert c.cli.calls[0] == c.cli.calls[1] and [first["tokens"], last["tokens"]] == [147756, 12]
    folder = c.store.root / "model-ledger/claims" / c.store.json(first["result_ref"])["dispatch_id"]
    dispatch = json.loads((folder / "dispatch.json").read_bytes())
    response = json.loads((folder / "response.json").read_bytes())
    info = dispatch["cli_diagnostics"]
    assert info["paper_transient"]["startup_warning"] == "approval_policy_advisory"
    assert info["paper_transient"]["notice_count"] == 2
    assert response["response"] is None and info["discarded_response"]["matches_message"]
    assert "Reconnecting" not in json.dumps([dispatch, response])
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    if variant:
        del info["paper_transient"]["startup_warning"]
    else:
        info["original_process"]["stderr_bytes"] -= 1
    with pytest.raises(IntegrityError, match="startup advisory"):
        codex_retry._retryable(dispatch, response["process"], kwargs)


@pytest.mark.parametrize("bad", [
    "modified", "HTTP 429", "login required", "refusal", "access denied", "quota", "permission",
    "authorization failed", "policy violation", "extra", "other_notice", "metadata", "mixed",
    "missing", "commentary", "tools", "bad_schema", "bad_length", "zero_tokens",
])
def test_approval_advisory_does_not_hide_denials_or_relax_notice_requirements(campaign, bad):
    c = campaign
    stderr = codex_retry._STARTUP_WARNINGS[1]
    secret = "omit-this-event-text"
    response_turn(c, stderr)
    c.cli.events.insert(3, {"type": "error", "message": "Reconnecting... 2/5"})
    if bad == "modified":
        c.cli.stderr = stderr.replace("WARNING", "Warning")
    elif bad == "other_notice":
        c.cli.events[3]["message"] += " " + secret
    elif bad == "metadata":
        c.cli.events[3]["code"] = secret
    elif bad == "mixed":
        c.cli.events[3]["message"] += " refusal"
    elif bad == "missing":
        c.cli.failed_output = None
    elif bad == "commentary":
        c.cli.events[4]["item"]["phase"] = "commentary"
    elif bad == "bad_schema":
        c.cli.failed_output = c.cli.events[4]["item"]["text"] = '{"wrong":42}'
    elif bad == "zero_tokens":
        c.cli.events[-1] = {"type": "turn.completed", "usage": {"input_tokens": 0, "output_tokens": 0}}
    elif bad not in {"tools", "bad_length"}:
        c.cli.stderr += bad + " " + secret
    c.cli.options = {"stderr_bytes": len(c.cli.stderr.encode()) - int(bad == "bad_length")}
    with pytest.raises(BackendError):
        c.run(role="paper_alignment" if bad == "tools" else "verify_limitations")
    assert len(c.cli.calls) == 1
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    text = (folder / "dispatch.json").read_text()
    assert secret not in text + (folder / "response.json").read_text()
    info = json.loads(text)["cli_diagnostics"]
    assert "paper_transient" not in info
    if bad in {"other_notice", "metadata"}:
        assert info["stderr_filter_matches"] == ["approval_policy_advisory"]
        counts = info["transport_notice_counts"]
        assert counts["recognized"] == counts["unexpected_metadata" if bad == "metadata" else "unrecognized"] == 1
    if bad == "HTTP 429":
        assert info["stderr_filter_matches"] == ["policy", "status"]


@pytest.mark.parametrize("stderr,reason", [
    ("login required", "stderr_denial"), ("logging started HTTP 429", "stderr_denial"),
    ("Access rejected", "stderr_denial"), ("logging in", "stderr_denial"), ("logging started, refused", "stderr_denial"),
    ("", "response_schema"),
])
def test_failed_turn_explains_why_it_was_not_retried(campaign, stderr, reason):
    c = campaign
    secret = "PRIVATE-EVENT"
    response_turn(c, stderr + " " + secret, answer={"wrong": secret})
    with pytest.raises(BackendError, match=reason) as error:
        c.run()
    assert "capture" not in str(error.value)
    assert len(c.cli.calls) == 1
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    dispatch = (folder / "dispatch.json").read_text()
    assert json.loads(dispatch)["cli_diagnostics"]["transient_blocked"] == reason
    assert secret not in dispatch + (folder / "response.json").read_text() + str(error.value)


def test_transport_notice_does_not_waive_required_workspace_receipts(campaign):
    response_turn(campaign, "logging started")
    with pytest.raises(BackendError, match="stderr_denial"):
        campaign.run(role="paper_alignment")
    assert len(campaign.cli.calls) == 1


@pytest.mark.parametrize("stderr,problem,file_present", [
    ("logging started, retry in 429 milliseconds", ERROR, True),
    ("WARN codex_core::sandbox: elapsed=403 ms", {**ERROR, "item": None}, False),
    ("", {"type": "error", "message": "logging started for output-schema.json"}, True),
    ("", ERROR, False),
    ("WARN codex_core::stream: took 402 ms reading response-schema.json", ERROR, True),
])
def test_single_completed_response_error_retries_without_exposing_text(campaign, stderr, problem, file_present):
    c = campaign
    c.config.token_stop_threshold = 200_000
    discarded = "private model message"
    response_turn(c, stderr, error=problem, answer={"answer": discarded})
    if not file_present:
        c.cli.failed_output = None
    c.cli.events[-1] = {"type": "turn.completed", "usage": {"input_tokens": 100000, "output_tokens": 3481}}
    inputs = {"prompt": "review", "upstream_role": "figure_critic"}

    def run():
        return c.run(role="paperorchestra_model", inputs=inputs)

    assert run().answer == "paid-once"
    assert len(c.cli.calls) == 2 and len(set(c.cli.calls)) == 1
    failed, success = c.budget.summary()
    assert [failed["tokens"], success["tokens"]] == [103481, 12]
    fault = c.store.json(failed["result_ref"])
    folder = c.store.root / "model-ledger/claims" / fault["dispatch_id"]
    dispatch = json.loads((folder / "dispatch.json").read_bytes())
    response = json.loads((folder / "response.json").read_bytes())
    assert fault["retryable"] is True and response["response"] is None
    assert response["process"]["stdout"] == "" and dispatch["returncode"] == 125
    assert dispatch["cli_diagnostics"]["original_process"]["code"] == 0
    info = dispatch["cli_diagnostics"]
    assert info["paper_transient"]["kind"] == "completed_response_error"
    assert info["failed_event_counts"]["unknown"] == 1
    assert info["discarded_response"]["present"] is file_present
    assert info["discarded_response"]["matches_message"] is file_present
    for secret in (discarded, problem["message"]):
        assert secret not in json.dumps([response, dispatch, fault])
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    assert run().answer == "paid-once" and len(c.cli.calls) == 2
    info["agent_messages"]["records"][0]["object_root"] = False
    with pytest.raises(IntegrityError, match="completed transport notice"):
        codex_retry._retryable(dispatch, response["process"], {"role": "paperorchestra_model", "inputs": inputs})


@pytest.mark.parametrize("problem,reason", [
    ("different", "unverified_response_turn"), ("blank", "unverified_response_turn"),
    ("schema", "response_schema"), ("extra", "unverified_response_turn"),
    ("tool", "unsafe_event_stream"), ("unknown_code", "unverified_response_turn"),
    ("nonempty_item", "unexpected_error_item"), ("denied", "error_event_denial"),
    ("blocked", "stderr_denial"), ("rate", "stderr_denial"), ("account", "classified_failure"),
])
def test_single_completed_response_error_needs_unambiguous_evidence(campaign, problem, reason):
    c = campaign
    response_turn(c, "logging started, retry in 429 milliseconds", error=dict(ERROR))
    if problem == "different":
        c.cli.failed_output = '{"answer":"different"}'
    elif problem == "blank":
        c.cli.failed_output = " "
    elif problem == "schema":
        c.cli.failed_output = None
        c.cli.events[3]["item"]["text"] = '{"wrong":"shape"}'
    elif problem == "extra":
        c.cli.events.insert(2, ERROR)
    elif problem == "tool":
        c.cli.events.insert(3, {"type": "item.completed", "item": {"type": "command_execution"}})
    elif problem == "unknown_code":
        c.cli.events[2]["code"] = "service_problem"
    elif problem == "nonempty_item":
        c.cli.events[2]["item"] = {"type": "mcp_tool_call"}
    elif problem == "denied":
        c.cli.events[2]["message"] = "logging started, access denied"
    elif problem == "blocked":
        c.cli.stderr += ", request blocked"
    elif problem == "rate":
        c.cli.stderr += ", HTTP 429"
    elif problem == "account":
        c.cli.stderr += ", invalid api key"
    with pytest.raises(BackendError, match=reason):
        c.run()
    assert len(c.cli.calls) == 1
    row, = c.budget.summary()
    assert row["tokens"] == 12 and not c.store.json(row["result_ref"])["retryable"]


def test_approval_advisory_reconnects_keep_one_shared_retry_cap(campaign):
    c = campaign
    stderr = codex_retry._STARTUP_WARNINGS[1]
    response_turn(c, stderr)
    c.cli.options = {"stderr_bytes": len(stderr.encode())}
    c.cli.events.insert(3, {"type": "error", "message": "Reconnecting... 2/5"})
    c.cli.failures = 10
    for _ in range(2):
        with pytest.raises(BackendError, match="retry limit"):
            c.run()
    assert len(c.cli.calls) == 4 and len(set(c.cli.calls)) == 1
    assert [row["tokens"] for row in c.budget.summary()] == [12] * 4


def test_completed_response_error_cannot_reset_the_attempt_limit(campaign):
    c = campaign
    c.cli.failures = 20
    response_turn(c, "logging started", error=ERROR)
    for _ in range(2):
        with pytest.raises(BackendError, match="retry limit"):
            c.run()
    assert len(c.cli.calls) == 4 and len(set(c.cli.calls)) == 1
    assert [r["tokens"] for r in c.budget.summary()] == [12] * 4


@pytest.mark.parametrize("role,inputs", [
    ("paper_alignment", {"evidence": "same"}),
    ("paperorchestra_model", {"upstream_role": "diagram_render", "paper_diagram_generation": True}),
])
def test_unknown_completed_message_cannot_bypass_tool_or_diagram_receipts(campaign, role, inputs):
    response_turn(campaign, "", error=ERROR)
    campaign.cli.failed_output = None
    with pytest.raises(BackendError, match="unverified_response_turn"):
        campaign.run(role=role, inputs=inputs)
    assert len(campaign.cli.calls) == 1


@pytest.mark.parametrize("bad", [
    "after_completion", "after_message", "before_turn", "refusal", "nested_denial", "start",
    "extra_item", "legacy_list", "network_null", "usage_metadata",
])
def test_redaction_cannot_hide_ambiguous_completed_events(campaign, bad):
    c = campaign
    response_turn(c, "", error=dict(ERROR))
    events = c.cli.events
    if bad in ("after_completion", "after_message", "before_turn"):
        event = events.pop(2)
        events.insert({"after_completion": 4, "after_message": 3, "before_turn": 1}[bad], event)
    elif bad == "refusal":
        events[3]["item"]["refusal"] = "access denied"
    elif bad == "nested_denial":
        events[4] = {**COMPLETED, "error": {"message": "access denied"}}
    elif bad == "start":
        events[1]["error"] = "blocked"
    elif bad == "extra_item":
        events[3]["status"] = "failed"
    elif bad == "legacy_list":
        c.cli.events = [{"type": "error", "message": ["transient"]}, COMPLETED]
    elif bad == "network_null":
        c.cli.events = [{"type": "error", "code": "connection_error", "message": None}, COMPLETED]
    elif bad == "usage_metadata":
        events[4] = {**COMPLETED, "usage": {**COMPLETED["usage"], "diagnostic": "refused"}}
    with pytest.raises(BackendError, match="unsafe_event_stream|unverified_response_turn"):
        c.run()
    row, = c.budget.summary()
    assert len(c.cli.calls) == 1 and row["tokens"] == 12
    assert not c.store.json(row["result_ref"])["retryable"]


def test_realistic_metadata_does_not_confuse_research_text_with_a_denial(campaign):
    c = campaign
    response_turn(c, "", error=dict(ERROR), answer={"answer": "Research on refusal and access denied messages"})
    c.cli.events[0]["thread_id"] = "00000000-0000-0000-0000-000000000001"
    c.cli.events[3]["item"].update(id="item_0", phase="final_answer")
    c.cli.events[4] = {**COMPLETED, "usage": {**COMPLETED["usage"], "cached_input_tokens": 2}}
    assert c.run().answer == "paid-once" and len(c.cli.calls) == 2
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("bad", [None, "missing", "denial", "quota", "output", "metadata", "phase", "unknown",
                                  "extra", "schema", "zero", "stderr"])
def test_new_reconnected_response_is_independently_bound(campaign, bad):
    from scientisttwo.backends import failure_diagnostic
    cli = campaign.cli
    response_turn(campaign, codex_retry._STARTUP_WARNINGS[1],
                  error={"type": "error", "message": "Reconnecting... 1/5 (connection reset by peer)"})
    output = cli.failed_output
    if bad == "missing":
        output = None
    if bad == "denial":
        cli.events[2]["message"] += " access denied"
    if bad == "quota":
        cli.events[2]["message"] = "Reconnecting... 1/5 (quota)"
    if bad == "output":
        output = '{"answer":"different"}'
    if bad == "metadata":
        cli.events[2]["code"] = "unknown"
    if bad == "phase":
        cli.events[3]["item"]["phase"] = "commentary"
    if bad == "unknown":
        cli.events[2]["message"] = "Reconnecting... 1/5 (other)"
    if bad == "extra":
        cli.events.insert(2, {"type": "turn.failed"})
    if bad == "schema":
        output = cli.events[3]["item"]["text"] = "x"
    if bad == "zero":
        cli.events[-1] = {"type": "turn.completed", "usage": {"input_tokens": 0, "output_tokens": 0}}
    if bad == "stderr":
        cli.stderr += "additional message"
    stdout = "\n".join(map(json.dumps, cli.events))
    raw = ProcessResult(0, stdout, cli.stderr, 1, stderr_bytes=len(cli.stderr.encode()))
    result = codex_retry.completed_reconnect(raw, failure_diagnostic(stdout, cli.stderr), output,
                                             Answer.model_json_schema())
    if bad:
        assert result is None
    else:
        clean, marker = result
        assert marker["response_sha256"] == digest(output.encode())
        assert "Reconnecting" not in clean and "discarded" not in clean
        assert codex_retry.relay.usage_tokens(clean) == 12


@pytest.mark.parametrize("count", [1, 2, 7, 128])
def test_many_verified_reconnects_keep_one_response_and_one_charge(campaign, count):
    c = campaign
    codex_retry.enable_completed_reconnects(c.store)
    stderr = codex_retry._STARTUP_WARNINGS[1]
    response_turn(c, stderr, answer={"answer": "intact"})
    c.cli.events[2:3] = [
        {"type": "error", "message": "Reconnecting... waiting for network" if i % 2 == 0
         else "Reconnecting... 1/5 (connection reset by peer)"}
        for i in range(count)]
    c.cli.options = {"stderr_bytes": len(stderr.encode())}
    kwargs = dict(role="paperorchestra_model", inputs={"upstream_role": "figure_critic", "prompt": "check"})
    assert c.run(**kwargs).answer == c.run(**kwargs).answer == "intact"
    assert len(c.cli.calls) == 1 and [r["tokens"] for r in c.budget.summary()] == [12]
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    receipt = json.loads((folder / "dispatch.json").read_bytes())
    response = json.loads((folder / "response.json").read_bytes())
    marker = receipt["cli_diagnostics"]["completed_reconnect"]
    assert marker["notice_count"] == count and "Reconnecting" not in json.dumps([receipt, response])
    assert marker["response_sha256"] == response["response_sha256"]
    marker["notice_count"] += 1
    with pytest.raises(IntegrityError, match="inconsistent completed reconnect"):
        codex_retry._verify_completed_reconnect(receipt, response["process"], response, kwargs)


@pytest.mark.parametrize("bad", ["unknown", "denial", "metadata", "turn.failed", "late", "tool", "unmatched"])
def test_many_reconnects_check_each_event(campaign, bad):
    from scientisttwo.backends import failure_diagnostic
    cli = campaign.cli
    response_turn(campaign, "")
    error = {"type": "error", "message": "Reconnecting... waiting for network"}
    cli.events.insert(2, dict(error))
    cli.events.insert(3, error)
    if bad == "unknown":
        error["message"] += " (other)"
    elif bad == "denial":
        error["message"] += " permission denied"
    elif bad == "metadata":
        error["code"] = "authentication_error"
    elif bad == "turn.failed":
        error["type"] = "turn.failed"
    elif bad == "late":
        cli.events.insert(-1, cli.events.pop(3))
    elif bad == "tool":
        cli.events.insert(3, {"type": "item.completed", "item": {"type": "mcp_tool_call"}})
    else:
        cli.failed_output = '{"answer":"changed"}'
    stdout = "\n".join(map(json.dumps, cli.events))
    raw = ProcessResult(0, stdout, "", 1)
    assert codex_retry.completed_reconnect(raw, failure_diagnostic(stdout, ""), cli.failed_output,
                                             Answer.model_json_schema()) is None


def test_archived_multiple_reconnects_extend_only_the_exhausted_request(campaign):
    c = campaign
    c.config.workflow.paperorchestra_codex_model = c.config.model
    stderr = codex_retry._STARTUP_WARNINGS[1]
    response_turn(c, stderr)
    c.cli.options = {"stderr_bytes": len(stderr.encode())}
    original = c.cli.events
    c.cli.failures = 4

    class Interrupted:
        def __iter__(self):
            if len(c.cli.calls) < 4:
                return iter(original)
            return iter(original[:2] + [{"type": "error", "message": "Reconnecting... waiting for network"}] * 2
                        + original[3:])

    c.cli.events = Interrupted()
    kwargs = dict(role="paperorchestra_model", inputs={"upstream_role": "figure_critic", "prompt": "check"})
    with pytest.raises(BackendError):
        c.run(**kwargs)
    store = c.store
    assert len(c.cli.calls) == 4
    op = "model/" + KEY + "/3"
    ledger = store.root / "model-ledger"
    policy = live_pilot.direct_policy_from_mapping(c.config, json.loads((ledger / "policy.json").read_bytes()))
    ledger.rename(store.root / "archive")
    with pytest.raises(IntegrityError):
        codex_retry.authorize_archived_reconnect(store, policy, "archive", op)
    codex_retry.authorize_archived_reconnect(store, policy, "archive", op, extend_exhausted=True)
    assert codex_retry._attempt_limit(store, KEY) == 5
    assert codex_retry._attempt_limit(store, "other") == 4
    with pytest.raises(IntegrityError):
        codex_retry.authorize_archived_reconnect(store, policy, "archive", op, extend_exhausted=True)
    req = store.json(store.get("request/" + KEY))
    prior = codex_retry._check_rows(store, req, codex_retry._attempt_rows(store, KEY))
    assert prior["archived_ledger"] == "archive"
    assert store.cached("live-agent/" + KEY, req) is None
    assert [r["tokens"] for r in c.budget.summary()] == [12] * 4
    path = store.root / "archive/claims" / prior["request_id"] / "dispatch.json"
    path.write_text("{}")
    with pytest.raises(IntegrityError, match="changed archived attempt"):
        codex_retry._check_rows(store, req, codex_retry._attempt_rows(store, KEY))
