"""Offline, real controller and pinned PaperOrchestra parser with fake CLI transport."""

from contextlib import closing
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.integrations.paperorchestra import parser_retry
from scientisttwo.integrations.paperorchestra.controller_writer import ControllerTransport
from scientisttwo.integrations.paperorchestra.runtime import (
    RuntimeConfig, _Abort, _OutputAbort, _Runtime, bundled_upstream_root,
)
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.live.runtime import Budget, LiveBudgetExhausted
from scientisttwo.process import ProcessResult
from scientisttwo.research import codex_retry, live_pilot
from scientisttwo.research.controller import ResearchController
from scientisttwo.store import IntegrityError, Store
from test_native_live_execution import paper_config
from test_paperbanana_writer import png


BASE = "draft/upstream/0001"
NEXT = parser_retry.step_key(BASE, 1)
MALFORMED = r'{"critic_suggestions":"bad \uZZZ","revised_description":"x"}'
GOOD = '{"critic_suggestions":"good","revised_description":"No changes needed."}'


@pytest.fixture
def writer(tmp_path, monkeypatch):
    with closing(Store(tmp_path / "campaign")) as store:
        cfg = paper_config(tmp_path)
        store.set("paper/current_attribution", store.put_json({}))
        runner = SimpleNamespace(budget=Budget(store, cfg))
        state = SimpleNamespace(store=store, budget=runner.budget, config=cfg, calls=[], outputs=[MALFORMED, GOOD],
                                stderr=codex_retry._STARTUP_WARNINGS[1], decline=False, revision=True,
                                records=[], with_image=True, role="figure_critic")

        def cli(argv, timeout, *, stdin, max_output_bytes):
            if state.with_image:
                assert Path(argv[argv.index("--image") + 1]).read_bytes() == png(1)
            state.calls.append(stdin)
            text = state.outputs.pop(0)
            outer = json.dumps({"output": text})
            Path(argv[argv.index("--output-last-message") + 1]).write_text(outer)
            item = {"type": "agent_message", "text": outer}
            if state.decline:
                item["refusal"] = "blocked"
            events = [{"type": "thread.started"}, {"type": "turn.started"}]
            if text == "reconnect":
                events += [{"type": "error", "message": f"Reconnecting... {n}/5"} for n in (1, 2)]
            events += [{"type": "item.completed", "item": item},
                       {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": len(state.calls)}}]
            return ProcessResult(0, "\n".join(map(json.dumps, events)), state.stderr, .05,
                                 stderr_bytes=len(state.stderr.encode()))

        def writing(controller):
            store.set("live_spec_ref", store.put_json(cfg))
            ledger = {"includes_final": False, "entries": {}, "sources": {}}
            channel = ControllerTransport(controller, "draft", ledger, None,
                                          previous_latex="frozen source" if state.revision else None)
            output = tmp_path / f"writer-{len(state.records)}"
            output.mkdir()
            runtime = _Runtime(bundled_upstream_root(), output, channel, None, RuntimeConfig(model_name=cfg.model))
            runtime.phase = state.role
            state.records.append(runtime.calls)
            image = output / "image.png"
            image.write_bytes(png(1))
            try:
                return runtime.call(prompt="frozen review", images=[image] if state.with_image else [])
            except _Abort:
                if channel.error is not None:
                    raise channel.error
                raise

        def run():
            return live_pilot.run_prepared_live(store, cfg, SimpleNamespace(context=dict), runner,
                allow_live=True, executable=sys.executable, process_executor=cli)

        monkeypatch.setattr(ResearchController, "run", writing)
        state.run = run
        yield state


def test_transport_and_parser_retries_share_unchanged_request_and_receipts(writer):
    w = writer
    w.outputs = ["reconnect", MALFORMED, GOOD]
    value = w.run()
    assert value["raw_response"] == GOOD and value["parsed_response"] == json.loads(GOOD)
    assert len(w.calls) == 3 and len(set(w.calls)) == 1
    assert len(w.records[0]) == 1 and w.records[0][0]["observed_tokens"] == 13
    assert "output_correction" not in json.loads(w.calls[2])["inputs"]
    request = w.store.json(w.store.get("request/" + BASE))
    original = w.store.cached("live-agent/" + BASE, request)
    assert original["payload"]["output"] == MALFORMED
    receipt = w.store.cached(parser_retry.PREFIX + BASE, request)
    assert receipt["operation"] == "model/" + BASE + "/1" and receipt["successor"] == NEXT
    assert w.store.json(receipt["response_ref"]) == original
    assert [(r["status"], r["tokens"]) for r in w.budget.summary()] == [
        ("failed", 11), ("success", 12), ("success", 13)]
    assert codex_retry.physical_attempts(w.store, BASE) == codex_retry.physical_attempts(w.store, NEXT) == 3
    terminal, keys = parser_retry.accepted(w.store, BASE, request, revision=True)
    assert keys == (BASE, NEXT) and terminal["payload"]["output"] == GOOD
    with pytest.raises(IntegrityError):
        parser_retry.accepted(w.store, BASE, request, revision=False)
    live_pilot.paper_dispatches(w.store, w.config, completed=True)
    assert w.run() == value and len(w.calls) == 3


def test_previously_cached_invalid_success_can_continue_without_replacing_it(writer, monkeypatch):
    w = writer

    def old_ask(transport, request, key, inputs):
        result = transport.controller.ask(key, "paperorchestra_model", inputs, transport.output_schema)
        original = w.store.json(w.store.get("request/" + key))
        return result, w.store.cached("live-agent/" + key, original)

    with monkeypatch.context() as patch:
        patch.setattr(parser_retry, "ask", old_ask)
        with pytest.raises(_OutputAbort):
            w.run()
    first, = w.budget.summary()
    assert first["status"] == "success" and len(w.calls) == 1
    request = w.store.json(w.store.get("request/" + BASE))
    assert not w.store.cached(parser_retry.PREFIX + BASE, request)
    assert w.run()["raw_response"] == GOOD
    assert w.budget.summary()[0] == first and w.calls[0] == w.calls[1]


def test_official_json_parser_repairs_its_own_escapes_before_regeneration(writer):
    writer.outputs = [r'{"valid":"\LaTeX"}']
    assert writer.run()["parsed_response"] == {"valid": r"\LaTeX"}
    assert len(writer.calls) == 1


@pytest.mark.parametrize("outputs", [
    [MALFORMED] * 4, ["reconnect", MALFORMED, "reconnect", MALFORMED],
    [MALFORMED, "reconnect", "reconnect", "reconnect"],
])
def test_exhaustion_is_durable_across_resumes(writer, outputs):
    writer.outputs = list(outputs)
    for _ in range(2):
        with pytest.raises((AgentOutputError, BackendError), match="retry limit"):
            writer.run()
    assert len(writer.calls) == 4 and len(set(writer.calls)) == 1
    assert len(writer.budget.summary()) == 4


@pytest.mark.parametrize("cap", ["calls", "tokens"])
def test_regeneration_cannot_bypass_ledger_caps(writer, cap):
    if cap == "calls":
        writer.config.max_calls = 1
    else:
        writer.config.token_stop_threshold = 11
    with pytest.raises(LiveBudgetExhausted):
        writer.run()
    assert len(writer.calls) == 1


@pytest.mark.parametrize("fault", ["denial", "refusal", "unknown", "bad_response"])
def test_no_regeneration_on_denial_or_ambiguous_evidence(writer, fault, monkeypatch):
    if fault == "denial":
        writer.stderr += "permission denied"
    elif fault == "refusal":
        writer.decline = True
    elif fault == "unknown":
        writer.stderr = "unexpected log"
    else:
        original = parser_retry._receipt

        def tamper(*args):
            next((writer.store.root / "model-ledger/claims").glob("*/response.json")).unlink()
            return original(*args)

        monkeypatch.setattr(parser_retry, "_receipt", tamper)
    with pytest.raises((IntegrityError, OSError)):
        writer.run()
    assert len(writer.calls) == 1


def test_initial_draft_retains_driver_level_handling(writer):
    writer.revision = False
    for _ in range(2):
        with pytest.raises(_OutputAbort):
            writer.run()
    assert len(writer.calls) == 1
    assert not writer.store.get("request/" + NEXT)


def test_interruption_before_reserving_alias_replays_the_rejection(writer, monkeypatch):
    reserve = writer.budget.reserve

    def interrupted(key, kind, request):
        if key == "model/" + NEXT + "/0":
            raise KeyboardInterrupt
        return reserve(key, kind, request)

    with monkeypatch.context() as patch:
        patch.setattr(writer.budget, "reserve", interrupted)
        with pytest.raises(KeyboardInterrupt):
            writer.run()
    assert len(writer.calls) == 1
    with pytest.raises(IntegrityError, match="unresolved parser rejection"):
        live_pilot.paper_dispatches(writer.store, writer.config, completed=True)
    assert writer.run()["raw_response"] == GOOD
    assert len(writer.calls) == 2
    live_pilot.paper_dispatches(writer.store, writer.config, completed=True)


@pytest.mark.parametrize("change", ["deleted", "forged", "context", "raw_request", "wire"])
def test_reconciliation_fails_closed_on_changed_evidence(writer, change):
    assert writer.run()["raw_response"] == GOOD
    store = writer.store
    key = parser_retry.PREFIX + BASE
    request = store.json(store.get("request/" + BASE))
    if change in ("context", "raw_request"):
        prefix = "paperorchestra-writer-context/" if change == "context" else "raw_request/"
        store.set(prefix + NEXT, store.put_json({"changed": True}))
    elif change == "deleted":
        with store.db:
            store.db.execute("DELETE FROM calls WHERE key=?", (key,))
    else:
        field = "successor"
        if change == "wire":
            key = "paper-dispatch/model/" + NEXT + "/0"
            field = "wire"
        receipt = store.cached(key, request)
        receipt[field] = "changed"
        with store.db:
            store.db.execute("UPDATE calls SET output_ref=? WHERE key=?", (store.put_json(receipt), key))
    with pytest.raises(IntegrityError):
        live_pilot.paper_dispatches(store, writer.config, completed=True)
    with pytest.raises(IntegrityError):
        writer.run()
    assert len(writer.calls) == 2


@pytest.mark.parametrize("field", ["wire", "effort"])
def test_changed_wire_or_effort_blocked_before_alias_dispatch(writer, monkeypatch, field):
    check = parser_retry.require_wire

    def changed(**kwargs):
        kwargs[field] = "changed"
        return check(**kwargs)

    monkeypatch.setattr(parser_retry, "require_wire", changed)
    with pytest.raises(IntegrityError, match="changed wire"):
        writer.run()
    assert len(writer.calls) == 1


def test_resolves_multiple_regenerations_on_last_allowed_call(writer):
    writer.outputs = ["reconnect", MALFORMED, MALFORMED, GOOD]
    assert writer.run()["raw_response"] == GOOD
    assert len(writer.calls) == 4 and len(set(writer.calls)) == 1
    request = writer.store.json(writer.store.get("request/" + BASE))
    selected, keys = parser_retry.accepted(writer.store, BASE, request, revision=True)
    assert selected["payload"]["output"] == GOOD and keys == (BASE, NEXT, parser_retry.step_key(BASE, 2))
    live_pilot.paper_dispatches(writer.store, writer.config, completed=True)
    assert writer.run()["raw_response"] == GOOD and len(writer.calls) == 4


@pytest.mark.parametrize("image", [False, True])
def test_eligible_revision_without_startup_advisory(writer, image):
    writer.stderr = ""
    writer.role = "format_review"
    writer.with_image = image
    assert writer.run()["raw_response"] == GOOD
    assert len(writer.calls) == 2 and writer.calls[0] == writer.calls[1]
    live_pilot.paper_dispatches(writer.store, writer.config, completed=True)


def test_bounded_complete_response_policy_forbids_parser_retries(writer):
    writer.config.workflow.paperorchestra_max_response_chars = 4096
    with pytest.raises(_OutputAbort):
        writer.run()
    assert len(writer.calls) == 1
    assert not writer.store.get("request/" + NEXT)
