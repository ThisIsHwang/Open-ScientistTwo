import io
import time
from types import SimpleNamespace as NS

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.integrations.paperorchestra.controller_writer import PaperOrchestraResponse
from scientisttwo.integrations.paperorchestra import mixed
from scientisttwo.live.runtime import AmbiguousCall, Budget, LiveBudgetExhausted
from scientisttwo.providers.responses_stream import completed_event
from scientisttwo.store import Store, canonical, digest, IntegrityError


@pytest.fixture
def controller(tmp_path):
    store = Store(tmp_path)
    cfg = NS(max_calls=10, max_experiments=1, campaign_seconds=90, token_stop_threshold=500,
             model_retries=0, call_seconds=80, workflow=NS(profile="scientisttwo-codex-max", paperorchestra_codex_model="m"), implementation={"research/codex_retry.py": "fixture"})
    yield NS(store=store, config=cfg, budget=Budget(store, cfg), paper_attempts=True,
             backend=NS(synthetic=False, allow_live=True))
    store.close()


def req(role="outline"):
    return dict(role="paperorchestra_model", inputs={"upstream_role": role, "prompt": "p"},
                model="m", schema=PaperOrchestraResponse.model_json_schema())


def answer():
    return dict(output='{"output":"complete"}', usage={"input_tokens": 12, "output_tokens": 5},
                id="resp_test", model="m", response_sha256="a" * 64)


def policy(**kw):
    return mixed.WriterPolicy("m", 1, 20, time.time() + 200, **kw)


def ask(controller, key, request):
    controller.store.set("request/" + key, controller.store.put_json(request))
    return controller.mixed_writer.invoke(controller, key, request, PaperOrchestraResponse)


@pytest.mark.parametrize("role", ["plot_code", "diagram_render", "unknown"])
def test_only_response_roles(role):
    assert not mixed.routes("paperorchestra_model", {"upstream_role": role})
    assert not mixed.routes("paperorchestra_model", dict(upstream_role="format_revision",
                                                        paper_draft_enhancement=True))
    assert not mixed.routes("scientific_review", dict(upstream_role="outline"))
    assert mixed.routes("paperorchestra_model", dict(upstream_role="figure_plan"))


def test_paid_once_and_full_reconciliation(controller, monkeypatch):
    calls = []
    def send(body, key, timeout):
        assert key == "private" and timeout <= 80 and body["store"] is False and body["stream"]
        calls.append(body)
        return answer()
    monkeypatch.setattr(mixed.responses_stream, "send", send)
    writer = mixed.MixedWriter(policy(), lambda: "private")
    writer.attach(controller)
    assert ask(controller, "a", req()).output == "complete"
    writer.attach(controller)
    assert ask(controller, "a", req()).output == "complete"
    assert len(calls) == 1
    assert mixed.verified_operations(controller.store) == {"model/a/0"}
    with pytest.raises(LiveBudgetExhausted):
        ask(controller, "b", req("section_writing"))
    controller.store.db.execute("UPDATE live_operations SET tokens=0")
    with pytest.raises(IntegrityError):
        writer.attach(controller)


def test_external_outline_bound_to_exact_wire(controller):
    body = mixed.build_body(controller.store, policy(), req())
    record = {"wire_sha256": digest(canonical(body)), "response": answer()}
    writer = mixed.MixedWriter(policy(outline_sha256=digest(canonical(record))),
                               lambda: pytest.fail("unexpected credential request"), outline=record)
    writer.attach(controller)
    with pytest.raises(IntegrityError):
        ask(controller, "other", req("peer_review"))
    assert ask(controller, "a", req()).output == "complete"
    assert mixed.verified_operations(controller.store) == {"model/a/0"}
    with pytest.raises(IntegrityError):
        mixed.MixedWriter(policy(), lambda: None).attach(controller)


def test_interruption_no_fallback(controller, monkeypatch):
    monkeypatch.setattr(mixed.responses_stream, "send", lambda *args: 1/0)
    mixed.MixedWriter(policy(), lambda: "not-used").attach(controller)
    with pytest.raises(BackendError):
        ask(controller, "a", req())
    with pytest.raises(AmbiguousCall):
        ask(controller, "a", req())


def test_verified_images(controller):
    request = req("figure_critic")
    raw = b"\x89PNG\r\n\x1a\nimage"
    item = {"mime_type": "image/png", "artifact_ref": controller.store.put(raw), "sha256": digest(raw)}
    request["inputs"]["media"] = [item]
    body = mixed.build_body(controller.store, policy(), request)
    assert body["input"][0]["content"][1]["type"] == "input_image"
    item["sha256"] = "b" * 64
    with pytest.raises(IntegrityError):
        mixed.build_body(controller.store, policy(), request)


def test_sse_requires_terminal_completion():
    partial = b'data: {"type":"response.output_text.delta","delta":"partial"}\n'
    with pytest.raises(BackendError):
        completed_event(io.BytesIO(partial), time.monotonic() + 5)
    final = b'data: {"type":"response.completed","response":{"status":"completed"}}\n'
    assert completed_event(io.BytesIO(partial + final), time.monotonic() + 5) == {"status": "completed"}


def test_codex_reconciliation_only_separates_verified_receipts(controller, monkeypatch):
    from scientisttwo.research import codex_retry
    monkeypatch.setattr(mixed.responses_stream, "send", lambda *args: answer())
    mixed.MixedWriter(policy(), lambda: "not-used").attach(controller)
    ask(controller, "a", req())
    assert codex_retry.reconcile(controller.store, NS(orchestra_model="m"), completed=True) == {}
    with pytest.raises(IntegrityError):
        codex_retry.reconcile(controller.store, NS(orchestra_model="wrong"), completed=True)
    controller.store.db.execute("DELETE FROM calls WHERE key LIKE 'paperorchestra-api/%'")
    with pytest.raises(IntegrityError):
        codex_retry.reconcile(controller.store, NS(orchestra_model="m"), completed=True)


def recovering(controller, monkeypatch, *, reserve=65536, limit=300000, calls=5, retries=3):
    monkeypatch.setattr(mixed.time, "sleep", lambda _: None)
    cfg = mixed.WriterPolicy("m", calls, limit, time.time() + 1000)
    mixed.MixedWriter(cfg, lambda: "unused").attach(controller)
    mixed.enable_recovery(controller.store, retries=retries, unknown_reserve=reserve)
    return controller.store


def test_writer_retries_exact_request_and_audits_both_paths(controller, monkeypatch):
    from scientisttwo.research import codex_retry
    store = recovering(controller, monkeypatch)
    bodies = []
    def send(body, *args):
        bodies.append(canonical(body))
        if len(bodies) == 1:
            raise mixed.responses_stream.StreamFailure("http", status=503)
        return answer()
    monkeypatch.setattr(mixed.responses_stream, "send", send)
    assert ask(controller, "a", req()).output == "complete"
    assert bodies[0] == bodies[1]
    assert mixed.verified_operations(store, completed=True) == {"model/a/0", "model/a/1"}
    assert [tuple(r) for r in store.db.execute("SELECT status,tokens FROM live_operations")] == [
        ("failed", None), ("success", 17)]
    assert codex_retry.reconcile(store, NS(orchestra_model="m"), completed=True) == {}
    codex_retry.LocalPaperAttempts(store, NS())
    assert ask(controller, "a", req()).output == "complete" and len(bodies) == 2


@pytest.mark.parametrize("kind,status,code", [
    ("http", 401, None), ("http", 429, None), ("response.failed", 200, "insufficient_quota"),
    ("response.incomplete", 200, "max_output_tokens"), ("malformed_event", 200, None),
])
def test_nontransient_blocks_on_resume(controller, monkeypatch, kind, status, code):
    store = recovering(controller, monkeypatch)
    def send(*args):
        raise mixed.responses_stream.StreamFailure(kind, status=status, code=code)
    monkeypatch.setattr(mixed.responses_stream, "send", send)
    with pytest.raises(BackendError):
        ask(controller, "a", req())
    with pytest.raises(AmbiguousCall):
        ask(controller, "a", req())
    assert len(mixed.verified_operations(store)) == 1
    with pytest.raises(IntegrityError):
        mixed.verified_operations(store, completed=True)


@pytest.mark.parametrize("calls,limit,expected", [(1, 300000, 1), (5, 65536, 1), (6, 300000, 4)])
def test_physical_attempts_bounded_across_restarts(controller, monkeypatch, calls, limit, expected):
    store = recovering(controller, monkeypatch, calls=calls, limit=limit)
    def broken(*args):
        raise mixed.responses_stream.StreamFailure("stream_eof")
    monkeypatch.setattr(mixed.responses_stream, "send", broken)
    for _ in range(2):
        with pytest.raises((LiveBudgetExhausted, BackendError, AmbiguousCall)):
            ask(controller, "a", req())
    assert len(mixed.verified_operations(store)) == expected


def test_legacy_recovery_is_explicit_and_bound(controller, monkeypatch):
    store = controller.store
    cfg = mixed.WriterPolicy("m", 3, 100000, time.time()+200)
    mixed.MixedWriter(cfg, lambda: "unused").attach(controller)
    store.set("request/a", store.put_json(req()))
    op = "model/a/0"
    controller.budget.reserve(op, "model", req())
    controller.budget.finish(op, "failed", {"error":"BackendError", "usage_known":False}, 32, None)
    with pytest.raises(AmbiguousCall):
        ask(controller, "a", req())
    mixed.enable_recovery(store, retries=1, unknown_reserve=65536, legacy_operation=op)
    monkeypatch.setattr(mixed.responses_stream, "send", lambda *args: answer())
    monkeypatch.setattr(mixed.time, "sleep", lambda _: None)
    assert ask(controller, "a", req()).output == "complete"
    assert len(mixed.verified_operations(store)) == 2
    store.db.execute("UPDATE live_operations SET request_hash='changed' WHERE key=?", (op,))
    with pytest.raises(IntegrityError):
        mixed.verified_operations(store)


def test_failure_metadata_excludes_free_text():
    event = {"type":"response.failed","response":{"error":{"code":"server_error","message":"PRIVATE"},
             "usage":{"input_tokens":15,"output_tokens":10}}}
    with pytest.raises(mixed.responses_stream.StreamFailure) as caught:
        completed_event(io.BytesIO(b"data: "+canonical(event)+b"\n"),time.monotonic()+2)
    details = caught.value.details
    assert mixed.responses_stream.transient(details)
    assert "PRIVATE" not in str(details)
    assert details["usage"]["output_tokens"] == 10


def test_only_authorized_terminal_unknown_permits_one_probe(controller, monkeypatch):
    store = recovering(controller, monkeypatch, limit=20)
    attempts = []
    def fail(body, *_):
        attempts.append(digest(canonical(body)))
        raise mixed.responses_stream.StreamFailure("error", status=200)
    monkeypatch.setattr(mixed.responses_stream, "send", fail)
    with pytest.raises(BackendError):
        ask(controller, "a", req())
    with pytest.raises(AmbiguousCall):
        ask(controller, "a", req())
    ref = mixed.authorize_continuation(store, open_tokens=True, retry_uncoded=True)
    with pytest.raises(BackendError):
        ask(controller, "a", req())
    assert mixed.authorize_continuation(store, open_tokens=True, retry_uncoded=True) == ref
    with pytest.raises(AmbiguousCall):
        ask(controller, "a", req())
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    with pytest.raises(IntegrityError):
        mixed.authorize_continuation(store, open_tokens=True)
    store.db.execute("UPDATE live_operations SET seconds=9 WHERE key='model/a/0'")
    with pytest.raises(IntegrityError):
        mixed.verified_operations(store)


def test_open_tokens_preserves_usage_and_call_limit(controller, monkeypatch):
    store = recovering(controller, monkeypatch, limit=None, calls=2)
    mixed.authorize_continuation(store, retry_uncoded=True)
    events = iter([{"type": "error", "message": "Internal server error in PRIVATE"}, None])
    def send(*_):
        event = next(events)
        if event:
            completed_event(io.BytesIO(b"data: " + canonical(event) + b"\n"), time.monotonic()+1)
        return answer()
    monkeypatch.setattr(mixed.responses_stream, "send", send)
    ask(controller, "a", req())
    assert mixed._inventory(store, completed=True)[1] == 65536 + 17
    with pytest.raises(LiveBudgetExhausted):
        ask(controller, "b", req())


@pytest.mark.parametrize("event", [
    {"type": "error", "message": "PRIVATE billing problem"},
    {"type": "error", "error": {"code": "invalid_image", "message": "PRIVATE"}},
    {"type": "error", "code": "PRIVATE"},
    {"type": "error", "error": {"type": "authentication_error"}},
    {"type": "error", "message": "rate limit exceeded"},
    {"type": "error", "message": "an unknown error"},
    {"type": "error", "code": "server_error", "message": "insufficient quota"},
    {"type": "response.failed", "response": {}},
])
def test_opaque_retry_does_not_grant_arbitrary_errors(event):
    with pytest.raises(mixed.responses_stream.StreamFailure) as caught:
        completed_event(io.BytesIO(b"data: " + canonical(event) + b"\n"), time.monotonic()+1)
    detail = caught.value.details
    assert "PRIVATE" not in str(detail)
    assert not mixed._retry_event(detail, {"retry_uncoded": True}, 0)


def test_only_dedicated_relay_supports_explicit_open_tokens():
    from scientisttwo.research.live_pilot import DedicatedPaperPolicy, LocalPaperPolicy, relay, writer_models
    from scientisttwo.integrations.paperorchestra.runtime import RuntimeConfig
    values = dict(run_id="pilot-a", expires_at=time.time()+100, model="m", allowed_models=writer_models("m"),
                  source_sha256="a"*64, relay_sha256="b"*64, token_stop_threshold=None)
    with pytest.raises(relay.RelayError):
        LocalPaperPolicy(**values)
    assert DedicatedPaperPolicy(**values, orchestra_model="m").token_stop_threshold is None
    with pytest.raises(ValueError):
        RuntimeConfig(max_tokens=None)
    campaign = NS(max_calls=30, token_stop_threshold=None, campaign_seconds=500)
    assert RuntimeConfig(max_tokens=None, campaign=campaign, timeout_seconds=100).max_tokens is None


def test_opt_in_same_model_media_handoff_replays_both_receipts(tmp_path, monkeypatch):
    import sys
    from test_gpt_diagram import png
    from test_local_codex_retries import MockCLI
    from test_native_live_execution import paper_config
    from scientisttwo.integrations.paperorchestra.controller_writer import _image_attachments
    from scientisttwo.research import live_pilot
    from scientisttwo.research.controller import ResearchController
    config = paper_config(tmp_path)
    config.workflow.paperorchestra_codex_model = config.model
    config = type(config).model_validate({**config.model_dump(), "token_stop_threshold": None})
    cli = MockCLI()
    cli.failures = 0
    cli.output = {"output": "full"}
    store = Store(tmp_path / "campaign")
    runner = NS(budget=Budget(store, config))
    raw = png()
    path = tmp_path / "test.png"
    path.write_bytes(raw)
    image = {"mime_type": "image/png", "artifact_ref": store.put(raw), "sha256": digest(raw)}
    policy = mixed.WriterPolicy(config.model, 4, None, time.time()+400)
    writer = mixed.MixedWriter(policy, lambda: "unused")
    def one_role(self):
        self.store.set("live_spec_ref", self.store.put_json(self.config))
        mixed.enable_recovery(store, retries=3, unknown_reserve=65536)
        with _image_attachments(self.backend, [dict(image, path=path)]):
            return self.ask("a", "paperorchestra_model", {"upstream_role": "figure_critic", "media": [image]},
                            PaperOrchestraResponse)
    monkeypatch.setattr(ResearchController, "run", one_role)
    calls = []
    def rejected(*args):
        calls.append(True)
        event = {"type": "error", "code": "unrecognized", "message": "permission denied"}
        completed_event(io.BytesIO(b"data: " + canonical(event) + b"\n"), time.monotonic()+2)
    monkeypatch.setattr(mixed.responses_stream, "send", rejected)
    def run():
        return live_pilot.run_prepared_live(store, config, NS(context=dict), runner, allow_live=True,
                    executable=sys.executable, process_executor=cli, mixed_writer=writer)
    try:
        with pytest.raises(BackendError):
            run()
        assert not cli.calls
        mixed.authorize_codex_media(store, "model/a/0")
        assert run().output == run().output == "full"
        assert len(cli.calls) == len(calls) == 1
        assert mixed.verified_operations(store, completed=True) == {"model/a/0"}
        live_pilot.paper_dispatches(store, config, completed=True)
    finally:
        store.close()


def test_preselected_codex_images_never_dispatch_to_api(controller):
    policy_v = policy()
    writer = mixed.MixedWriter(policy_v, lambda: pytest.fail("unexpected API credential"), codex_images=True)
    writer.attach(controller)
    controller.backend.model_for_request = lambda *a: "m"
    controller.backend.effort_for_request = lambda *a: "max"
    controller.paper_attempts = NS(invoke=lambda ctl, key, request, schema: key)
    request = req("figure_critic")
    request["inputs"]["media"] = [{"mime_type": "image/png", "sha256": "a" * 64}]
    assert ask(controller, "image", request) == "image"
    with pytest.raises(IntegrityError, match="image transport"):
        mixed.MixedWriter(policy_v, lambda: None).attach(controller)
