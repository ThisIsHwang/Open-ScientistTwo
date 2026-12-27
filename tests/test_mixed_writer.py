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
