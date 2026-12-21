"""Exercise the same writer routing on fresh, parallel and resumed transports."""

from dataclasses import replace

import pytest

from scientisttwo.integrations.paperorchestra.controller_writer import (
    ControllerTransport, WriterRoute, writer_route,
)
from scientisttwo.integrations.paperorchestra.runtime import ModelRequest
from scientisttwo.research.manuscript import build_evidence_ledger
from scientisttwo.store import IntegrityError
from scientisttwo.studies.media_relay import FIGURE_ROLES

import test_paperbanana_writer as writer_tests

context = writer_tests.context
writing = writer_tests.writing
hybrid = writer_tests.hybrid


def test_first_slot_is_local_to_each_writer_channel():
    scope = "method/7/draft/3/writeup/2/manuscript"
    first = scope + "/upstream/0001"
    synthesis = scope + "/upstream/literature"
    plan = {"synthesis": {"call_ref": "sealed"}}
    assert writer_route(scope, 1, "outline") == WriterRoute(first, "outline")
    assert writer_route(scope, 1, "outline", literature_plan=plan) == WriterRoute(
        first, "outline", replay=True)
    for role in FIGURE_ROLES:
        assert writer_route(scope, 1, role) == WriterRoute(first, role)
        assert writer_route(scope, 2, role).key == scope + "/upstream/0002"
    role = "literature_review"
    assert writer_route(scope, 1, role) == WriterRoute(first, role)
    assert writer_route(scope, 1, role, parallel_synthesis=True) == WriterRoute(synthesis, role)
    for index in (1, 12):
        assert writer_route(scope, index, role, literature_plan=plan) == WriterRoute(
            synthesis, role, replay=True)
    # Non-parallel literature keeps the original numeric slot.
    assert writer_route(scope, 2, role, literature_plan={"cutoff": "2025-01-01"}) == (
        WriterRoute(scope + "/upstream/0002", role))
    with pytest.raises(IntegrityError):
        writer_route(scope, 2, "outline")
    with pytest.raises(IntegrityError):
        writer_route(scope, 1, "figure_plan", literature_plan=plan)


def test_parallel_worker_rejects_invalid_calls_before_any_dispatch(context):
    controller, ledger, _ = context
    request = ModelRequest("literature_review", "prompt", controller.config.model, "latex")
    callbacks = []
    for candidate, index in (
        (replace(request, role="outline"), 0),
        (replace(request, role="plot_code"), 0),
        (replace(request, media=(object(),)), 0),
        (replace(request, response_kind="json"), 0),
        (replace(request, model_name="different-model"), 0),
        (request, 1),
    ):
        channel = ControllerTransport(controller, "draft", ledger, None, parallel_synthesis=True)
        channel.index = index
        channel.before_dispatch = lambda: callbacks.append(True)
        with pytest.raises(IntegrityError):
            channel(candidate)
        assert channel.index == index
    assert not callbacks and not controller.budget.summary()


def test_first_parallel_call_and_resume_never_select_the_historical_outline(hybrid, context):
    controller, prepare, order, _, _ = hybrid
    store = controller.store
    _, initial, _ = context
    plan = store.json(prepare())
    ledger = build_evidence_ledger(store, [store.json(x["observation_ref"])
        for x in initial["observations"].values()], controller.sources)
    assert ledger != initial
    prior = list(order), controller.budget.summary()
    first = "draft/upstream/0001"
    parallel = "draft/upstream/literature"
    original_outline = store.get("request/" + first)
    model = controller.config.model
    record = store.json(plan["outline_call_ref"])
    outline = ModelRequest("outline", record["prompt"], model, "json")
    synthesis = store.json(plan["synthesis"]["call_ref"])
    review = ModelRequest("literature_review", synthesis["prompt"], model, "latex")

    worker = ControllerTransport(controller, "draft", ledger, None, parallel_synthesis=True)
    assert worker.route(review) == WriterRoute(parallel, review.role)
    assert worker.index == 0
    assert worker(review).raw_text == synthesis["raw_response"]
    assert worker.index == 1
    with pytest.raises(IntegrityError):
        worker(review)

    def resume(frozen):
        channel = ControllerTransport(controller, "draft", ledger, None)
        channel.literature_plan = frozen
        return channel

    assert resume(plan)(review).raw_text == synthesis["raw_response"]
    assert resume(plan)(outline).raw_text == record["raw_response"]
    with pytest.raises(IntegrityError, match="different role"):
        ControllerTransport(controller, "draft", ledger, None)(replace(review, role="figure_plan"))
    for changed in (replace(outline, prompt=outline.prompt + "."),
                    replace(outline, model_name="other")):
        with pytest.raises(IntegrityError):
            resume(plan)(changed)
    for field, value in (("model_name", "other"), ("response_model_name", "other"),
                         ("raw_response", "other"), ("index", 2)):
        modified = store.put_json({**record, field: value})
        with pytest.raises(IntegrityError):
            resume(dict(plan, outline_call_ref=modified))(outline)
    with pytest.raises(IntegrityError):
        resume(dict(plan, outline_ledger_ref=store.put_json(ledger)))(outline)

    assert store.get("request/" + first) == original_outline
    assert order.count("literature_review") == order.count("outline") == 1
    assert prior == (order, controller.budget.summary())
