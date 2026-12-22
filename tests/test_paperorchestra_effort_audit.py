"""Offline replay of historical model policies and current parallel writer calls."""

import json
from contextlib import closing
from functools import partial

import pytest

from scientisttwo.integrations.paperorchestra import controller_writer as bridge
from scientisttwo.integrations.paperorchestra.manuscript_binding import _verify_model_logs
from scientisttwo.integrations.paperorchestra.runtime import ModelRequest
from scientisttwo.research.manuscript import build_evidence_ledger
from scientisttwo.research.writer_models import codex_effort
from scientisttwo.store import IntegrityError, Store

from test_native_live_execution import paper_config
from test_paperbanana_writer import hybrid as hybrid, writing as writing
from test_paperorchestra_controller_writer import context as context
from test_paperorchestra_pdf import FakeContainer, IMAGE


ASTRA = "gpt-6.3-astra"
SOL = "gpt-6.2-sol"


def test_historical_sol_receipts_use_the_policy_frozen_in_the_live_spec(tmp_path):
    config = paper_config(tmp_path)
    config.implementation.pop("research/writer_effort.py")
    frozen = dict(model=config.model, backend="codex", synthetic_agents=False, writer_model=SOL)
    report = dict(model_calls=1, writer_model=SOL)
    call = dict(role="section_writing", model_name=SOL, response_model_name=SOL, synthetic=False)

    def read(path):
        return json.dumps(call)

    with closing(Store(tmp_path / "campaign")) as store:
        store.set("live_spec_ref", store.put_json(config))
        _verify_model_logs(store, frozen, report, read)
        with pytest.raises(IntegrityError, match="writer model"):
            _verify_model_logs(store, dict(frozen, writer_effort="high"),
                               dict(report, writer_effort="high"), read)
        call["reasoning_effort"] = "high"
        with pytest.raises(IntegrityError, match="sealed model"):
            _verify_model_logs(store, frozen, report, read)


def test_equal_base_and_writer_models_still_bind_parallel_effort(hybrid, context):
    controller, prepare, order, calls, _ = hybrid
    _, initial, inputs = context
    store = controller.store
    # Keep synthetic agents and offline indexes, but use the real role policy.
    controller.config.model = controller.backend.model = ASTRA
    controller.backend.route_writing = True
    controller.backend.legacy_writer = False
    controller.backend.effort_for_request = partial(codex_effort, ASTRA)
    controller.config.workflow.paperorchestra_reflections = 3
    controller.config.workflow.paperorchestra_ensemble = 3

    ref = prepare()
    plan = store.json(ref)
    ledger = build_evidence_ledger(store, [store.json(x["observation_ref"])
        for x in initial["observations"].values()], controller.sources)
    for proof, key in ((plan, "outline_call_ref"), (plan["synthesis"], "call_ref")):
        record = store.json(proof[key])
        assert record["reasoning_effort"] == "high"
        # Relabelling the effort cannot turn another call into a valid replay.
        channel = bridge.ControllerTransport(controller, "draft", ledger, None)
        channel.literature_plan = store.json(ref)
        target = channel.literature_plan if key == "outline_call_ref" else channel.literature_plan["synthesis"]
        target[key] = store.put_json(dict(record, reasoning_effort="max"))
        with pytest.raises(IntegrityError, match="committed model response"):
            channel(ModelRequest(record["role"], record["prompt"], ASTRA, record["response_kind"]))
    result = bridge.write_controller_manuscript(
        controller, "draft", dict(inputs, sources=controller.sources, paperorchestra_literature_ref=ref),
        ledger, pdf_tools=bridge.ContainerPdfTools(IMAGE, executor=FakeContainer()))
    report = store.json(result.evidence_ref)
    assert "writer_model" not in report
    assert report["writer_effort"] == report["controller_identity"]["writer_effort"] == "high"
    assert order.count("outline") == order.count("literature_review") == 1
    assert len(bridge.verify_writer_tool_routes(store)) == len(calls)
