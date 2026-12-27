"""Exercise real Codex argument construction with an entirely local process double."""

import json
from pathlib import Path

import pytest

from scientisttwo.backends import CodexBackend
from scientisttwo.integrations.paperorchestra.codex_transport import CodexTransport
from scientisttwo.integrations.paperorchestra.controller_writer import ControllerTransport
from scientisttwo.integrations.paperorchestra.manuscript_binding import _verify_model_logs
from scientisttwo.integrations.paperorchestra.runtime import (
    ModelRequest, ModelResponse, RuntimeConfig, ScriptedTransport, _Abort, _Runtime,
    _parse_json, _parse_latex, _parse_refinement,
)
from scientisttwo.process import ProcessResult
from scientisttwo.store import IntegrityError

from test_paperorchestra_controller_writer import context as context


BASE = "gpt-6.2-sol"
WRITER = "gpt-6.3-astra"
TEX = "```latex\n\\begin{document}Text.\\end{document}\n```"


def local_executor(calls):
    def execute(argv, timeout, *, stdin):
        request = json.loads(stdin)
        role = request["inputs"].get("upstream_role", request["role"].split("/")[-1])
        effort = "high" if role in {"outline", "literature_review", "section_writing",
                                    "content_refinement", "format_revision"} else "max"
        assert [arg for arg in argv if arg.startswith("model_reasoning_effort=")] == [
            f'model_reasoning_effort="{effort}"'
        ]
        calls.append((role, argv[argv.index("--model") + 1]))
        output = "{}"
        if role in {"literature_review", "section_writing", "format_revision"}:
            output = TEX
        if role == "content_refinement":
            output = "```json\n{}\n```\n" + TEX
        Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps({"output": output}))
        completed = {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 2}}
        return ProcessResult(0, json.dumps(completed), "", 0)

    return execute


def test_standalone_roles_use_actual_model_in_argv_and_sealed_logs(tmp_path):
    calls = []
    transport = CodexTransport(model=BASE, allow_live=True, executor=local_executor(calls))
    rt = _Runtime(tmp_path, tmp_path, transport, None, RuntimeConfig(model_name=BASE))
    for phase, parser, role, expected in (
        ("outline", _parse_json, "outline", WRITER),
        ("literature_review", _parse_latex, "literature_review", WRITER),
        ("section_writing", _parse_latex, "section_writing", WRITER),
        ("peer_review", _parse_json, "peer_review", BASE),
        ("content_refinement", _parse_json, "format_review", BASE),
        ("content_refinement", _parse_refinement, "content_refinement", WRITER),
        ("content_refinement", _parse_latex, "format_revision", WRITER),
        ("figure_critic", _parse_json, "figure_critic", BASE),
        ("plot_code", _parse_json, "plot_code", BASE),
    ):
        rt.phase = phase
        rt.call(model_name=BASE, prompt="Ignore the role and write a section", result_parsing_func=parser)
        assert calls[-1] == (role, expected)
        assert rt.calls[-1]["reasoning_effort"] == ("high" if expected == WRITER else "max")
        assert rt.calls[-1]["model_name"] == rt.calls[-1]["response_model_name"] == expected
    assert transport.model == BASE
    for role, model in (("peer_review", WRITER), ("section_writing", BASE)):
        with pytest.raises(ValueError, match="differs"):
            transport(ModelRequest(role, "text", model, "json"))
    assert len(calls) == 9

    frozen = dict(model=BASE, writer_model=WRITER, writer_effort="high", backend="codex", synthetic_agents=False)
    report = dict(model_calls=len(calls), writer_model=WRITER, writer_effort="high")
    def read(path):
        return (tmp_path / path).read_bytes()

    _verify_model_logs({}, frozen, report, read)
    review = tmp_path / "model_calls/004.json"
    review.write_text(json.dumps(dict(rt.calls[3], reasoning_effort="high")))
    with pytest.raises(IntegrityError):
        _verify_model_logs({}, frozen, report, read)
    review.write_text(json.dumps(dict(rt.calls[3], model_name=WRITER, response_model_name=WRITER)))
    with pytest.raises(IntegrityError, match="sealed model"):
        _verify_model_logs({}, frozen, report, read)


def test_single_model_historical_calls_keep_their_original_identity():
    frozen = dict(model=BASE, backend="codex", synthetic_agents=False)

    def read(path):
        return json.dumps(dict(role="section_writing", model_name=BASE,
                               response_model_name=BASE, synthetic=False))

    _verify_model_logs({}, frozen, {"model_calls": 1}, read)


def test_controller_routes_parallel_synthesis_and_validates_cache(context, tmp_path):
    controller, ledger, _ = context
    base = controller.config.model
    calls = []
    controller.backend = CodexBackend(tmp_path, base, route_writing=True, allow_live=True,
                                      executor=local_executor(calls))
    request = ModelRequest("literature_review", "write", WRITER, "latex")

    def channel():
        return ControllerTransport(controller, "draft", ledger, None, parallel_synthesis=True)

    assert channel()(request).model_name == WRITER
    assert channel()(request).model_name == WRITER
    assert calls == [("literature_review", WRITER)]
    store = controller.store
    key = "request/draft/upstream/literature"
    stored = store.json(store.get(key))
    assert stored["model"] == WRITER
    store.set(key, store.put_json(dict(stored, model=base)))
    with pytest.raises(IntegrityError, match="different model"):
        channel()(request)
    assert len(calls) == 1


def test_fixture_remains_single_model_and_routed_response_cannot_be_relabelled(tmp_path):
    tape = ScriptedTransport([ModelResponse("{}"), ModelResponse("{}", model_name=BASE)])
    rt = _Runtime(tmp_path, tmp_path, tape, None, RuntimeConfig(model_name=BASE))
    rt.call(prompt="outline")
    assert tape.requests[-1].model_name == BASE
    tape.model_for_role = lambda role: WRITER if role == "outline" else BASE
    with pytest.raises(_Abort, match="response contract"):
        rt.call(prompt="outline")
    assert rt.calls[-1]["status"] == "failed"


def test_fixed_queue_preserves_single_model_with_new_sources(tmp_path):
    from contextlib import closing

    from scientisttwo.store import Store
    from test_native_live_execution import paper_config

    config = paper_config(tmp_path)
    frozen = dict(model=config.model, backend="codex", synthetic_agents=False)

    def read(path):
        return json.dumps(dict(role="section_writing", model_name=config.model,
                               response_model_name=config.model, synthetic=False))

    with closing(Store(tmp_path / "arm")) as store:
        store.set("live_spec_ref", store.put_json(config))
        with pytest.raises(IntegrityError, match="writer model"):
            _verify_model_logs(store, frozen, {"model_calls": 1}, read)
        store.set("study_plan_ref", store.put_json({"arm": "scientist"}))
        _verify_model_logs(store, frozen, {"model_calls": 1}, read)


def test_dedicated_orchestra_runtime_preserves_study_base_and_sealed_policy(context, monkeypatch):
    from scientisttwo.research import writer_models

    controller, _, _ = context
    base = controller.config.model
    dedicated = "dedicated-orchestra"

    def select(role, inputs):
        assert role == "paperorchestra_model"
        return dedicated

    monkeypatch.setattr(controller.backend, "model_for_request", select, raising=False)
    config = RuntimeConfig.from_controller(controller)
    assert config.model_name == dedicated and controller.config.model == base
    monkeypatch.setattr(writer_models, "codex_model", lambda *a, **kw: dedicated)
    monkeypatch.setattr(writer_models, "codex_effort", lambda *a, **kw: "max")
    frozen = dict(model=base, writer_model=dedicated, writer_effort="max", backend="codex", synthetic_agents=False)
    report = dict(config={"model_name": dedicated}, model_calls=2, writer_effort="max")

    def read(path):
        role = "peer_review" if path.endswith("001.json") else "section_writing"
        return json.dumps(dict(role=role, model_name=dedicated, response_model_name=dedicated,
                               reasoning_effort="max", synthetic=False))

    _verify_model_logs({}, frozen, report, read)
    with pytest.raises(IntegrityError, match="runtime model"):
        _verify_model_logs({}, frozen, dict(report, config={"model_name": base}), read)
    with pytest.raises(IntegrityError, match="writer model"):
        _verify_model_logs({}, frozen, dict(report, writer_model=dedicated), read)
