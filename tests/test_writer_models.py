"""Local Codex role selection and CLI/result agreement without network access."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scientisttwo.backends import CodexBackend
from scientisttwo.models import CriticDecision
from scientisttwo.process import ProcessResult
from scientisttwo.research.writer_models import backend_model, routed_config, writer_models
from scientisttwo.store import IntegrityError


BASE = "gpt-6.3-astra"
WRITER = "gpt-6.2-sol"


def test_alternating_calls_preserve_base_and_record_effective_model(tmp_path):
    calls = []

    def execute(argv, timeout, *, stdin):
        assert argv.count('model_reasoning_effort="max"') == 1
        calls.append(argv[argv.index("--model") + 1])
        Path(argv[argv.index("--output-last-message") + 1]).write_text(
            '{"decision":"Good","reason":"Fixture"}'
        )
        event = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}
        return ProcessResult(0, json.dumps(event), "", 0.01)

    backend = CodexBackend(tmp_path, BASE, allow_live=True, executor=execute, route_writing=True)
    for role, expected in [
        ("draft", WRITER), ("initial_drafter", WRITER), ("writing_critic", BASE),
        ("draft_enhancer", WRITER), ("paper_meta", BASE), ("rebuttal_planner", BASE),
    ]:
        inputs = {"role": "draft_enhancer", "upstream_role": "content_refinement", "model": "other"}
        assert backend_model(backend, BASE, role, inputs) == expected
        response = backend.invoke(role, inputs, CriticDecision)
        assert calls[-1] == response.model == expected
        assert backend.model == BASE
    assert len(calls) == 6
    with pytest.raises(IntegrityError, match="base model"):
        backend_model(backend, "another-model", "initial_drafter", {})


def test_only_current_local_codex_configs_enable_writer_routing(tmp_path):
    config = SimpleNamespace(provider=SimpleNamespace(kind="codex"), implementation={})
    assert not routed_config(config)
    config.implementation["research/writer_models.py"] = "frozen"
    assert routed_config(config)
    config.provider.kind = "openai"
    assert not routed_config(config)
    assert writer_models(WRITER) == (WRITER,)
    assert backend_model(object(), BASE, "draft", {}) == BASE
    assert backend_model(CodexBackend(tmp_path, BASE), BASE, "draft", {}) == BASE


@pytest.mark.parametrize("synthetic,declared", [(False, None), (False, BASE), (True, BASE)])
def test_audit_rejects_unlabelled_live_or_mismatched_responses(tmp_path, synthetic, declared):
    from contextlib import closing

    from scientisttwo.models import AgentResult
    from scientisttwo.research.audit import _agent
    from scientisttwo.store import Store

    with closing(Store(tmp_path / "agent-audit")) as store:
        request = {"role": "draft_enhancer", "inputs": {}}
        if declared is not None:
            request["model"] = declared
        result = AgentResult(payload={}, model=WRITER, synthetic=synthetic,
                             backend="fixture" if synthetic else "codex")
        store.set("request/revision", store.put_json(request))
        store.cache("live-agent/revision", request, result)
        with pytest.raises(IntegrityError, match="requested model"):
            _agent(store, "revision")
