"""Local Codex role selection and CLI/result agreement without network access."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scientisttwo.backends import CodexBackend
from scientisttwo.models import CriticDecision
from scientisttwo.process import ProcessResult
from scientisttwo.research.writer_models import (
    backend_model, routed_config, routed_effort_config, writer_models,
)
from scientisttwo.store import IntegrityError


BASE = "gpt-6.3-astra"
WRITER = "gpt-6.3-astra"


@pytest.mark.parametrize("base", [BASE, "another-base"])
def test_alternating_calls_preserve_base_and_record_effective_model(tmp_path, base):
    calls = []

    def execute(argv, timeout, *, stdin):
        role = json.loads(stdin)["role"]
        effort = "high" if role in {"draft", "initial_drafter", "draft_enhancer"} else "max"
        assert [arg for arg in argv if arg.startswith("model_reasoning_effort=")] == [
            f'model_reasoning_effort="{effort}"'
        ]
        calls.append(argv[argv.index("--model") + 1])
        Path(argv[argv.index("--output-last-message") + 1]).write_text(
            '{"decision":"Good","reason":"Fixture"}'
        )
        event = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}
        return ProcessResult(0, json.dumps(event), "", 0.01)

    backend = CodexBackend(tmp_path, base, allow_live=True, executor=execute, route_writing=True)
    for role, expected in [
        ("draft", WRITER), ("initial_drafter", WRITER), ("writing_critic", base),
        ("draft_enhancer", WRITER), ("paper_meta", base), ("rebuttal_planner", base),
    ]:
        inputs = {"role": "draft_enhancer", "upstream_role": "content_refinement", "model": "other"}
        assert backend_model(backend, base, role, inputs) == expected
        response = backend.invoke(role, inputs, CriticDecision)
        assert calls[-1] == response.model == expected
        assert backend.model == base
    assert len(calls) == 6
    with pytest.raises(IntegrityError, match="base model"):
        backend_model(backend, "another-model", "initial_drafter", {})


def test_only_current_local_codex_configs_enable_writer_routing(tmp_path):
    config = SimpleNamespace(provider=SimpleNamespace(kind="codex"), implementation={})
    assert not routed_config(config)
    config.implementation["research/writer_models.py"] = "frozen"
    assert routed_config(config)
    assert not routed_effort_config(config)
    config.implementation["research/writer_effort.py"] = "frozen"
    assert routed_effort_config(config)
    config.provider.kind = "openai"
    assert not routed_config(config)
    assert writer_models(WRITER) == (WRITER,)
    assert backend_model(object(), BASE, "draft", {}) == BASE
    assert backend_model(CodexBackend(tmp_path, BASE), BASE, "draft", {}) == BASE


def test_unrouted_and_legacy_codex_keep_original_effort(tmp_path):
    plain = CodexBackend(tmp_path, BASE)
    legacy = CodexBackend(tmp_path, BASE, route_writing=True, legacy_writer=True)
    assert plain.model_for_request("draft", {}) == BASE
    assert legacy.model_for_request("draft", {}) == "gpt-6.2-sol"
    for backend in (plain, legacy):
        assert backend.effort_for_request("draft", {}) == "max"
        assert backend.effort_for_request("paper_meta", {}) == "max"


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
        result = AgentResult(payload={}, model="unexpected-model", synthetic=synthetic,
                             backend="fixture" if synthetic else "codex")
        store.set("request/revision", store.put_json(request))
        store.cache("live-agent/revision", request, result)
        with pytest.raises(IntegrityError, match="requested model"):
            _agent(store, "revision")
