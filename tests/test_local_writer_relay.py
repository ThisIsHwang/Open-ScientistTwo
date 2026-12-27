"""Local model routing contracts using synthetic events, without a live CLI."""

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from scientisttwo.backends import CodexBackend
from scientisttwo.live.runtime import Budget
from scientisttwo.process import ProcessResult
from scientisttwo.research import live_pilot as live
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.minimal_live_acceptance import _model_accounting, _roles
from scientisttwo.research.writer_models import CODEX_WRITER_MODEL, writer_models
from scientisttwo.store import IntegrityError, Store
from scientisttwo.studies import media_relay as relay
from test_native_live_execution import native_config, paper_config
from test_study_media_relay import Answer, policy, request


def fake_cli(log):
    def execute(argv, timeout, *, stdin, max_output_bytes):
        effort, = [arg for arg in argv if arg.startswith("model_reasoning_effort=")]
        log.append((argv[argv.index("--model") + 1], effort))
        Path(argv[argv.index("--output-last-message") + 1]).write_text('{"answer":"fixture"}')
        event = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}
        return ProcessResult(0, json.dumps(event), "", 0.01)
    return execute


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("base,legacy", [
    ("gpt-6.3-astra", False), ("gpt-6-astra", False), ("gpt-6.3-astra", True), ("gpt-6.2-sol", True)])
def test_local_controller_writes_then_reviews_and_replays_under_the_actual_models(
        tmp_path, monkeypatch, paper, base, legacy):
    config = paper_config(tmp_path) if paper else native_config(tmp_path)
    config.model = base
    if legacy:
        del config.implementation["research/writer_effort.py"]
        # Simulate the source identity under which the historical ledger was created.
        monkeypatch.setattr(live, "implementation_identity", lambda: config.implementation.copy())
    writer = "gpt-6.2-sol" if legacy else "gpt-6.3-astra"
    effort = "max" if legacy else "high"
    roles = ([("paperorchestra_model", {"upstream_role": "section_writing"}),
              ("paperorchestra_model", {"upstream_role": "format_review"})] if paper else
             [("initial_drafter", {}), ("writing_critic", {"upstream_role": "section_writing"})])
    log = []

    def run(self):
        self.store.set("live_spec_ref", self.store.put_json(self.config))
        for index, (role, inputs) in enumerate(roles):
            assert self.ask(f"local/{index}", role, inputs, Answer).answer == "fixture"

    monkeypatch.setattr(ResearchController, "run", run)
    with closing(Store(tmp_path / "campaign")) as store:
        runner = SimpleNamespace(budget=Budget(store, config))
        for _ in range(2):
            live.run_prepared_live(store, config, SimpleNamespace(context=dict), runner, allow_live=True,
                                   executable=sys.executable, process_executor=fake_cli(log))
        assert log == [(writer, f'model_reasoning_effort="{effort}"'), (base, 'model_reasoning_effort="max"')]
        assert sum(_roles(store, config).values()) == 2
        assert _model_accounting(store, config)["observed_tokens"] == 24
        if paper:
            live.paper_dispatches(store, config, completed=True)
        root = store.root / "model-ledger"
        assert relay.read_json(root / "policy.json", 4096)["allowed_models"] == list(writer_models(base, legacy=legacy))
        for entry in (root / "claims").iterdir():
            wire = relay.read_json(entry / "claim.json", relay.REQUEST_LIMIT)["request"]
            receipt = relay.read_json(entry / "dispatch.json", 16384)
            inputs = json.loads(wire["prompt"])["inputs"]
            writing = (wire["role"], inputs.get("upstream_role")) in (
                ("initial_drafter", None), ("paperorchestra_model", "section_writing"))
            assert receipt["model"] == wire["model"] == (writer if writing else base)
            assert receipt["reasoning_effort"] == (effort if writing else "max")
            if writing:
                if writer == base:
                    receipt["reasoning_effort"] = "high" if legacy else "max"
                else:
                    receipt["model"] = base
                (entry / "dispatch.json").write_bytes(relay.canonical(receipt))
        with pytest.raises(IntegrityError):
            _model_accounting(store, config)
        if paper:
            with pytest.raises(IntegrityError):
                live.paper_dispatches(store, config, completed=True)


@pytest.mark.parametrize("base", ["gpt-6-astra", "gpt-6.3-astra"])
def test_historical_single_model_replays_only_under_its_own_epoch(tmp_path, base):
    current = native_config(tmp_path, model=base)
    previous = current.model_copy(deep=True)
    del previous.implementation["research/writer_models.py"]
    del previous.implementation["research/writer_effort.py"]
    log = []
    direct = live.DirectPilotExecutor(tmp_path / "ledger", previous, time.time() + 60,
                                      executable=sys.executable, executor=fake_cli(log), allow_live=True)
    backend = CodexBackend(tmp_path / "agent", previous.model, executor=direct, allow_live=True, timeout=30)
    assert backend.invoke("draft_enhancer", {}, Answer).model == previous.model
    assert log == [(previous.model, 'model_reasoning_effort="max"')]
    saved = asdict(direct.policy)
    assert saved["allowed_models"] == (previous.model,)
    frozen = live.direct_policy_from_mapping(previous, saved)
    entry = next(direct.service.claims.iterdir())
    item = tuple(relay.read_json(entry / name, relay.REQUEST_LIMIT)
                 for name in ("claim.json", "dispatch.json", "response.json"))
    assert live._validated_dispatches([item], frozen)["tokens"] == 12
    with pytest.raises(IntegrityError):
        live.direct_policy_from_mapping(current, saved)
    with pytest.raises(IntegrityError):
        live.direct_policy_from_mapping(previous, {**saved, "allowed_models": writer_models(base, legacy=True)})
    item[1]["reasoning_effort"] = "high"
    (entry / "dispatch.json").write_bytes(relay.canonical(item[1]))
    with pytest.raises(relay.RelayError, match="effort policy"):
        direct.service.serve(item[0]["request"])
    assert len(log) == 1


def test_direct_writer_cannot_use_max_when_the_base_model_is_also_astra(tmp_path):
    config = native_config(tmp_path, model="gpt-6.3-astra")
    log = []
    direct = live.DirectPilotExecutor(tmp_path / "ledger", config, time.time() + 60,
                                      executable=sys.executable, executor=fake_cli(log), allow_live=True)
    backend = CodexBackend(tmp_path / "agent", config.model, executor=direct, allow_live=True, timeout=30)
    with pytest.raises(relay.RelayError, match="argv differs"):
        backend.invoke("draft_enhancer", {}, Answer)
    assert not log and not list(direct.service.claims.iterdir())


def test_direct_argv_and_validated_prompt_must_agree_before_any_dispatch(tmp_path):
    config = native_config(tmp_path)
    log = []
    direct = live.DirectPilotExecutor(tmp_path / "ledger", config, time.time() + 60,
                                      executable=sys.executable, executor=fake_cli(log), allow_live=True)
    backend = CodexBackend(tmp_path / "agent", config.model, executor=direct, allow_live=True, timeout=30)
    with pytest.raises(relay.RelayError, match="model differs"):
        backend.invoke("draft_enhancer", {}, Answer)
    with pytest.raises(relay.RelayError, match="role differs"):
        direct.service.serve(request(direct.policy, role="draft_enhancer", model=CODEX_WRITER_MODEL))
    with pytest.raises(relay.RelayError, match="model differs"):
        direct.service.serve(request(direct.policy, model=CODEX_WRITER_MODEL))
    assert not log and not list(direct.service.claims.iterdir())


def test_queue_stays_pinned_even_when_both_models_are_listed():
    base = "gpt-6-astra"
    queue = policy(model=base, allowed_models=writer_models(base))
    wire = request(queue, model=CODEX_WRITER_MODEL, role="paperorchestra_model", prompt=json.dumps({
        "role": "paperorchestra_model", "prompt_version": "scientisttwo-v1",
        "instructions": relay.INSTRUCTIONS, "inputs": {"upstream_role": "content_refinement"}}))
    relay.validate_request(wire, live.LocalPaperPolicy.from_mapping(asdict(queue)))
    with pytest.raises(relay.RelayError, match="model differs"):
        relay.validate_request(wire, queue)
    relay.validate_request({**wire, "model": base}, queue)
    with pytest.raises(relay.RelayError):
        live.LocalPilotPolicy.from_mapping({**asdict(queue), "allowed_models": (base, "other-model")})


@pytest.mark.parametrize("dedicated", ["gpt-6.2-sol", "gpt-6.3-astra"])
def test_dedicated_orchestra_is_frozen_across_roles_and_resume(tmp_path, monkeypatch, dedicated):
    config = paper_config(tmp_path)
    config.model = "gpt-6.3-astra"
    config.workflow.paperorchestra_codex_model = dedicated
    config.max_calls = 6
    roles = [("paperorchestra_model", {"upstream_role": role})
             for role in ("outline", "format_review", "peer_review", "section_writing")]
    roles.extend([("paperorchestra_bindings", {}), ("paper_meta", {})])
    log = []

    def run(self):
        self.store.set("live_spec_ref", self.store.put_json(self.config))
        for index, (role, inputs) in enumerate(roles):
            assert self.ask(f"local/{index}", role, inputs, Answer).answer == "fixture"

    monkeypatch.setattr(ResearchController, "run", run)
    with closing(Store(tmp_path / "campaign")) as store:
        runner = SimpleNamespace(budget=Budget(store, config))
        for _ in range(2):
            live.run_prepared_live(store, config, SimpleNamespace(context=dict), runner, allow_live=True,
                                   executable=sys.executable, process_executor=fake_cli(log))
        assert log == [(dedicated, 'model_reasoning_effort="max"')] * 5 + [
            (config.model, 'model_reasoning_effort="max"')]
        live.paper_dispatches(store, config, completed=True)
        assert sum(_roles(store, config).values()) == 6
        assert _model_accounting(store, config)["observed_tokens"] == 72
        config.workflow.paperorchestra_codex_model = "new-model"
        with pytest.raises(IntegrityError):
            live.paper_dispatches(store, config, completed=True)
