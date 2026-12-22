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
        assert argv.count('model_reasoning_effort="max"') == 1
        log.append(argv[argv.index("--model") + 1])
        Path(argv[argv.index("--output-last-message") + 1]).write_text('{"answer":"fixture"}')
        event = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}
        return ProcessResult(0, json.dumps(event), "", 0.01)
    return execute


@pytest.mark.parametrize("paper", [False, True])
def test_local_controller_writes_then_reviews_and_replays_under_the_actual_models(tmp_path, monkeypatch, paper):
    config = paper_config(tmp_path) if paper else native_config(tmp_path)
    config.model = "gpt-6.3-astra"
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
        assert log == [CODEX_WRITER_MODEL, config.model]
        assert sum(_roles(store, config).values()) == 2
        assert _model_accounting(store, config)["observed_tokens"] == 24
        if paper:
            live.paper_dispatches(store, config, completed=True)
        root = store.root / "model-ledger"
        assert relay.read_json(root / "policy.json", 4096)["allowed_models"] == [config.model, CODEX_WRITER_MODEL]
        for entry in (root / "claims").iterdir():
            wire = relay.read_json(entry / "claim.json", relay.REQUEST_LIMIT)["request"]
            receipt = relay.read_json(entry / "dispatch.json", 16384)
            assert receipt["model"] == wire["model"] and receipt["reasoning_effort"] == "max"
            if wire["model"] == CODEX_WRITER_MODEL:
                receipt["model"] = config.model
                (entry / "dispatch.json").write_bytes(relay.canonical(receipt))
        with pytest.raises(IntegrityError):
            _model_accounting(store, config)
        if paper:
            with pytest.raises(IntegrityError):
                live.paper_dispatches(store, config, completed=True)


def test_historical_single_model_replays_only_under_its_own_epoch(tmp_path):
    current = native_config(tmp_path)
    previous = current.model_copy(deep=True)
    del previous.implementation["research/writer_models.py"]
    log = []
    direct = live.DirectPilotExecutor(tmp_path / "ledger", previous, time.time() + 60,
                                      executable=sys.executable, executor=fake_cli(log), allow_live=True)
    backend = CodexBackend(tmp_path / "agent", previous.model, executor=direct, allow_live=True, timeout=30)
    assert backend.invoke("draft_enhancer", {}, Answer).model == previous.model
    assert log == [previous.model]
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
        live.direct_policy_from_mapping(previous, {**saved, "allowed_models": writer_models(previous.model)})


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
    base = "gpt-6.3-astra"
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
