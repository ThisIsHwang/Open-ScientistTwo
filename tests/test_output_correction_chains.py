"""A logical local request gets at most four paid dispatches across all failures."""
import json
from pathlib import Path

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.process import ProcessResult
from scientisttwo.research import live_pilot, output_recovery as recovery
from scientisttwo.research.contracts import ReviewerTasks
from scientisttwo.store import IntegrityError, canonical, digest
from test_local_codex_retries import COMPLETED, ERROR, KEY, campaign as campaign
from test_local_validation_recovery import Checked, PRIVATE


def sequence(c, monkeypatch, replies):
    """Script only the external process. Use the real relay, controller and ledger."""
    def issue(cli, argv, timeout, *, stdin, max_output_bytes):
        reply = replies[len(cli.calls)]
        cli.calls.append(stdin)
        if reply is None:
            events = [ERROR, COMPLETED]
        else:
            target = Path(argv[argv.index("--output-last-message") + 1])
            target.write_bytes(canonical(reply))
            events = [
                {"type": "thread.started"}, {"type": "turn.started"},
                {"type": "item.completed", "item": {"type": "agent_message",
                                                     "text": canonical(reply).decode()}},
                COMPLETED,
            ]
        return ProcessResult(0, "\n".join(map(json.dumps, events)), "", 0.05)

    monkeypatch.setattr(type(c.cli), "__call__", issue)


def extend(c, *, damage=None):
    parent = c.store.get("live_spec_ref")
    c.config.agent_output_retries = 3
    c.store.set("live_spec_ref", c.store.put_json(c.config))
    if damage != "absent":
        c.store.set("operator_parent_ref", c.store.put_json({
            "new_spec_sha256": "0" * 64 if damage == "hash" else digest(canonical(c.config)),
            "parent_refs": {"live_spec_ref": c.store.get("live_spec_ref") if damage == "old" else parent},
        }))


def planner(detail=None, *, overlap=False):
    return {"plans": [{
        "id": "run", "purpose": "test", "concern_ids": ["one"], "execution_kind": "repeat",
        "evaluation_split": "development", "seed_count": 1, "change_plan": None,
        "diagnostics": [{"kind": "metric", "metric": "accuracy", "detail": detail, "parameters": "{}"}],
    }], "unaddressed_concerns": [{"concern_ids": ["one"], "reason": "unavailable"}] if overlap else []}


def plan(c):
    def validate(value):
        if value.unaddressed_concerns:
            raise AgentOutputError("A concern cannot be both planned and explicitly unaddressed")

    return c.run(role="rebuttal_planner", schema=ReviewerTasks, validator=validate,
                 inputs={"concerns": [{"id": "one"}], "action_contract": {"metrics": ["accuracy"]}})


@pytest.mark.parametrize("damage", [None, "absent", "hash", "old"])
def test_prior_one_correction_epoch_never_reissues_or_rewrites_paid_attempts(campaign, monkeypatch, damage):
    c = campaign
    sequence(c, monkeypatch, [planner(PRIVATE), planner(overlap=True), planner()])
    c.config.agent_output_retries = 1
    for _ in range(2):
        with pytest.raises(AgentOutputError, match="allowance exhausted"):
            plan(c)
    assert len(c.cli.calls) == 2
    old = c.budget.summary()
    first = recovery.step_key(KEY, 1)
    refs = {prefix + key: c.store.get(prefix + key) for key in (KEY, first)
            for prefix in ("raw_request/", "request/", "agent-output/")}
    receipt = c.store.cached(recovery.PREFIX + KEY, c.store.json(refs["request/" + KEY]))
    assert receipt["correction"]["maximum_corrections"] == 1
    assert c.store.json(refs["agent-output/" + first])["maximum_corrections"] == 1
    extend(c, damage=damage)
    if damage:
        with pytest.raises(IntegrityError):
            plan(c)
        assert len(c.cli.calls) == 2
        return
    assert plan(c) == plan(c)
    assert len(c.cli.calls) == 3 and c.budget.summary()[:2] == old
    assert all(c.store.get(k) == v for k, v in refs.items())
    initial, _, final = map(json.loads, c.cli.calls)
    correction = final["inputs"].pop("output_correction")
    assert final == initial and correction["attempt"] == 2 and correction["maximum_corrections"] == 3
    assert "disjoint" in correction["instruction"] and "detail=null" in correction["instruction"]
    assert PRIVATE not in c.cli.calls[2]
    assert correction["rejected_output"]["unaddressed_concerns"] == planner(overlap=True)["unaddressed_concerns"]
    assert c.store.get("accepted-agent-output/" + KEY) == c.store.get("agent-output/" + recovery.step_key(KEY, 2))
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


def checked(c):
    def validate(value):
        if value.answer == "wrong":
            raise AgentOutputError("semantic fault")

    return c.run(schema=Checked, validator=validate)


@pytest.mark.parametrize("history", [
    [PRIVATE, PRIVATE, PRIVATE], ["wrong", PRIVATE, "wrong"], [PRIVATE, "wrong", PRIVATE],
    ["wrong", "wrong", "wrong"], [None, PRIVATE, "wrong"], [PRIVATE, None, "wrong"],
])
def test_flat_corrections_cover_mixed_domains_and_transport(campaign, monkeypatch, history):
    c = campaign
    c.config.agent_output_retries = 3
    sequence(c, monkeypatch, [{"answer": answer} if answer else None for answer in [*history, "ok"]])
    for _ in range(2):
        assert checked(c).answer == "ok"
    assert len(c.cli.calls) == 4
    assert all(PRIVATE not in prompt for prompt in c.cli.calls)
    assert all(r["key"].count("/output-correction/") <= 1 for r in c.budget.summary())
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("history", [
    [None, None, None, PRIVATE], [PRIVATE, "wrong", None, None],
    [None, "wrong", PRIVATE, "wrong"], [PRIVATE] * 4, ["wrong"] * 4,
])
def test_four_physical_dispatches_exhaust_a_single_persistent_allowance(campaign, monkeypatch, history):
    c = campaign
    c.config.agent_output_retries = 3
    sequence(c, monkeypatch, [{"answer": answer} if answer else None for answer in history])
    for _ in range(2):
        with pytest.raises((BackendError, AgentOutputError)):
            checked(c)
    assert len(c.cli.calls) == len(c.budget.summary()) == 4
    assert sum(row["tokens"] for row in c.budget.summary()) == 48


def test_replay_refuses_a_different_semantic_decision(campaign, monkeypatch):
    c = campaign
    c.config.agent_output_retries = 3
    sequence(c, monkeypatch, [{"answer": "wrong"}, {"answer": "ok"}])
    assert checked(c).answer == "ok"
    with pytest.raises(IntegrityError, match="validation proof changed"):
        c.run(schema=Checked, validator=lambda _: None)
    assert len(c.cli.calls) == 2


@pytest.mark.parametrize("first", [PRIVATE, "wrong", "ok"])
def test_accepted_max_one_proofs_survive_two_later_sealed_epochs(campaign, monkeypatch, first):
    c = campaign
    c.config.agent_output_retries = 1
    sequence(c, monkeypatch, [{"answer": first}, {"answer": "ok"}])
    expected = checked(c)
    before = c.budget.summary()
    refs = {k: c.store.get(k) for k in ("agent-output/" + KEY, "accepted-agent-output/" + KEY,
                                        "agent-output/" + recovery.step_key(KEY, 1))}
    extend(c)
    assert checked(c) == expected
    previous = c.store.get("live_spec_ref")
    previous_manifest = c.store.get("operator_parent_ref")
    c.config.max_prompt_chars += 1
    c.store.set("live_spec_ref", c.store.put_json(c.config))
    c.store.set("operator_parent_ref", c.store.put_json({
        "new_spec_sha256": digest(canonical(c.config)),
        "parent_refs": {"live_spec_ref": previous, "operator_parent_ref": previous_manifest},
    }))
    assert checked(c) == expected
    assert len(c.cli.calls) == len(before) and c.budget.summary() == before
    assert all(c.store.get(k) == v for k, v in refs.items())
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("index", [0, 1])
def test_accepted_pointer_cannot_target_either_rejected_proof(campaign, monkeypatch, index):
    c = campaign
    c.config.agent_output_retries = 3
    sequence(c, monkeypatch, [{"answer": v} for v in ["wrong", "wrong", "ok"]])
    checked(c)
    c.store.set("accepted-agent-output/" + KEY,
                c.store.get("agent-output/" + recovery.step_key(KEY, index)))
    with pytest.raises(IntegrityError, match="acceptance changed"):
        checked(c)
    assert len(c.cli.calls) == 3
