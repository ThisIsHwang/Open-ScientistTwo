"""Offline validation recovery through the real local controller and fake CLI."""

import json

import pytest
from pydantic import model_validator

from scientisttwo.backends import BackendError
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.live.runtime import LiveBudgetExhausted
from scientisttwo.models import Record
from scientisttwo.research import codex_retry, controller_resume, live_pilot, output_recovery
from scientisttwo.research.audit import _agent
from scientisttwo.research.contracts import ReviewerTasks
from scientisttwo.store import IntegrityError, canonical
from test_local_codex_retries import KEY, campaign as campaign, response_turn


PRIVATE = "private-invalid-answer"
NEXT = KEY + "/output-correction/1"


class Checked(Record):
    answer: str

    @model_validator(mode="after")
    def check(self):
        if self.answer == PRIVATE:
            raise ValueError("private-validator-text " + self.answer)
        return self


def setup(c, *, answer=None, stderr=""):
    response_turn(c, stderr, answer=answer or {"answer": PRIVATE})
    del c.cli.events[2]
    c.config.agent_output_retries = 1


def run(c, *, validator=lambda _: None, **kwargs):
    return c.run(schema=Checked, validator=validator, **kwargs)


def test_paid_domain_failure_uses_only_existing_correction_slot(campaign):
    c = campaign
    setup(c)
    checked = []
    assert run(c, validator=checked.append).answer == "paid-once"
    assert [answer.answer for answer in checked] == ["paid-once"]
    first, second = c.budget.summary()
    assert [(row["key"], row["status"], row["tokens"]) for row in (first, second)] == [
        ("model/" + KEY + "/0", "failed", 12), ("model/" + NEXT + "/0", "success", 12),
    ]
    fault = c.store.json(first["result_ref"])
    assert fault["usage_known"] and not fault["retryable"] and not fault["timeout"]
    assert not c.store.get("events/" + first["key"])
    request = c.store.json(c.store.get("request/" + KEY))
    assert c.store.cached("live-agent/" + KEY, request) is None
    receipt = c.store.cached(output_recovery.PREFIX + KEY, request)
    assert receipt["failure_ref"] == first["result_ref"]
    initial, new = map(json.loads, c.cli.calls)
    correction = new["inputs"].pop("output_correction")
    assert new == initial and correction == receipt["correction"]
    assert "rejected_output" not in correction and correction["attempt"] == 1
    for secret in (PRIVATE, "private-validator-text"):
        assert secret not in json.dumps([initial, new, receipt, fault])
    assert _agent(c.store, KEY)[1] == {"answer": "paid-once"}
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    assert controller_resume.settled(c.store, allow_timeout_retries=False)
    assert run(c).answer == "paid-once" and len(c.cli.calls) == 2
    assert c.budget.summary() == [first, second]


@pytest.mark.parametrize("variant", [0, 1])
def test_verified_startup_advisory_allows_only_strict_text_validation_correction(campaign, variant):
    c = campaign
    stderr = codex_retry._STARTUP_WARNINGS[variant]
    setup(c, stderr=stderr)
    c.cli.options = {"stderr_bytes": len(stderr.encode())}
    assert run(c).answer == "paid-once" and len(c.cli.calls) == 2
    assert [row["status"] for row in c.budget.summary()] == ["failed", "success"]
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("bad", [
    "media", "extra", "invalid_phase", "denial", "tool", "mixed", "missing", "modified", "usage", "unbilled",
])
def test_verified_startup_advisory_cannot_bypass_metadata_validation(campaign, bad):
    from scientisttwo.process import ProcessResult

    c = campaign
    stderr = codex_retry._STARTUP_WARNINGS[1]
    setup(c, stderr=stderr)
    events = c.cli.events
    if bad == "extra":
        events.insert(1, {"type": "turn.started"})
    elif bad == "invalid_phase":
        events[2]["item"]["phase"] = "commentary"
    elif bad == "denial":
        events[2]["item"]["refusal"] = "denied"
    elif bad == "tool":
        events[2]["item"]["type"] = "mcp_tool_call"
    elif bad == "mixed":
        stderr += "permission denied"
    elif bad == "missing":
        events.pop()
    elif bad == "modified":
        stderr = stderr.rstrip()
    elif bad in {"usage", "unbilled"}:
        events[-1] = {"type": "turn.completed", "usage": (
            {"input_tokens": 0, "output_tokens": 0} if bad == "unbilled" else {}
        )}
    raw = ProcessResult(0, "\n".join(map(json.dumps, events)), stderr, .1, stderr_bytes=len(stderr.encode()))
    assert not output_recovery.safe_metadata(raw, pure_text=bad != "media")


def test_metric_validation_sends_a_fixed_hint_without_echoing_the_rejected_plan(campaign):
    c = campaign
    def plan(detail):
        return {"plans": [{"id": "control", "purpose": "diagnostic", "concern_ids": ["one"],
                           "evaluation_split": "development", "seed_count": 1,
                           "execution_kind": "repeat", "change_plan": None,
                           "diagnostics": [{"kind": "metric", "metric": "accuracy",
                                            "detail": detail, "parameters": "{}"}]}],
                "unaddressed_concerns": []}

    setup(c, answer=plan(PRIVATE))
    c.cli.output = plan(None)
    response = c.run(role="rebuttal_planner", schema=ReviewerTasks,
                     inputs={"concerns": [{"id": "one"}], "action_contract": {"metrics": ["accuracy"]}},
                     validator=lambda _: None)
    assert response.plans[0].diagnostics[0].detail is None
    correction = json.loads(c.cli.calls[1])["inputs"]["output_correction"]
    assert "detail=null" in correction["errors"][0] and PRIVATE not in c.cli.calls[1]
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("bad", [
    "truncated", "invalid_wire", "bad_shape", "different", "extra", "missing", "unknown_usage",
    "error", "denial", "metadata", "refusal", "tool", "workspace", "disabled", "no_owner",
])
def test_only_verified_response_only_validation_can_correct(campaign, bad):
    c = campaign
    setup(c)
    kwargs = {}
    if bad == "truncated":
        c.cli.options = {"stdout_truncated": True}
    elif bad in ("invalid_wire", "bad_shape"):
        c.cli.failed_output = "{" if bad == "invalid_wire" else '{"answer":123}'
        c.cli.events[2]["item"]["text"] = c.cli.failed_output
    elif bad == "different":
        c.cli.events[2]["item"]["text"] = '{"answer":"other"}'
    elif bad == "extra":
        c.cli.events.insert(2, c.cli.events[2])
    elif bad == "missing":
        c.cli.failed_output = None
    elif bad == "unknown_usage":
        c.cli.events.pop()
    elif bad == "error":
        c.cli.events.insert(2, {"type": "error", "message": "permission denied"})
    elif bad == "denial":
        c.cli.stderr = "access rejected"
    elif bad == "metadata":
        c.cli.events[2]["item"]["refusal"] = "disallowed"
    elif bad == "refusal":
        c.cli.stderr = "refusal"
    elif bad == "tool":
        c.cli.events.insert(2, {"type": "item.completed", "item": {"type": "command_execution"}})
    elif bad == "workspace":
        kwargs["role"] = "paper_alignment"
    elif bad == "disabled":
        c.config.agent_output_retries = 0
    elif bad == "no_owner":
        kwargs["validator"] = None
    with pytest.raises(BackendError):
        run(c, **kwargs)
    assert len(c.cli.calls) == 1
    assert not c.store.get("request/" + NEXT)


@pytest.mark.parametrize("kind", ["calls", "tokens", "validation", "contract"])
def test_limits_are_preserved_even_on_resume(campaign, kind):
    c = campaign
    setup(c)
    error = LiveBudgetExhausted
    if kind == "calls":
        c.config.max_calls = 1
    elif kind == "tokens":
        c.config.token_stop_threshold = 12
    elif kind == "validation":
        c.cli.failures = 2
        error = BackendError
    else:
        error = AgentOutputError

    def reject(_):
        raise AgentOutputError("failed the semantic contract")

    for _ in range(2):
        with pytest.raises(error):
            run(c, validator=reject)
    assert len(c.cli.calls) == (1 if error is LiveBudgetExhausted else 2)


def test_interrupt_before_correction_revalidates_receipts_without_reissuing_initial_request(campaign, monkeypatch):
    c = campaign
    setup(c)
    original = c.budget.reserve

    def stop(key, kind, request):
        if key == "model/" + NEXT + "/0":
            raise KeyboardInterrupt
        return original(key, kind, request)

    with monkeypatch.context() as patch:
        patch.setattr(c.budget, "reserve", stop)
        with pytest.raises(KeyboardInterrupt):
            run(c)
    assert len(c.cli.calls) == 1
    with pytest.raises(IntegrityError, match="accepted correction"):
        live_pilot.paper_dispatches(c.store, c.config, completed=True)
    assert run(c).answer == "paid-once"
    assert len(c.cli.calls) == 2
    live_pilot.paper_dispatches(c.store, c.config, completed=True)


@pytest.mark.parametrize("damage", ["failure", "feedback", "accepted", "physical"])
def test_changed_rejection_chain_never_reconciles(campaign, damage):
    c = campaign
    setup(c)
    run(c)
    if damage == "failure":
        c.store.db.execute("DELETE FROM calls WHERE key=?", (output_recovery.PREFIX + KEY,))
    elif damage == "feedback":
        ref = c.store.get("raw_request/" + NEXT)
        request = c.store.json(ref)
        request["inputs"]["output_correction"]["errors"] = ["changed"]
        c.store.set("raw_request/" + NEXT, c.store.put_json(request))
    elif damage == "accepted":
        c.store.set("accepted-agent-output/" + KEY, None)
    else:
        first = c.budget.summary()[0]
        identifier = c.store.json(first["result_ref"])["dispatch_id"]
        response = c.store.root / "model-ledger/claims" / identifier / "response.json"
        raw = json.loads(response.read_bytes())
        raw["response"] = '{"answer":"changed"}'
        response.write_bytes(canonical(raw))
    with pytest.raises(IntegrityError):
        live_pilot.paper_dispatches(c.store, c.config, completed=True)
    assert len(c.cli.calls) == 2


def test_prior_completed_rejection_can_use_separate_pinned_claims(campaign, monkeypatch, tmp_path):
    import shutil
    from types import SimpleNamespace

    c = campaign
    setup(c)
    original = output_recovery.reject
    with monkeypatch.context() as patch:
        patch.setattr(output_recovery, "reject", lambda *_: None)
        with pytest.raises(BackendError, match="invalid structured Codex output"):
            run(c)
    first, = c.budget.summary()
    assert first["status"] == "failed"
    policy = live_pilot.LocalPaperPolicy.from_mapping(
        json.loads((c.store.root / "model-ledger/policy.json").read_bytes()))
    parent = SimpleNamespace(policy=policy, claims=tmp_path / "archived-claims")
    shutil.copytree(c.store.root / "model-ledger/claims", parent.claims)
    seal = {path: path.read_bytes() for path in parent.claims.glob("*/*.json")}
    receipt = output_recovery.certify(c.store, policy, KEY, Checked, claims=parent.claims)
    assert receipt["failure_ref"] == first["result_ref"]
    assert not c.store.db.execute("SELECT 1 FROM calls WHERE key=?", (output_recovery.PREFIX + KEY,)).fetchone()

    def correction(controller, key, schema):
        return original(controller, key, schema, predecessor=parent)

    monkeypatch.setattr(output_recovery, "reject", correction)
    c.store.set("live_state", {"stage": "review", "status": "blocked", "outcome": "blocked"})
    assert run(c).answer == "paid-once"
    event, = c.store.db.execute("SELECT * FROM events WHERE key GLOB 'live/resumed/*'")
    assert event["key"] == "live/resumed/model/" + NEXT + "/0"
    assert c.store.get("live_state")["status"] == "running" and not c.store.get("live_state").get("outcome")
    assert len(c.cli.calls) == 2 and c.budget.summary()[0] == first
    assert {path: path.read_bytes() for path in parent.claims.glob("*/*.json")} == seal
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
