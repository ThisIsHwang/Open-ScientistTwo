"""Exercise the real MCP subprocess, Codex relay and SQLite, with fake inference and runner."""

import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError
from scientisttwo.live.models import Candidate, Observation
from scientisttwo.live.runtime import AmbiguousCall, Budget
from scientisttwo.process import ExperimentWait, ProcessResult, run_process
from scientisttwo.research import live_pilot, paper_tools
from scientisttwo.research.agent_execution import (
    execute_experiment,
    verify_dispatch,
    verify_execution,
)
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.paper_audit import _verify_tool_calls
from scientisttwo.store import IntegrityError, Store, canonical, digest
from scientisttwo.studies import media_relay
from test_native_live_execution import paper_config


KEY = "method/0/subset"
TURN = {"type": "turn.completed", "usage": {"input_tokens": 4, "output_tokens": 2}}


def _event(name):
    return {
        "type": "item.completed",
        "item": {
            "type": "mcp_tool_call",
            "server": "scientisttwo",
            "tool": name,
            "status": "completed",
        },
    }


def test_only_executor_can_use_experiment_tool():
    event = _event("run_experiment")
    allowed = json.dumps(event)
    assert media_relay.safe_events(allowed, paper_tools_enabled=True)[1]
    assert media_relay.safe_events(allowed, paper_tools_enabled=True, execution=True)[1] is None
    assert paper_tools.completed([event], execution=True)
    assert not paper_tools.completed([event], execution=False)
    assert not paper_tools.completed([event, event], execution=True)
    for name in (*paper_tools.TOOLS, "shell"):
        assert media_relay.safe_events(
            json.dumps(_event(name)), paper_tools_enabled=True, execution=True
        )[1]


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    config = paper_config(tmp_path)
    store = Store(tmp_path / "campaign")
    budget = Budget(store, config)
    store.set("live_spec_ref", store.put_json(config))
    store.set("paper/protocol", store.put_json({"execution": "agent_tool"}))
    candidate = Candidate(
        files=[{"path": "model.py", "content": "N = 1\n"}],
        command=["python", "model.py"],
        description="fixture",
    )
    state = SimpleNamespace(
        calls=0,
        runs=0,
        mode="ok",
        logs=[],
        store=store,
        config=config,
        origin_key=None,
        key=KEY,
        phase="subset",
        seeds=[43],
        candidate=candidate,
        budget=budget,
    )

    def measure(key, submitted, phase, seeds):
        state.runs += 1
        assert (
            key == state.key
            and submitted == candidate
            and phase == state.phase
            and seeds == state.seeds
        )
        assert state.runs == 1
        if state.mode == "long":
            time.sleep(4.25)
        protocol = {"phase": phase, "seeds": seeds}
        request = {"candidate": submitted.model_dump(), "protocol": digest(canonical(protocol))}
        assert not budget.reserve("experiment/" + key, "experiment", request)
        if state.mode == "crash":
            raise IntegrityError("runner stopped")
        success = state.mode != "experiment_failed"
        result = Observation(
            id=key,
            status="success" if success else "execution_failed",
            phase=phase,
            metric="process_seconds",
            value=2 if success else None,
            values=[2] if success else [],
            code_ref=store.put_json(submitted),
            protocol_hash=request["protocol"],
            protocol_ref=store.put_json(protocol),
            prediction_refs=[store.put_json([1])] if success else [],
            log_refs=[store.put_json({"log_ref": store.put(b"measured log", suffix="log")})],
        )
        budget.finish("experiment/" + key, result.status, result, 0.2)
        store.cache("development/" + key, request, result)
        return result

    def model(argv, timeout, *, stdin, max_output_bytes):
        state.calls += 1
        prompt = json.loads(stdin)
        assert prompt["role"] == "experiment_executor"
        assert prompt["instructions"] == paper_tools.EXECUTION_INSTRUCTIONS
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        args = {
            k.split("=")[0].split(".")[-1]: json.loads(k.split("=", 1)[1])
            for k in argv
            if k.startswith("mcp_servers.scientisttwo.")
        }
        assert args["enabled_tools"] == ["run_experiment"] and args["tool_timeout_sec"] > 0
        events = [_event("run_experiment"), TURN]
        receipt = {"observation_sha256": "a" * 64}
        if state.mode != "forged":
            calls = [
                ("tools/list", {}),
                ("tools/call", {"name": "run_experiment", "arguments": {"command": ["anything"]}}),
                ("tools/call", {"name": "read_file", "arguments": {"path": "model.py"}}),
                ("tools/call", {"name": "run_experiment", "arguments": {}}),
                ("tools/call", {"name": "run_experiment", "arguments": {}}),
            ]
            data = "".join(
                json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}) + "\n"
                for n, (method, params) in enumerate(calls)
            )
            cli = subprocess.run(
                [args["command"], *args["args"]],
                input=data,
                text=True,
                capture_output=True,
                check=True,
                timeout=8,
            )
            replies = [json.loads(line)["result"] for line in cli.stdout.splitlines()]
            assert [r["name"] for r in replies[0]["tools"]] == ["run_experiment"]
            assert all(replies[i]["isError"] for i in (1, 2, 4))
            if state.mode != "crash":
                tool = json.loads(replies[3]["content"][0]["text"])
                state.logs.append(tool)
                receipt = tool["receipt"]
                assert tool["execution_logs"][0]["tail"] == "measured log"
            else:
                assert replies[3]["isError"]
        if state.mode == "tamper":
            receipt["observation_sha256"] = "b" * 64
        if state.mode == "missing_event":
            events.pop(0)
        if state.mode == "transient" and state.calls == 1:
            events.insert(0, {"type": "error", "message": "mock private transport text"})
        Path(argv[argv.index("--output-last-message") + 1]).write_bytes(canonical(receipt))
        return ProcessResult(0, "\n".join(map(json.dumps, events)), "", 0.1)

    def role(controller):
        return execute_experiment(
            controller,
            state.key,
            state.candidate,
            state.phase,
            seeds=state.seeds,
            origin_key=state.origin_key,
        )

    monkeypatch.setattr(ResearchController, "run", role)
    state.run = lambda executable=None: live_pilot.run_prepared_live(
        store,
        config,
        SimpleNamespace(context=dict),
        SimpleNamespace(budget=budget, execute=measure),
        allow_live=True,
        executable=executable or sys.executable,
        process_executor=run_process if executable else model,
        allow_timeout_retries=bool(executable),
    )
    try:
        yield state
    finally:
        store.close()


@pytest.mark.parametrize("mode", ["long", "timeout_after_measurement"])
def test_active_cli_timer_and_single_measured_interval(campaign, tmp_path, mode):
    c = campaign
    c.mode = mode
    c.config.call_seconds = 4
    c.store.set("live_spec_ref", c.store.put_json(c.config))
    command = tmp_path / "offline-execution-cli"
    command.write_text(
        "#!"
        + sys.executable
        + "\n"
        + f"event={_event('run_experiment')!r}\ncompleted={TURN!r}\n"
        + f"timeout={mode != 'long'}\n"
        + """
import json,pathlib,subprocess,sys,time
sys.stdin.read()
args={v.split("=")[0].split(".")[-1]:json.loads(v.split("=",1)[1])
      for v in sys.argv if v.startswith("mcp_servers.scientisttwo.")}
request={"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"run_experiment","arguments":{}}}
proc=subprocess.run([args["command"],*args["args"]],input=json.dumps(request)+"\\n",text=True,
                    capture_output=True,check=True)
data=json.loads(json.loads(proc.stdout)["result"]["content"][0]["text"])
assert data["measurement"]["value"]==2
print(json.dumps(event),flush=True)
first=pathlib.Path(__file__).with_suffix(".first")
if not first.exists():
    first.write_text(json.dumps(data["receipt"]))
    if timeout:
        time.sleep(10)
assert json.loads(first.read_text())==data["receipt"]
pathlib.Path(sys.argv[sys.argv.index("--output-last-message")+1]).write_text(json.dumps(data["receipt"]))
print(json.dumps(completed))
"""
    )
    command.chmod(0o700)
    observed = c.run(command)
    assert observed.value == 2 and c.run(command) == observed
    assert c.runs == 1 and command.with_suffix(".first").is_file()
    models = [row for row in c.budget.summary() if row["kind"] == "model"]
    assert [row["tokens"] for row in models] == ([6] if mode == "long" else [None, 6])
    assert _verify_tool_calls(c.store, c.config) == 1
    files = c.store.root / "model-ledger" / "claims"
    receipts = sorted(
        (json.loads(p.read_text()) for p in files.glob("*/dispatch.json")),
        key=lambda item: item["started_at"],
    )
    first = receipts[0]
    wait = first["cli_diagnostics"]["experiment_wait_seconds"]
    assert wait > 0
    if mode == "long":
        assert wait >= 4.25 and first["completed_at"] - first["started_at"] > c.config.call_seconds
    else:
        assert receipts[1]["cli_diagnostics"]["experiment_wait_seconds"] == 0
    for receipt in receipts:
        path = next(
            p.parent for p in files.glob("*/dispatch.json") if json.loads(p.read_text()) == receipt
        )
        wire = json.loads((path / "claim.json").read_text())["request"]
        output = json.loads((path / "response.json").read_text())["response"]
        receipt["cli_diagnostics"]["experiment_wait_seconds"] += 0.1
        with pytest.raises(IntegrityError):
            verify_dispatch(c.store, wire, receipt, output, expires_at=c.store.get("live_deadline"))


def test_campaign_deadline_still_stops_the_cli_while_waiting():
    clock = ExperimentWait(time.time() + 0.5)
    with clock:
        result = run_process(
            [sys.executable, "-I", "-S", "-c", "import time; time.sleep(5)"],
            0.1,
            experiment_wait=clock,
        )
    assert result.timed_out and 0.3 <= result.seconds < 3
    with pytest.raises(ValueError):
        with clock:
            pytest.fail("An execution cannot claim a second waiting interval")


@pytest.mark.parametrize("mode", ["ok", "experiment_failed", "transient"])
def test_runner_measurement_and_replay(campaign, mode):
    c = campaign
    c.mode = mode
    observation = c.run()
    assert observation.value == (None if mode == "experiment_failed" else 2)
    assert c.logs[0]["measurement"]["value"] == observation.value
    assert c.run() == observation
    assert c.runs == 1 and c.calls == (2 if mode == "transient" else 1)
    assert all(item == c.logs[0] for item in c.logs)
    assert sum(row["tokens"] for row in c.budget.summary()) == c.calls * 6
    assert _verify_tool_calls(c.store, c.config) == 1
    if mode == "transient":
        assert not c.store.get("events/model/execution/" + KEY + "/0")
        assert c.store.get("events/model/execution/" + KEY + "/1")
    request = c.store.json(c.store.get("request/execution/" + KEY))
    with pytest.raises(IntegrityError):
        verify_execution(c.store, "execution/" + KEY, request, {"observation_sha256": "a" * 64})
    c.candidate = c.candidate.model_copy(update={"description": "different"})
    with pytest.raises(IntegrityError):
        c.run()
    assert c.runs == 1


@pytest.mark.parametrize("mode", ["missing_event", "forged", "tamper", "crash"])
def test_no_fabricated_or_duplicate_execution(campaign, mode):
    c = campaign
    c.mode = mode
    with pytest.raises(IntegrityError if mode == "crash" else BackendError):
        c.run()
    assert c.runs == (0 if mode == "forged" else 1)
    assert c.calls == 1
    assert not c.store.db.execute(
        "SELECT 1 FROM calls WHERE key LIKE 'live-agent/execution/%'"
    ).fetchone()


def test_shared_rebuttal_measurement_has_one_coder_receipt(campaign, monkeypatch):
    c = campaign
    c.key = "review/1/matched/1"
    c.phase = "rebuttal"
    c.origin_key = "review/1/0/code"
    monkeypatch.setattr(
        "scientisttwo.research.audit._agent",
        lambda store, key: ({"role": "rebuttal_coder", "key": key}, {"action": "ReuseSnapshot"}),
    )
    observed = c.run()
    task = c.store.json(c.store.get("request/execution/" + c.key))["inputs"]["experiment"]
    assert task["origin"]["key"] == c.origin_key and task["origin"]["role"] == "rebuttal_coder"
    assert task["coder_turn"] == 2 and task["candidate_sha256"] == digest(canonical(c.candidate))
    c.origin_key = "review/1/1/code"
    assert c.run() == observed
    c.seeds = [44]
    with pytest.raises(IntegrityError):
        c.run()
    assert c.calls == c.runs == 1


def test_coder_mismatch_is_blocked_before_dispatch(campaign, monkeypatch):
    c = campaign
    c.origin_key = "method/0/implement"
    monkeypatch.setattr(
        "scientisttwo.research.audit._agent",
        lambda store, key: ({"role": "implement"}, {"files": []}),
    )
    with pytest.raises(IntegrityError):
        c.run()
    assert not c.calls and not c.runs


def test_reserved_run_without_a_receipt_blocks_before_dispatch(campaign):
    c = campaign
    assert not c.budget.reserve("experiment/" + KEY, "experiment", {"unfinished": True})
    with pytest.raises(AmbiguousCall):
        c.run()
    assert not c.calls and not c.runs


@pytest.mark.parametrize("closed", ["live_frozen", "paper/result"])
def test_closed_campaign_cannot_trigger_a_runner(campaign, closed):
    c = campaign
    c.store.set(closed, c.store.put_json({"closed": True}))
    with pytest.raises(IntegrityError):
        execute_experiment(SimpleNamespace(store=c.store), KEY, c.candidate, "subset")
    assert not c.calls and not c.runs


@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("phase", ["subset", "full"])
def test_default_execution_seeds_follow_adapter_protocol(campaign, phase, grid):
    c = campaign
    configured = {"subset": [42], "full": [42, 43]}
    grid_seeds = {"subset": [1, 2], "full": [3, 4, 5]}

    def capture(key, role, inputs, schema):
        assert inputs["experiment"]["seeds"] == (grid_seeds if grid else configured)[phase]
        raise BackendError("intercepted before dispatch")

    controller = SimpleNamespace(
        store=c.store,
        paper_mode=True,
        backend=SimpleNamespace(synthetic=False, paper_harness=True),
        config=SimpleNamespace(
            development=SimpleNamespace(benchmark_grid=grid, seeds=configured["full"])
        ),
        adapter=SimpleNamespace(grid=SimpleNamespace(phase_seeds=grid_seeds.__getitem__)),
        ask=capture,
    )
    with pytest.raises(BackendError, match="intercepted"):
        execute_experiment(controller, KEY, c.candidate, phase)

@pytest.mark.parametrize("complete", [True, False])
def test_committed_runner_feedback_can_be_derived_only_from_matching_records(campaign, complete):
    from scientisttwo.research.agent_execution import _Execution

    c = campaign
    result = c.run()
    task = c.store.json(c.store.get("request/execution/" + KEY))["inputs"]["experiment"]
    proof = c.store.cached("agent-execution/" + KEY, task)
    with c.store.db:
        c.store.db.execute("DELETE FROM calls WHERE key=?", ("agent-execution/" + KEY,))
        if not complete:
            c.store.db.execute("DELETE FROM calls WHERE key=?", ("development/" + KEY,))
    action = _Execution(SimpleNamespace(store=c.store), task, c.candidate)
    if complete:
        assert action.preflight() == proof
        assert result.status == "success"
    else:
        with pytest.raises(IntegrityError):
            action.preflight()
        assert c.store.cached("agent-execution/" + KEY, task) is None
    assert c.calls == c.runs == 1
