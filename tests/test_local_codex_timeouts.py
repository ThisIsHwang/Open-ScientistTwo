"""Use a disposable local executable with a real CLI process and child. No models."""

import json
import os
import sys

import pytest
from typer.testing import CliRunner

from scientisttwo.backends import BackendError, failure_diagnostic
from scientisttwo.live import cli, reporting
from scientisttwo.live.runtime import LiveBudgetExhausted
from scientisttwo.process import ProcessResult
from scientisttwo.research import codex_retry, live_pilot
from scientisttwo.store import IntegrityError, canonical
from test_local_codex_retries import KEY, campaign as campaign


def executable(c, results):
    c.config.call_seconds = 4  # Allow 2 s for process startup under load plus the 2 s relay margin.
    directory = c.store.root.parent
    command = directory / "offline-cli"
    counter = directory / "calls"
    command.write_text("#!" + sys.executable + "\n" + f"directory={str(directory)!r}\nresults={results!r}\nadvisory={codex_retry._APPROVAL_ADVISORY!r}\n" + '''
import json,os,pathlib,sys,subprocess,time
directory=pathlib.Path(directory)
counter=directory/"calls"
prompt=sys.stdin.read()
with counter.open("a") as f:
    f.write(str(os.getpid())+"\\n")
mode=results[len(counter.read_text().splitlines())-1]
completed={"type":"turn.completed","usage":{"input_tokens":9,"output_tokens":3}}
def send(event):
    print(json.dumps(event),flush=True)
if mode=="success":
    pathlib.Path(sys.argv[sys.argv.index("--output-last-message")+1]).write_text('{"answer":"ok"}')
    send(completed)
    sys.exit(0)
if mode=="error":
    send({"type":"error","message":"stream disconnected"})
    send(completed)
    sys.exit(0)
if mode=="child":
    process=subprocess.Popen([sys.executable,"-I","-S","-c","import time;time.sleep(8)"])
    (directory/"child").write_text(str(process.pid))
if mode=="known":
    send(completed)
elif mode in ("disconnect", "mixed", "unclassified"):
    send({"type":"thread.started"})
    send({"type":"turn.started"})
    send({"type":"error","message":"stream disconnected"})
    second={"mixed":"safety refusal","unclassified":"unknown problem"}.get(mode,"connection closed")
    send({"type":"error","message":second})
elif mode in ("waiting", "silent", "legacy"):
    send({"type":"thread.started"})
    send({"type":"turn.started"})
    sys.stderr.write(advisory)
    sys.stderr.flush()
    if mode!="silent":
        for i in range(1,4):
            msg=f"Reconnecting... {i}/5 (connection reset by peer)" if mode=="waiting" else "Reconnecting... (other)"
            send({"type":"error","message":msg,"item":None})
elif mode=="advisory":
    send({"type":"thread.started"})
    send({"type":"turn.started"})
    sys.stderr.write(advisory)
    sys.stderr.flush()
    for i in range(1,4):
        send({"type":"error","message":f"Reconnecting... {i}/5 (stream disconnected before completion: connection reset by peer)","item":None})
elif mode=="notices":
    send({"type":"thread.started","thread_id":"00000000-0000-0000-0000-000000000001"})
    send({"type":"turn.started"})
    for i in range(1,4):
        send({"type":"error","message":f"Reconnecting... {i}/5 (stream closed before response.completed: websocket closed)"})
        print("WARN codex_core::stream: idle timeout waiting for SSE", file=sys.stderr, flush=True)
elif mode=="auth":
    print("authentication failed",file=sys.stderr,flush=True)
elif mode=="unsafe":
    send({"type":"item.completed","item":{"type":"command_execution"}})
elif mode=="refusal":
    send({"type":"error","message":"safety refusal"})
elif mode=="ambiguous":
    print("{",flush=True)
elif mode=="policy":
    print("permission denied",file=sys.stderr,flush=True)
elif mode=="truncated":
    print("X"*4300000,flush=True)
elif mode=="invalid":
    send({"type":"turn.completed","usage":{"input_tokens":5}})
elif mode=="output":
    pathlib.Path(sys.argv[sys.argv.index("--output-last-message")+1]).write_text("partial")
else:
    send({"type":"turn.started"})
time.sleep(8)
''')
    command.chmod(0o700)

    def run(*, approved=True, **kwargs):
        return c.run(executable=command, allow_timeout_retries=approved, **kwargs)

    run.counter = counter
    run.command = command
    return run


def test_reaped_group_unknown_usage_and_audited_resume(campaign):
    c = campaign
    run = executable(c, ["child", "success", "success"])
    with pytest.raises(BackendError, match="--allow-timeout-retries"):
        run(approved=False)
    pid = int(run.counter.read_text())
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    assert (run.counter.parent / "child").is_file()
    rows = c.budget.summary()
    assert len(rows) == 1 and rows[0]["tokens"] is None
    failed = c.store.json(rows[0]["result_ref"])
    assert failed["timeout"] and not failed["usage_known"] and failed["observed_tokens"] is None
    with pytest.raises(BackendError, match="--allow-timeout-retries"):
        run(approved=False)
    assert run().answer == "ok"
    assert run(key="next").answer == "ok"
    assert run().answer == "ok"
    assert len(run.counter.read_text().splitlines()) == 3
    assert [r["tokens"] for r in c.budget.summary()] == [None, 12, 12]
    summary = c.store.json(c.store.get("live_pilot_model_accounting"))
    assert summary["unknown_calls"] == [failed["dispatch_id"]]
    assert summary["known_observed_tokens"] == 24 and summary["total_tokens"] is None
    assert not summary["usage_complete"] and summary["claimed_calls"] == 3
    live_pilot.paper_dispatches(c.store, c.config, completed=True)
    c.store.set("live_state", {"outcome": "fixture", "status": "complete", "reason": "offline"})
    reporting.write_report(c.store, c.config, synthetic=False)
    report = c.store.json(c.store.get("live_summary_ref"))
    assert report["unknown_usage_operations"] == ["model/" + KEY + "/0"]
    assert report["unknown_usage_attempts"] == 1 and report["total_tokens"] is None
    assert report["known_observed_tokens"] == 24 and not report["usage_complete"]
    summary.update(usage_complete=True, unknown_calls=[], total_tokens=24)
    c.store.set("live_pilot_model_accounting", c.store.put_json(summary))
    with pytest.raises(IntegrityError):
        live_pilot.paper_dispatches(c.store, c.config, completed=True)


def test_mixed_failures_share_exact_cap(campaign):
    c = campaign
    run = executable(c, ["error", "timeout", "known", "error", "success"])
    for _ in range(2):
        with pytest.raises(BackendError, match="retry limit"):
            run()
    assert [r["tokens"] for r in c.budget.summary()] == [12, None, 12, 12]
    assert len(run.counter.read_text().splitlines()) == 4


@pytest.mark.parametrize("mode", ["auth", "policy", "refusal", "ambiguous", "truncated", "invalid", "unsafe", "output",
                                  "mixed", "unclassified"])
def test_nonrecoverable_timeout_does_not_dispatch(campaign, mode):
    c = campaign
    run = executable(c, [mode, "success"])
    with pytest.raises(BackendError):
        run()
    with pytest.raises(IntegrityError):
        run()
    assert len(run.counter.read_text().splitlines()) == 1
    path, = (c.store.root / "model-ledger/claims").glob("*/dispatch.json")
    expected = "unsafe_or_partial_response" if mode == "output" else "unsafe_or_unrecognized_stream"
    assert json.loads(path.read_text())["cli_diagnostics"]["timeout_blocked"] == expected


def test_missing_group_proof_fails_closed(campaign, monkeypatch):
    c = campaign
    run = executable(c, ["timeout", "success"])
    monkeypatch.setattr("scientisttwo.process._group_gone", lambda _: False)
    with pytest.raises(BackendError):
        run()
    assert len(run.counter.read_text().splitlines()) == 1
    path, = (c.store.root / "model-ledger/claims").glob("*/dispatch.json")
    assert json.loads(path.read_text())["cli_diagnostics"]["timeout_blocked"] == "unconfirmed_group_cancellation"
    with pytest.raises(IntegrityError):
        run()


@pytest.mark.parametrize("damage", ["pgid", "usage", "approval", "changed-input", "executable", "deadline"])
def test_authenticity_and_binding_required(campaign, damage, monkeypatch):
    c = campaign
    run = executable(c, ["timeout", "success"])
    with pytest.raises(BackendError):
        run(approved=False)
    folder, = (c.store.root / "model-ledger/claims").iterdir()
    path = folder / "dispatch.json"
    info = json.loads(path.read_text())
    kwargs = {}
    expected = IntegrityError
    if damage == "pgid":
        info["cli_diagnostics"]["paper_timeout"]["pgid"] += 1
    elif damage == "usage":
        info["observed_tokens"] = 0
        info["usage_status"] = "known"
    elif damage == "approval":
        info["allow_timeout_retries"] = True
    elif damage == "changed-input":
        kwargs = {"inputs": {"evidence": "altered"}}
    elif damage == "executable":
        run.command.write_text(run.command.read_text() + "\n")
    elif damage == "deadline":
        expected = LiveBudgetExhausted
        deadline = c.store.get("live_deadline")
        monkeypatch.setattr("time.time", lambda: deadline + 1)
    path.write_bytes(canonical(info))
    with pytest.raises(expected):
        run(**kwargs)
    assert len(run.counter.read_text().splitlines()) == 1


@pytest.mark.parametrize("limit", ["max_calls", "token_stop_threshold"])
def test_known_timeout_consumes_call_and_token_budgets(campaign, limit):
    c = campaign
    setattr(c.config, limit, 1 if limit == "max_calls" else 12)
    run = executable(c, ["known", "success"])
    with pytest.raises(LiveBudgetExhausted):
        run()
    assert c.budget.summary()[0]["tokens"] == 12 and len(run.counter.read_text().splitlines()) == 1


def test_failed_timeout_harness_cannot_supply_its_own_termination_proof(campaign):
    c = campaign
    c.cli.options = {"timed_out": True}
    c.cli.code = -9
    c.cli.events = [{"type": "turn.started"}]
    with pytest.raises(BackendError):
        c.run(allow_timeout_retries=True)
    assert len(c.cli.calls) == 1


def test_direct_run_and_resume_cli_retry_options(campaign, monkeypatch):
    from scientisttwo.cli import app

    c = campaign
    manifest = c.store.root.parent / "manifest.json"
    manifest.write_bytes(canonical(c.config))
    c.store.set("live_spec_ref", c.store.put_json(c.config))
    seen = []
    monkeypatch.setattr(cli, "execute", lambda *args, **kwargs: seen.append(kwargs["allow_timeout_retries"]))
    for args in (["run", str(manifest)], ["resume"]):
        for options in ([], ["--allow-timeout-retries"], ["--no-allow-timeout-retries"]):
            result = CliRunner().invoke(cli.app, args + [str(c.store.root), "--allow-live", *options])
            assert result.exit_code == 0, result.exception
    result = CliRunner().invoke(app, ["run", str(manifest), "--allow-live", "--allow-timeout-retries"])
    assert result.exit_code == 0, result.exception
    assert seen == [None, True, False, None, True, False, True]
    assert cli._timeout_policy(c.store, c.config, None) is True
    assert cli._timeout_policy(c.store, c.config, False) is False
    c.store.set("paper/cli_timeout_recovery", False)
    assert cli._timeout_policy(c.store, c.config, None) is False
    assert cli._timeout_policy(c.store, c.config, True) is True


def test_cli_default_excludes_suites_and_pilots(campaign):
    c = campaign
    c.store.set("suite_owner", "owner")
    assert cli._timeout_policy(c.store, c.config, None) is False
    c.store.set("suite_owner", None)
    c.config.development.adapter = "bundled-pilot"
    assert cli._timeout_policy(c.store, c.config, None) is False


def test_timeout_permission_rejected_outside_local_paper(campaign):
    c = campaign
    c.config.development.adapter = "bundled-pilot"
    with pytest.raises(ValueError, match="direct local"):
        c.run(allow_timeout_retries=True)
    assert not c.cli.calls and not c.budget.summary()

def test_two_disconnects_before_reaped_timeout_are_audited(campaign):
    run = executable(campaign, ["disconnect", "success"])
    assert run().answer == "ok"
    assert [row["tokens"] for row in campaign.budget.summary()] == [None, 12]
    root = campaign.store.root / "model-ledger/claims"
    receipts = [json.loads(path.read_text()) for path in root.glob("*/dispatch.json")]
    failed, = [r for r in receipts if r["timed_out"]]
    assert failed["cli_diagnostics"]["paper_timeout"]["transport_error_events"] == 2
    live_pilot.paper_dispatches(campaign.store, campaign.config, completed=True)


def test_empty_writer_transport_notices_preserve_unknown_cost_and_cancellation(campaign):
    run = executable(campaign, ["notices", "success"])
    request = {"role": "paperorchestra_model", "inputs": {"upstream_role": "section_writing"}}
    with pytest.raises(BackendError, match="--allow-timeout-retries"):
        run(approved=False, **request)
    assert run(**request).answer == "ok"
    assert run(**request).answer == "ok"
    assert len(run.counter.read_text().splitlines()) == 2
    assert [row["tokens"] for row in campaign.budget.summary()] == [None, 12]
    live_pilot.paper_dispatches(campaign.store, campaign.config, completed=True)
    folder = campaign.store.root / "model-ledger/claims"
    failed, = [path for path in folder.glob("*/dispatch.json") if json.loads(path.read_text())["timed_out"]]
    receipt = json.loads(failed.read_text())
    process = json.loads(failed.with_name("response.json").read_text())["process"]
    assert json.loads(process["stderr"])["diagnostic_categories"] == ["unknown"]
    info = receipt["cli_diagnostics"]
    assert info["jsonl"]["event_counts"] == {"thread.started": 1, "turn.started": 1, "error": 3}
    assert not info["jsonl"]["completed_count"] and info["original_process"]["code"] == -9
    assert info["paper_timeout"]["group_gone"] and info["timeout_error_counts"]["stream_ended"] == 3
    assert info["paper_timeout"]["response_only_notices"]["stderr_notices"] == 3
    assert "Reconnecting" not in failed.read_text() and "codex_core" not in failed.read_text()
    assert codex_retry._timeout(receipt, process, None, request)
    for invalid in [
        {"role": "experiment_executor", "inputs": {}},
        {"role": "paper_alignment", "inputs": {}},
        {"role": "paperorchestra_model", "inputs": {"upstream_role": "plot_code"}},
        {"role": "paperorchestra_model", "inputs": {"upstream_role": "diagram_render",
                                                     "paper_diagram_generation": True}},
    ]:
        with pytest.raises(IntegrityError):
            codex_retry._timeout(receipt, process, None, invalid)
    info["paper_timeout"]["response_only_notices"]["output_bytes"] = 1
    with pytest.raises(IntegrityError):
        codex_retry._timeout(receipt, process, None, request)
    failed.write_bytes(canonical(receipt))
    with pytest.raises(IntegrityError):
        run(**request)
    assert len(run.counter.read_text().splitlines()) == 2


def test_unclassified_transport_notices_do_not_reset_retry_limit(campaign):
    run = executable(campaign, ["notices"] * 4 + ["success"])
    for _ in range(2):
        with pytest.raises(BackendError, match="retry limit"):
            run()
    assert len(run.counter.read_text().splitlines()) == 4
    assert [r["tokens"] for r in campaign.budget.summary()] == [None] * 4
    summary = campaign.store.json(campaign.store.get("live_pilot_model_accounting"))
    assert len(summary["unknown_calls"]) == 4 and summary["total_tokens"] is None


def test_only_complete_transport_notices_in_an_empty_response_only_turn_can_retry():
    def evidence(extra=(), *, stderr="", tools=False, execution=False, response_only=True,
                 reaped=(123,), **kwargs):
        events = [
            {"type": "thread.started"}, {"type": "turn.started"},
            {"type": "error", "message": "Reconnecting… 1/5"},
            {"type": "error", "message": "idle timeout waiting for SSE"},
            {"type": "error", "message": "stream ended before response.completed"},
            *extra,
        ]
        stdout = "\n".join(map(json.dumps, events))
        raw = ProcessResult(-9, stdout, stderr, 2, timed_out=True, stdout_bytes=len(stdout.encode()),
                            stderr_bytes=len(stderr.encode()), **kwargs)
        return codex_retry.timeout_evidence(raw, reaped, failure_diagnostic(stdout, stderr),
                                            tools=tools, execution=execution, response_only=response_only)

    assert evidence()["transport_error_events"] == 3
    assert not evidence(tools=True) and not evidence(execution=True) and not evidence(response_only=False)
    assert not evidence(reaped=()) and not evidence(stdout_truncated=True)
    assert not evidence(stderr_truncated=True) and not evidence(limit_exceeded="capture")
    for msg in ["unclassified", "unknown problem", "idle timeout waiting for SSE, still running",
                "Reconnecting... 1/5 (already billed)", "authorization failed", "quota exceeded",
                "payment required", "request accepted", "Rate limit", "access denied", "429"]:
        assert not evidence([{"type": "error", "message": msg}])
        assert not evidence(stderr=msg)
    for event in [
        {"type": "error", "message": "Reconnecting 1/5", "error": {"code": "payment_required"}},
        {"type": "turn.started"}, {"type": "turn.failed"},
        {"type": "turn.completed", "usage": {"input_tokens": 2, "output_tokens": 1}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "partial"}},
        {"type": "item.started", "item": {"type": "mcp_tool_call"}},
        {"type": "item.started", "item": {"type": "command_execution"}},
    ]:
        assert not evidence([event])


def test_advisory_disconnects_retry_only_with_permission_and_bind_warning(campaign):
    run = executable(campaign, ["advisory", "success"])
    request = {"role": "paperorchestra_model", "inputs": {"upstream_role": "outline"}}
    with pytest.raises(BackendError, match="--allow-timeout-retries"):
        run(approved=False, **request)
    assert run(**request).answer == "ok"
    assert run(**request).answer == "ok"
    assert len(run.counter.read_text().splitlines()) == 2
    assert [row["tokens"] for row in campaign.budget.summary()] == [None, 12]
    live_pilot.paper_dispatches(campaign.store, campaign.config, completed=True)
    folder = campaign.store.root / "model-ledger/claims"
    failed, = [p for p in folder.glob("*/dispatch.json") if json.loads(p.read_text())["timed_out"]]
    receipt = json.loads(failed.read_text())
    process = json.loads(failed.with_name("response.json").read_text())["process"]
    marker = receipt["cli_diagnostics"]["paper_timeout"]["response_only_notices"]
    assert marker["startup_warning"] == "approval_policy_advisory" and marker["version"] == 2
    assert "Reconnecting" not in failed.read_text()
    assert codex_retry._timeout(receipt, process, None, request)
    timeout = receipt["cli_diagnostics"]["paper_timeout"]
    del timeout["response_only_notices"]
    with pytest.raises(IntegrityError):
        codex_retry._timeout(receipt, process, None, request)
    timeout["response_only_notices"] = marker
    diagnostic = json.loads(process["stderr"])
    diagnostic["stderr_sha256"] = "0" * 64
    process["stderr"] = json.dumps(diagnostic)
    with pytest.raises(IntegrityError):
        codex_retry._timeout(receipt, process, None, request)


def test_timeout_advisory_is_never_blanket_retry_permission():
    def check(events, *, stderr=codex_retry._APPROVAL_ADVISORY, **kw):
        stdout = "\n".join(map(json.dumps, [{"type": "thread.started"}, {"type": "turn.started"}, *events]))
        raw = ProcessResult(-9, stdout, stderr, 2, timed_out=True, stdout_bytes=len(stdout.encode()),
                            stderr_bytes=len(stderr.encode()))
        return codex_retry.timeout_evidence(raw, (23,), failure_diagnostic(stdout, stderr),
                                            tools=False, response_only=True, **kw)
    event = {"type": "error", "message": "stream disconnected before completion"}
    for advisory in codex_retry._STARTUP_WARNINGS:
        assert check([event], stderr=advisory)
        assert not check([event], stderr=advisory + "permission denied")
    message = (
        "Reconnecting... 2/5 (stream disconnected before completion: An error occurred while processing "
        "your request. You can retry your request, or contact us through our help center at help.openai.com "
        "if the error persists. Please include the request ID 12345678-1234-1234-1234-123456789012 in your message.)"
    )
    assert check([{**event, "message": message}] * 3)
    assert not check([{**event, "message": message + " permission denied"}])
    assert not check([])
    assert not check([event], execution=True)
    for bad in [{"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 2}},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "partial"}},
                {"type": "item.started", "item": {"type": "command_execution"}},
                {**event, "item": {}}, {**event, "code": "rate_limit_exceeded"},
                {**event, "message": "stream disconnected: HTTP 429"},
                {**event, "message": "stream disconnected before completion: policy denied"}]:
        assert not check([event, bad])


@pytest.mark.parametrize("mode", ["waiting", "silent"])
def test_reaped_empty_advisory_retry_then_cache(campaign, mode):
    run = executable(campaign, [mode, "success"])
    args = dict(role="paperorchestra_model", inputs={"upstream_role": "figure_critic"})
    assert run(**args).answer == run(**args).answer == "ok"
    assert len(run.counter.read_text().splitlines()) == 2
    assert [row["tokens"] for row in campaign.budget.summary()] == [None, 12]
    live_pilot.paper_dispatches(campaign.store, campaign.config, completed=True)
    receipts = (campaign.store.root / "model-ledger/claims").glob("*/dispatch.json")
    info, = [d["cli_diagnostics"] for d in map(lambda p: json.loads(p.read_bytes()), receipts) if d["timed_out"]]
    assert info["paper_timeout"]["group_gone"]
    assert info["transport_notice_counts"]["recognized"] == (3 if mode == "waiting" else 0)


def test_legacy_empty_timeout_requires_inspected_dispatch_and_preserves_unknown(campaign, monkeypatch):
    c, store = campaign, campaign.store
    c.config.workflow.paperorchestra_codex_model = c.config.model
    run = executable(c, ["legacy", "success"])
    args = dict(role="paperorchestra_model", inputs={"upstream_role": "figure_critic"})
    # Old relay had no per-notice classification. Never infer a live retry from the hint count.
    monkeypatch.setattr(codex_retry, "transport_notice_counts", lambda stdout: None)
    with pytest.raises(BackendError):
        run(approved=False, **args)
    ledger = store.root / "model-ledger"
    policy = live_pilot.direct_policy_from_mapping(c.config, json.loads((ledger / "policy.json").read_bytes()))
    op = "model/" + KEY + "/0"
    req = store.json(store.get("request/" + KEY))
    proof = store.cached("paper-dispatch/" + op, req)
    archive = ledger.rename(store.root / "archive")
    parts = codex_retry._archived_attempt(store, "archive", proof)
    for changes in ({"timeout_blocked": "unsafe_or_partial_response"},
                    {"timeout_blocked": "unconfirmed_group_cancellation"},
                    {"transport_notice_counts": {"unrecognized": 1}}, {"paper_execution": {}}):
        record = dict(parts["dispatch"])
        record["cli_diagnostics"] = {**record["cli_diagnostics"], **changes}
        with pytest.raises(IntegrityError, match="settled empty"):
            codex_retry._check_empty_timeout(proof, record, parts["response"])
    grant = dict(reviewed_relay=policy.relay_sha256, reviewed_dispatch=proof["dispatch_sha256"])
    for field in grant:
        with pytest.raises(IntegrityError):
            codex_retry.authorize_archived_timeout(store, policy, "archive", op, **{**grant, field: "0" * 64})
    codex_retry.authorize_archived_timeout(store, policy, "archive", op, **grant)
    with pytest.raises(IntegrityError):
        codex_retry.authorize_archived_timeout(store, policy, "archive", op, **grant)
    assert not store.cached("live-agent/" + KEY, req)
    prior = codex_retry._check_rows(store, req, codex_retry._attempt_rows(store, KEY))
    assert prior["archived_ledger"] == "archive" and prior["timeout"] and not proof["timeout"]
    assert [r["tokens"] for r in c.budget.summary()] == [None]
    with pytest.raises(BackendError, match="allow-timeout-retries"):
        codex_retry.LocalPaperAttempts(store, None)
    (archive / "claims" / prior["request_id"] / "dispatch.json").write_text("{}")
    with pytest.raises(IntegrityError, match="changed archived attempt"):
        codex_retry._check_rows(store, req, codex_retry._attempt_rows(store, KEY))


def test_dedicated_direct_policy_has_separate_call_ceiling(campaign):
    from dataclasses import replace
    from scientisttwo.studies import media_relay

    c = campaign
    c.config.workflow.paperorchestra_codex_model = c.config.model
    c.config.call_seconds = 2700
    assert c.run().answer == "paid-once"
    policy = json.loads((c.store.root / "model-ledger/policy.json").read_bytes())
    direct = live_pilot.direct_policy_from_mapping(c.config, policy)
    assert isinstance(direct, live_pilot.DedicatedPaperPolicy)
    assert replace(direct, call_seconds=3600).call_seconds == 3600
    with pytest.raises(media_relay.RelayError):
        replace(direct, call_seconds=3601)
    policy.pop("orchestra_model")
    policy["allowed_models"] = tuple(policy["allowed_models"])
    with pytest.raises(media_relay.RelayError):
        media_relay.RelayPolicy(**policy)
    assert media_relay.RelayPolicy(**dict(policy, call_seconds=1800))
