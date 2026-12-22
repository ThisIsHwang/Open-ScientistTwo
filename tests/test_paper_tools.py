"""Exercise the actual stdio server through the local relay, with inference replaced."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from scientisttwo.backends import BackendError, CodexBackend, structured_schema
from scientisttwo.live.models import Candidate
from scientisttwo.live.parent_edits import ParentPatch
from scientisttwo.live.runtime import Budget
from scientisttwo.process import ProcessResult
from scientisttwo.research import paper_tools as tools
from scientisttwo.research.contracts import (
    EngineeredCandidate, EngineeredPatch, FullSetEngineering, PaperScalingHandoff,
)
from scientisttwo.research.live_pilot import DirectPilotExecutor, _validated_dispatches
from scientisttwo.research.policy import PAPER_PROFILE
from scientisttwo.research.paper_audit import _verify_tool_calls
from scientisttwo.store import IntegrityError, Store, file_digest
from scientisttwo.studies import media_relay as relay


def candidate(x):
    return {
        "files": [{"path": "train.py", "content": f"x = {x}\n"}],
        "base_snapshot_ref": None,
        "command": ["python", "train.py"],
        "description": "Offset",
    }


@pytest.mark.parametrize(
    "role",
    [
        "baseline_coder",
        "baseline_engineer",
        "implement",
        "engineer",
        "subset_engineer",
        "full_set_coder",
        "full_set_engineer",
        "ablation_coder",
        "rebuttal_coder",
        "paper_rules",
        "paper_alignment",
        "draft_enhancer",
    ],
)
def test_specialist_routing(role):
    assert tools.enabled(role, {})


@pytest.mark.parametrize(
    "role",
    [
        "initial_idea",
        "evolve",
        "critic",
        "subset_critic",
        "full_set_critic",
        "result_comparison",
        "ablation_planner",
        "rebuttal_planner",
        "peer_review",
        "paper_meta",
        "paperorchestra_model",
        "paperorchestra_bindings",
    ],
)
def test_general_roles_stay_response_only(role):
    assert not tools.enabled(role, {"paper_draft_enhancement": True})
    for event in ["mcp_tool_call", "file_change", "command_execution"]:
        stdout = json.dumps(
            {
                "type": "item.completed",
                "item": {"type": event, "server": "scientisttwo", "tool": "read_file"},
            }
        )
        assert relay.safe_events(stdout)[1]
        assert bool(relay.safe_events(stdout, paper_tools_enabled=True)[1]) == (
            event != "mcp_tool_call"
        )


@pytest.mark.parametrize("role", ["implement", "subset_engineer", "full_set_engineer"])
def test_real_mcp_server_and_local_dispatch(tmp_path, role):
    schema, inputs, artifact = Candidate, {"baseline": candidate(1)}, candidate(2)
    if role == "subset_engineer":
        schema, inputs = EngineeredCandidate, {"candidate": candidate(1)}
    elif role == "full_set_engineer":
        schema = EngineeredPatch
        parent_ref = "artifacts/" + "a" * 64 + ".json"
        inputs = {
            "parent": {**candidate(1), "editable_paths": ["train.py"], "new_files": [],
                       "parent_source_ref": parent_ref},
            "change_plan": None,
        }
        artifact = {
            "parent_source_ref": parent_ref, "description": "Tune offset",
            "edits": [{"path": "train.py", "before": "x = 1", "after": "x = 2", "reason": "Tune"}],
        }
    if role != "implement":
        inputs["idea"] = {"hypothesis": "A unit offset reduces error"}
        artifact["revised_hypothesis"] = "Doubling the offset reduces error further"

    secret = "private-absent-name"
    bad_reads = [{"path": secret}, {"path": "train.py", "offset": -2}, {}, {"path": []}] if role == "implement" else []

    def executor(argv, timeout, *, stdin, max_output_bytes):
        assert 'model_reasoning_effort="max"' in argv
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert argv[argv.index("shell_tool") - 1] == "--disable"
        assert json.loads(stdin)["instructions"] == tools.INSTRUCTIONS
        config = {
            x.split("=", 1)[0].split(".")[-1]: json.loads(x.split("=", 1)[1])
            for x in argv
            if x.startswith("mcp_servers.scientisttwo.")
        }
        assert config["required"] and config["enabled_tools"] == list(tools.TOOLS)
        assert config["command"] == sys.executable and config["args"][:2] == ["-I", "-S"]
        assert (
            json.loads(Path(argv[argv.index("--output-schema") + 1]).read_text())
            == tools.RECEIPT_SCHEMA
        )
        calls = [("initialize", {"protocolVersion": "2025-06-18"}), ("tools/list", {})]
        work = [
            ("read_file", {"path": "train.py"}),
            ("stage_artifact", artifact),
            ("show_diff", {"path": "train.py"}),
        ]
        calls += [("tools/call", {"name": "read_file", "arguments": args}) for args in bad_reads]
        calls += [("tools/call", {"name": name, "arguments": args}) for name, args in work]
        data = "".join(
            json.dumps({"id": index, "jsonrpc": "2.0", "method": method, "params": params}) + "\n"
            for index, (method, params) in enumerate(calls)
        )
        replies = subprocess.run(
            [config["command"], *config["args"]],
            input=data,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        results = [json.loads(line)["result"] for line in replies.stdout.splitlines()]
        assert results[0]["serverInfo"]["name"] == "scientisttwo"
        assert results[1]["tools"][3]["inputSchema"] == structured_schema(
            schema.model_json_schema()
        )
        failed = results[2:2 + len(bad_reads)]
        assert all(r["isError"] for r in failed)
        values = [json.loads(r["content"][0]["text"]) for r in results[2 + len(bad_reads):]]
        assert values[0]["text"] == "x = 1\n" and values[1]["python_parsed"] == ["train.py"]
        assert "+x = 2" in values[2]
        proof = {"artifact_sha256": values[1]["artifact_sha256"]}
        if fault == "corrupt":
            proof["artifact_sha256"] = "0" * 64
        Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(proof))
        events = [
            {
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "server": "untrusted" if fault == "wrong-server" else tools.SERVER,
                    "tool": name,
                    "status": "completed",
                    "arguments": {"data": "omitted"},
                },
            }
            for name, _ in work
            if not (name == "read_file" and fault == "bypass")
        ]
        # Neither the CLI-reported cause nor the tool result is diagnostic evidence.
        events[:0] = [
            {"type": "item.completed", "item": {
                "type": "mcp_tool_call", "server": tools.SERVER, "tool": "read_file", "status": "failed",
                "error": "invalid_offset " + secret, "result": reply,
            }}
            for reply in (failed or [{"forged": secret}])
        ]
        events.insert(
            0, {"type": "item.completed", "item": {"type": "error", "message": "omitted"}}
        )
        events.append(
            {"type": "turn.completed", "usage": {"input_tokens": 22, "output_tokens": 12}}
        )
        return ProcessResult(0, "\n".join(json.dumps(e) for e in events), "", 0.1)

    config = SimpleNamespace(
        workflow=SimpleNamespace(profile=PAPER_PROFILE),
        model="local-test",
        max_calls=10,
        token_stop_threshold=60_000_000,
        call_seconds=30,
        implementation={"research/paper_tools.py": file_digest(Path(tools.__file__))},
    )
    direct = DirectPilotExecutor(
        tmp_path / "model-ledger",
        config,
        time.time() + 120,
        allow_live=True,
        executable=sys.executable,
        executor=executor,
    )
    backend = CodexBackend(
        tmp_path, config.model, allow_live=True, executor=direct, paper_harness=True, timeout=20
    )
    fault = ""
    request = {"role": role, "inputs": inputs}
    result = backend.invoke(role, inputs, schema)
    assert result.payload == artifact
    assert "omitted" not in json.dumps(backend.events)
    folder = next(direct.service.claims.iterdir())
    records = [
        relay.read_json(folder / (name + ".json"), 100000)
        for name in ("claim", "dispatch", "response")
    ]
    assert records[1]["cli_diagnostics"]["paper_harness"]["tools"] == [
        "read_file",
        "stage_artifact",
        "show_diff",
    ]
    reasons = records[1]["cli_diagnostics"].get("workspace_read_failures")
    assert secret not in json.dumps(records)
    if bad_reads:
        assert reasons == ["file_unavailable", "invalid_offset", "missing_path", "invalid_path"]
        assert "workspace_read_failures" not in json.dumps([records[0], records[2], backend.events])
        legacy = deepcopy(records)
        del legacy[1]["cli_diagnostics"]["workspace_read_failures"]
        assert _validated_dispatches([legacy], direct.policy, paper_harness=True)["tokens"] == 34
        before = (folder / "dispatch.json").read_bytes()
        assert direct.service.serve(records[0]["request"]) == records[2]
        assert (folder / "dispatch.json").read_bytes() == before
    else:
        assert reasons is None
    assert _validated_dispatches([records], direct.policy, paper_harness=True)["tokens"] == 34
    store = Store(tmp_path)
    try:
        store.set("live_deadline", direct.policy.expires_at)
        store.set("live_pilot_model_accounting", store.put_json(direct.accounting()))
        store.set("request/test", store.put_json(request))
        budget = Budget(store, config)
        budget.reserve("model/test/0", "model", request)
        budget.finish("model/test/0", "success", result, 0.1, 34)
        store.cache("live-agent/test", request, result)
        store.set("events/model/test/0", store.put_json(backend.events))
        assert _verify_tool_calls(store, config) == 1
        altered = deepcopy(backend.events)
        altered[-1]["wire_output_sha256"] = "0" * 64
        store.set("events/model/test/0", store.put_json(altered))
        with pytest.raises(IntegrityError, match="matching dispatch"):
            _verify_tool_calls(store, config)
        store.set("events/model/test/0", store.put_json(backend.events))
        saved = (folder / "dispatch.json").read_bytes()
        (folder / "dispatch.json").unlink()
        with pytest.raises(IntegrityError, match="ledger"):
            _verify_tool_calls(store, config)
        (folder / "dispatch.json").write_bytes(saved)
        (folder / "dispatch.json").chmod(0o600)
    finally:
        store.close()
    with pytest.raises(relay.RelayError):
        _validated_dispatches([records], direct.policy)
    records[1]["cli_diagnostics"]["paper_harness"]["artifact_sha256"] = "0" * 64
    with pytest.raises(IntegrityError, match="receipt"):
        _validated_dispatches([records], direct.policy, paper_harness=True)
    for fault in ["corrupt", "wrong-server", "bypass"]:
        with pytest.raises(BackendError, match="tool"):
            backend.invoke(role, inputs, schema)
    assert direct.accounting()["known_observed_tokens"] == 4 * 34
    config.implementation["research/paper_tools.py"] = "0" * 64
    with pytest.raises(IntegrityError, match="frozen implementation"):
        backend.invoke(role, inputs, schema)
    assert direct.accounting()["claimed_calls"] == 4


@pytest.mark.parametrize("schema", [ParentPatch, EngineeredPatch])
def test_virtual_patch_checks_and_isolation(tmp_path, schema):
    parent = {
        **candidate(1),
        "editable_paths": ["train.py"],
        "new_files": [],
        "parent_source_ref": "artifacts/" + "a" * 64 + ".json",
    }
    parent["files"][0]["content"] = "x = 1\n# aaa\n"
    inputs = {
        "parent": parent,
        "change_plan": None if schema is EngineeredPatch else {"changed_files": ["train.py"]},
        "idea": {"hypothesis": "The initial idea"},
        "task": {"name": "task"},
    }
    (tmp_path / "workspace.json").write_bytes(
        tools.encode(
            {"inputs": inputs, "schema": structured_schema(schema.model_json_schema())}
        )
    )
    workspace = tools.Workspace(tmp_path)
    patch = {
        "parent_source_ref": parent["parent_source_ref"],
        "description": "change",
        "edits": [{"path": "train.py", "before": "x = 1", "after": "x = 2", "reason": "change"}],
    }
    if schema is EngineeredPatch:
        patch["revised_hypothesis"] = "Doubling x should reduce full-set error"
    with pytest.raises(KeyError):
        workspace.call("read_file", {"path": "../../private"})
    workspace.call("read_file", {"path": "@task"})
    with pytest.raises(ValueError, match="Inspect"):
        workspace.stage(patch)
    assert workspace.call("search_text", {"query": "x = 1"})
    for invalid, exception in [
        ({"path": "other.py"}, ValueError),
        ({"before": "aa"}, ValueError),
        ({"after": "x ="}, SyntaxError),
    ]:
        bad = deepcopy(patch)
        bad["edits"][0].update(invalid)
        with pytest.raises(exception):
            workspace.stage(bad)
        assert not (tmp_path / "staged.json").exists()
    if schema is EngineeredPatch:
        with pytest.raises(ValueError, match="Revise the hypothesis"):
            workspace.stage({**patch, "revised_hypothesis": "The   initial idea "})
        assert not (tmp_path / "staged.json").exists()
    assert workspace.stage(patch)["changed"] == ["train.py"]
    assert workspace.call("read_file", {"path": "@staged/train.py"})["text"].startswith("x = 2")
    assert workspace.call("read_file", {"path": "train.py"})["text"].startswith("x = 1")
    assert not (tmp_path / "train.py").exists()


def test_full_set_coder_stages_only_reuse_or_declared_scaling(tmp_path):
    parent = {
        **candidate(1),
        "editable_paths": ["train.py"],
        "new_files": [],
        "parent_source_ref": "artifacts/" + "b" * 64 + ".json",
    }
    schema = structured_schema(PaperScalingHandoff.model_json_schema())

    def workspace(paths):
        inputs = {"parent": parent, "scaling_paths": paths}
        (tmp_path / "workspace.json").write_bytes(tools.encode({"inputs": inputs, "schema": schema}))
        ws = tools.Workspace(tmp_path)
        ws.call("read_file", {"path": "train.py"})
        return ws

    reuse = PaperScalingHandoff(action="ReuseSnapshot", reason="Use the full input").model_dump()
    scaling = {
        "action": "ScalingPatch",
        "reason": "Adapt input size",
        "change_plan": {"changed_files": ["train.py"], "reason": "Adapt input size"},
        "patch": {
            "parent_source_ref": parent["parent_source_ref"],
            "description": "Adapt input size",
            "edits": [{"path": "train.py", "before": "x = 1", "after": "x = 2", "reason": "Scale"}],
        },
    }
    automatic = workspace([])
    with pytest.raises(ValueError, match="Reuse the screened"):
        automatic.stage({**scaling, "action": "ScientificChange"})
    with pytest.raises(ValueError, match="declared scaling"):
        automatic.stage(scaling)
    with pytest.raises(ValueError, match="Reuse the screened"):
        automatic.stage({**scaling, "action": "ReuseSnapshot"})
    assert automatic.stage(reuse)["changed"] == []
    assert workspace(["train.py"]).stage(scaling)["changed"] == ["train.py"]


def test_full_set_mcp_stages_plan_hypothesis_and_edits_together(tmp_path):
    parent = {
        **candidate(1),
        "editable_paths": ["train.py"],
        "new_files": [],
        "parent_source_ref": "artifacts/" + "b" * 64 + ".json",
    }
    schema = structured_schema(FullSetEngineering.model_json_schema())
    description = next(t["description"] for t in tools.catalog(schema) if t["name"] == "stage_artifact")
    assert "idea, change_plan" in description and "ReuseSnapshot" not in description
    (tmp_path / "workspace.json").write_bytes(tools.encode({"inputs": {"parent": parent}, "schema": schema}))
    workspace = tools.Workspace(tmp_path)
    workspace.call("read_file", {"path": "train.py"})
    artifact = {
        "idea": {
            "title": "Change x", "hypothesis": "Doubling x reduces error",
            "source_ids": [], "evidence_ids": [], "adapter_payload": "{}",
            "novelty_score": None, "novelty_scope": "not_assessed",
        },
        "change_plan": {"changed_files": ["other.py"], "reason": "Double x"},
        "patch": {
            "parent_source_ref": parent["parent_source_ref"],
            "description": "Double x",
            "edits": [{"path": "train.py", "before": "x = 1", "after": "x = 2", "reason": "Double x"}],
        },
    }
    with pytest.raises(ValueError, match="declared file scope"):
        workspace.stage(artifact)
    artifact["change_plan"]["changed_files"] = ["train.py"]
    assert workspace.stage(artifact)["changed"] == ["train.py"]
    assert "+x = 2" in workspace.call("show_diff", {"path": "train.py"})
    assert json.loads((tmp_path / "staged.json").read_bytes()) == artifact


def test_enhancer_read_diagnostics_preserve_errors_and_inspection_rules(tmp_path):
    inputs = {"upstream_role": "content_refinement", "paper_draft_enhancement": True,
              "prompt": "--- CURRENT LATEX SOURCE ---\nTitle A\n\nINSTRUCTION: edit"}
    (tmp_path / "workspace.json").write_bytes(tools.encode({"inputs": inputs, "schema": {"properties": {"output": {}}}}))
    workspace = tools.Workspace(tmp_path)

    def read(args):
        return workspace.handle("tools/call", {"name": "read_file", "arguments": args})

    assert read({"path": "@revision", "offset": None}) == {
        "content": [{"type": "text", "text": "Expected a nonnegative offset"}], "isError": True,
    }
    assert read({"path": "@revision", "offset": True})["isError"]
    assert read(None)["isError"]
    assert read({"path": tools._READ_LOG})["isError"]
    assert not read({"path": "@revision", "offset": 1000000})["isError"]
    assert not workspace.inspected and tools._READ_LOG not in workspace.call("list_files", {})
    with pytest.raises(ValueError, match="Inspect"):
        workspace.stage({"output": "Title B"})
    assert tools.read_failure_reasons(tmp_path) == [
        "invalid_offset", "invalid_offset", "invalid_arguments", "file_unavailable",
    ]
    for _ in range(64):
        assert read({"path": "unavailable"})["isError"]
    assert len(tools.read_failure_reasons(tmp_path)) == (tmp_path / tools._READ_LOG).stat().st_size == 32
    assert not read({"path": "@revision"})["isError"] and workspace.inspected
    assert workspace.stage({"output": "Title B"})["changed"] == ["@revision"]


@pytest.mark.parametrize("fault", ["symlink", "hardlink", "fifo", "public", "invalid", "oversized"])
def test_invalid_read_diagnostics_are_optional_and_never_follow_links(tmp_path, fault):
    path, target = tmp_path / tools._READ_LOG, tmp_path / "private"
    target.write_bytes(b"\x00")
    target.chmod(0o600)
    if fault == "symlink":
        path.symlink_to(target)
    elif fault == "hardlink":
        path.hardlink_to(target)
    elif fault == "fifo":
        os.mkfifo(path, 0o600)
    else:
        path.write_bytes({"public": b"\x00", "invalid": b"\x01\xff", "oversized": b"\x00" * 33}[fault])
        path.chmod(0o644 if fault == "public" else 0o600)
    assert tools.read_failure_reasons(tmp_path) == []
    original_size = path.lstat().st_size
    (tmp_path / "workspace.json").write_bytes(tools.encode({"inputs": {}, "schema": {}}))
    workspace = tools.Workspace(tmp_path)
    assert workspace.handle("tools/call", {"name": "read_file", "arguments": {}})["isError"]
    assert not workspace.inspected and target.read_bytes() == b"\x00"
    assert path.lstat().st_size == original_size and tools.read_failure_reasons(tmp_path) == []


@pytest.mark.parametrize("phase", ["content_refinement", "format_revision"])
def test_draft_edit_preserves_raw_upstream_response(tmp_path, phase):
    inputs = {
        "upstream_role": phase,
        "paper_draft_enhancement": True,
        "prompt": "--- CURRENT LATEX SOURCE ---\nTitle A\n\nINSTRUCTION: edit",
    }
    assert tools.enabled("paperorchestra_model", inputs)
    assert not tools.enabled("paperorchestra_model", {**inputs, "paper_draft_enhancement": False})
    (tmp_path / "workspace.json").write_bytes(
        tools.encode({"inputs": inputs, "schema": {"properties": {"output": {}}}})
    )
    workspace = tools.Workspace(tmp_path)
    workspace.call("read_file", {"path": "@revision"})
    answer = {"output": "worklog\n```latex\nTitle B\n```"}
    workspace.stage(answer)
    delta = workspace.call("show_diff", {"path": "@revision"})
    assert "-Title A" in delta and "+Title B" in delta and "worklog" not in delta
    assert json.loads((tmp_path / "staged.json").read_text()) == answer


@pytest.mark.parametrize("join", ["\n", "\n```\n```latex\n"])
def test_draft_preview_and_runtime_reject_multiple_manuscripts(tmp_path, join):
    from scientisttwo.integrations.paperorchestra.runtime import _parse_enhancement

    tex = r"\begin{document}FIRST\end{document}"
    inputs = {"upstream_role": "content_refinement", "paper_draft_enhancement": True,
              "prompt": "--- CURRENT LATEX SOURCE ---\n" + tex + "\n\nINSTRUCTION: edit"}
    (tmp_path / "workspace.json").write_bytes(
        tools.encode({"inputs": inputs, "schema": {"properties": {"output": {}}}})
    )
    workspace = tools.Workspace(tmp_path)
    assert workspace.call("read_file", {"path": "@revision"})["text"] == tex
    raw = "```json\n{}\n```\n```latex\n" + tex + join + tex.replace("FIRST", "SECOND") + "\n```"
    with pytest.raises(ValueError, match="Multiple LaTeX"):
        workspace.call("stage_artifact", {"output": raw})
    assert not (tmp_path / "staged.json").exists()
    with pytest.raises(ValueError, match="Multiple LaTeX"):
        _parse_enhancement(raw)
    with pytest.raises(ValueError, match="Ambiguous legacy"):
        tools._documents(dict(inputs, prompt=inputs["prompt"] + "\n--- CURRENT LATEX SOURCE ---"))


def test_paper_alignment_shares_only_declared_public_helper_code(tmp_path, monkeypatch):
    from test_prepared_command_contract import contract_fixture
    from test_scientisttwo_v1 import make

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    adapter, _ = contract_fixture(prepared, "cifar10")
    reference = prepared / "reference"
    (reference / "evaluator.py").write_text("NEVER_DISCLOSE = True")
    with (reference / "family_worker.py").open("a") as stream:
        stream.write("\n# OMITTED_WORKER_SOURCE\n")
    contract = adapter.context()["execution_contract"]
    controller, store, _ = make(tmp_path / "campaign")
    previous = controller.adapter.context()
    fixed = {"model.py": "def build(): return 1\n"}
    context = dict(previous, execution_contract=contract, study_contract={"fixed_sources": fixed})
    monkeypatch.setattr(controller.adapter, "context", lambda: context)
    received = {}
    original = controller.backend.responder

    def capture(role, inputs):
        if role in ("paper_rules", "paper_alignment", "implement"):
            received[role] = inputs
        return original(role, inputs)

    controller.backend.responder = capture
    try:
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        public = received["paper_alignment"]["public_sources"]
        assert public["@readonly/train.py"] == (reference / "train.py").read_text()
        assert public["@readonly/model.py"] == fixed["model.py"]
        snippets = [v for k, v in public.items() if k.startswith("@excerpt/family_worker.py#")]
        assert any("def predict_batch(" in text for text in snippets)
        assert "NEVER_DISCLOSE" not in json.dumps(public)
        assert "OMITTED_WORKER_SOURCE" not in json.dumps(public)
        assert "@readonly/family_worker.py" not in public
        for role in ("paper_rules", "paper_alignment", "implement"):
            files = tools._documents(received[role])
            assert public.items() <= files.items()
            # The synthetic campaign has its own editable train.py. A helper
            # with the same basename must never replace the executed code.
            assert files.get("train.py") != public["@readonly/train.py"]
            assert files.get("model.py") != public["@readonly/model.py"]
        assert not tools.public_source_documents(previous)
    finally:
        store.close()


@pytest.mark.parametrize("log", ["{", "null", "42", '{"key":1,"key":2}', '{"value": NaN}', '{}\n```\n```json\n{}'])
def test_enhancer_does_not_accept_malformed_or_ambiguous_worklogs(log):
    from scientisttwo.integrations.paperorchestra.runtime import _parse_enhancement

    tex = r"\begin{document}Revised\end{document}"
    with pytest.raises(ValueError):
        _parse_enhancement(f"```json\n{log}\n```\n```latex\n{tex}\n```")


def test_pinned_parser_recovery_is_scoped_to_official_content_refinement():
    import json

    from scientisttwo.integrations.paperorchestra.runtime import _parse_enhancement, _parse_refinement

    raw = "```json\n{\n```\n```latex\npart\n```"
    assert json.loads(_parse_refinement(raw))["json"] == {"error": "Invalid JSON format returned"}
    with pytest.raises(ValueError, match="complete LaTeX"):
        _parse_enhancement(raw.replace("{", "{}"))


@pytest.mark.parametrize("size", [0, 15999, 16000, 16001, 32000, 32002])
def test_read_file_terminates_at_eof(size):
    workspace = tools.Workspace.__new__(tools.Workspace)
    workspace.execution = workspace.inspected = False
    workspace.staged = {}
    workspace.original = {"note": "한" * size}
    workspace.sources = {"note"}
    offset = 0
    while True:
        chunk = workspace.call("read_file", {"path": "note", "offset": offset})
        end = min(size, offset + 16000)
        assert chunk["text"] == "한" * (end - offset)
        assert chunk["eof"] is (end == size)
        if chunk["eof"]:
            assert chunk["next_offset"] is None
            break
        assert chunk["next_offset"] == end > offset
        offset = end
    assert workspace.inspected is bool(size)
    for offset in (size, size + 1):
        assert workspace.call("read_file", {"path": "note", "offset": offset}) == {
            "text": "", "next_offset": None, "eof": True,
        }


def test_alignment_mapping_error_allows_restaging_within_one_turn(tmp_path):
    inputs = {
        "score_numbers": [[0], [1]],
        "evidence": [{"id": "a", "status": "success"}],
        "historical_measurements": {"b": {}},
        "implementation": {"files": [{"path": "x.py", "content": "pass"}]},
    }
    report = dict(score_claims=[dict(positions=[0], observation_id="a")],
                  other_numbers=[dict(positions=[1], kind="derived", reason="difference", observation_ids=[])])
    data = dict(inputs=inputs, schema={"properties": dict.fromkeys(report)})
    (tmp_path / "workspace.json").write_text(json.dumps(data))
    workspace = tools.Workspace(tmp_path)
    workspace.call("read_file", {"path": "x.py"})
    with pytest.raises(ValueError, match="input observations"):
        workspace.call("stage_artifact", report)
    assert not (tmp_path / "staged.json").exists()
    report["other_numbers"][0]["observation_ids"] = ["a", "bogus"]
    with pytest.raises(ValueError, match="Unknown"):
        workspace.call("stage_artifact", report)
    report["other_numbers"][0]["observation_ids"] = ["a", "b"]
    report["other_numbers"][0]["positions"] = [0]
    with pytest.raises(ValueError, match="Repeated"):
        workspace.call("stage_artifact", report)
    report["other_numbers"][0]["positions"] = [1]
    assert workspace.call("stage_artifact", report)["artifact_sha256"]
    assert json.loads((tmp_path / "staged.json").read_text()) == report
