"""Exercise diagram routing and receipts using a fake executable transport and isolated home."""

from contextlib import closing
import json
import os
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace
import zlib

import pytest

from scientisttwo.backends import BackendError, CodexBackend
from scientisttwo.integrations.paperorchestra.controller_writer import PaperOrchestraResponse
from scientisttwo.process import ProcessResult
from scientisttwo.research import diagram, paper_tools
from scientisttwo.research.live_pilot import DirectPilotExecutor, paper_dispatches
from scientisttwo.research.policy import PAPER_PROFILE
from scientisttwo.store import IntegrityError, Store, digest, file_digest
from scientisttwo.studies import media_relay as relay

THREAD = "a9876431-5f0a-45b6-8fd7-3bcefd58a916"
ROLE = "paperorchestra_model"
INPUTS = {
    "upstream_role": "diagram_render",
    "paper_diagram_generation": True,
    "prompt": "Synthetic architecture diagram",
}


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def png(pixel=1):
    """A valid 2x1 grayscale fixture."""
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes([0, pixel, 0])))
        + chunk(b"IEND", b"")
    )


def events(*, threads=(THREAD,), item=None):
    rows = [{"type": "thread.started", "thread_id": value} for value in threads]
    if item:
        rows.append({"type": "item.completed", "item": {"type": item}})
    rows.append({"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 4}})
    return "\n".join(map(json.dumps, rows))


@pytest.fixture
def origin(tmp_path, monkeypatch):
    home = tmp_path / "fake-home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    source = home / ".codex/generated_images" / THREAD / "ig_12345678.png"
    source.parent.mkdir(parents=True)
    source.write_bytes(png())
    return source


def resolve(state, source, **kwargs):
    return diagram.resolve(
        state, json.dumps({"output": str(source)}), events(**kwargs), time.time()
    )


@pytest.mark.parametrize(
    "role,extra",
    [
        ("critic", {}),
        ("peer_review", {}),
        (ROLE, {"upstream_role": "figure_plan"}),
        (ROLE, {"paper_diagram_generation": False}),
        (ROLE, {"paper_diagram_generation": 1}),
        (ROLE, {"paper_draft_enhancement": True}),
    ],
)
def test_rendering_is_opt_in_and_reserved_for_one_paper_role(role, extra):
    inputs = {**INPUTS, **extra}
    assert diagram.enabled(ROLE, INPUTS) and not paper_tools.enabled(ROLE, INPUTS)
    assert not diagram.enabled(role, inputs)
    prompt = json.dumps(
        {
            "role": role,
            "inputs": inputs,
            "instructions": diagram.INSTRUCTIONS,
            "prompt_version": "scientisttwo-v1",
        }
    )
    with pytest.raises(relay.RelayError):
        relay.validate_prompt_schema(prompt, {}, paper_harness=True)


@pytest.mark.parametrize(
    "fault",
    ["short", "signature", "header", "end", "trailing", "width", "height", "pixels", "bytes"],
)
def test_png_structure_and_resource_limits(fault, monkeypatch):
    raw = bytearray(png())
    assert diagram.check_png(raw) == (2, 1)
    if fault == "short":
        del raw[30:]
    elif fault == "signature":
        raw[0] ^= 1
    elif fault == "header":
        raw[12:16] = b"IDAT"
    elif fault == "end":
        raw[-1] ^= 1
    elif fault == "trailing":
        raw += b"x"
    elif fault == "bytes":
        monkeypatch.setattr(diagram, "MAX_IMAGE", len(raw) - 1)
    else:
        raw[16:24] = struct.pack(
            ">II", *{"width": (0, 1), "height": (1, 0), "pixels": (8000, 4001)}[fault]
        )
    with pytest.raises(ValueError):
        diagram.check_png(bytes(raw))


def test_png_validates_chunks_without_inflating_or_requiring_a_single_data_block():
    raw = png()
    header, data, end = raw[:33], raw[41:-16], raw[-12:]
    metadata = chunk(b"tEXt", b"source\x00synthetic")
    split = chunk(b"IDAT", data[:3]) + chunk(b"IDAT", data[3:])
    assert diagram.check_png(header + metadata + split + end) == (2, 1)
    for invalid in (
        b"",
        metadata,
        chunk(b"IDAT", b""),
        chunk(b"IHDR", b"x" * 13) + split,
        end + split,
        split + b"x",
        split[:-1],
        split[:-1] + bytes([split[-1] ^ 1]),
        metadata[:-1] + bytes([metadata[-1] ^ 1]) + split,
        struct.pack(">I", 0xFFFFFFFF) + split[4:],
    ):
        with pytest.raises(ValueError):
            diagram.check_png(header + invalid + end)


@pytest.mark.parametrize(
    "threads",
    [
        (),
        (THREAD, THREAD),
        ("wrong",),
        ("0" * 36,),
        (THREAD.upper(),),
        ("00000000-0000-0000-0000-000000000000",),
    ],
)
def test_only_one_matching_thread_is_accepted(tmp_path, origin, threads):
    with pytest.raises(ValueError):
        resolve(tmp_path, origin, threads=threads)
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "outside",
        "relative",
        "traversal",
        "name",
        "extra",
        "stale",
        "file_link",
        "folder_link",
        "home_link",
        "hard_link",
        "target_link",
        "too_large",
    ],
)
def test_resolution_checks_origin_and_destination(tmp_path, origin, fault, monkeypatch):
    source = origin
    if fault == "outside":
        source = origin.rename(tmp_path / origin.name)
    elif fault == "relative":
        source = Path(origin.name)
    elif fault == "traversal":
        source = origin.parent / ".." / THREAD / origin.name
    elif fault == "name":
        source = origin.rename(origin.with_name("x.png"))
    elif fault == "extra":
        origin.with_name("another000.png").write_bytes(png(2))
    elif fault == "stale":
        os.utime(origin, (1, 1))
    elif fault == "file_link":
        origin.symlink_to(origin.rename(tmp_path / "linked.png"))
    elif fault in {"folder_link", "home_link"}:
        folder = origin.parent if fault == "folder_link" else origin.parent.parent
        folder.symlink_to(folder.rename(tmp_path / "linked-dir"), target_is_directory=True)
    elif fault == "hard_link":
        os.link(origin, tmp_path / "other.png")
    elif fault == "target_link":
        (tmp_path / "figures").symlink_to(origin.parent, target_is_directory=True)
    else:
        monkeypatch.setattr(diagram, "MAX_IMAGE", len(png()) - 1)
    with pytest.raises((ValueError, OSError)):
        resolve(tmp_path, source)
    assert not (tmp_path / "figures" / (digest(png()) + ".png")).exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", "other"),
        ("tool", "other"),
        ("image_sha256", "0" * 64),
        ("thread_sha256", "bogus"),
        ("bytes", 1),
        ("width", 512),
        ("height", 512),
    ],
)
def test_bound_dimensions_and_digests_are_verified(tmp_path, origin, field, value):
    output, proof = resolve(tmp_path, origin)
    assert proof["thread_sha256"] == digest(THREAD.encode())
    assert proof["image_sha256"] == digest(png()) == json.loads(output)["output"]
    assert proof["bytes"] == len(png())
    assert (proof["width"], proof["height"]) == (2, 1)
    dispatch = {"cli_diagnostics": {"paper_diagram": proof}}
    response = {"response": output}
    diagram.verify(tmp_path, dispatch, response)
    proof[field] = value
    with pytest.raises(ValueError):
        diagram.verify(tmp_path, dispatch, response)


def test_load_rejects_changed_or_redirected_frozen_bytes(tmp_path, origin):
    _, proof = resolve(tmp_path, origin)
    key = proof["image_sha256"]
    saved = tmp_path / "figures" / (key + ".png")
    assert diagram.load(tmp_path, key) == png()
    saved.write_bytes(png(2))
    with pytest.raises(ValueError, match="hash"):
        diagram.load(tmp_path, key)
    with pytest.raises(ValueError):
        resolve(tmp_path, origin)
    saved.unlink()
    saved.symlink_to(origin)
    for invalid in (key, "../" + key, key.upper()):
        with pytest.raises(ValueError):
            diagram.load(tmp_path, invalid)


@pytest.mark.parametrize("case", ["diagram", "ordinary", "missing", "wrong_tool", "ordinary_tool"])
def test_backend_through_local_relay_and_frozen_receipts(tmp_path, origin, case):
    """The CLI transport is replaced. Never spawn Codex or contact a provider."""
    render = case not in {"ordinary", "ordinary_tool"}
    calls = []

    def fake_cli(argv, timeout, *, stdin, max_output_bytes):
        calls.append(argv)
        prompt = json.loads(stdin)
        assert prompt["instructions"] == (diagram.INSTRUCTIONS if render else relay.INSTRUCTIONS)
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert 'web_search="disabled"' in argv
        assert not any(s.startswith("mcp_servers.") for s in argv)
        for feature in relay.FEATURES:
            flag = "--enable" if render and feature == "image_generation" else "--disable"
            assert argv[argv.index(feature) - 1] == flag
        origin.touch()
        output = json.dumps({"output": str(origin) if render else "ordinary text"})
        Path(argv[argv.index("--output-last-message") + 1]).write_text(output)
        item = {"wrong_tool": "command_execution", "ordinary_tool": "image_generation"}.get(case)
        return ProcessResult(
            0, events(threads=() if case == "missing" else (THREAD,), item=item), "", 0.1
        )

    config = SimpleNamespace(
        workflow=SimpleNamespace(profile=PAPER_PROFILE),
        model="diagram-fixture",
        max_calls=2,
        token_stop_threshold=1000,
        call_seconds=30,
        implementation={
            f"research/{m.__name__.split('.')[-1]}.py": file_digest(Path(m.__file__))
            for m in (paper_tools, diagram)
        },
    )
    root = tmp_path / "model-ledger"
    direct = DirectPilotExecutor(
        root,
        config,
        time.time() + 90,
        executable=sys.executable,
        executor=fake_cli,
        allow_live=True,
    )
    backend = CodexBackend(
        tmp_path, config.model, executor=direct, timeout=20, paper_harness=True, allow_live=True
    )
    inputs = INPUTS if render else {"upstream_role": "figure_plan", "prompt": "Fixture plan"}
    if case in {"missing", "wrong_tool", "ordinary_tool"}:
        with pytest.raises(BackendError):
            backend.invoke(ROLE, inputs, PaperOrchestraResponse)
        assert direct.accounting()["known_observed_tokens"] == 16
        assert not (root / "figures").exists()
        return
    result = backend.invoke(ROLE, inputs, PaperOrchestraResponse)
    assert result.payload["output"] == (digest(png()) if render else "ordinary text")
    (folder,) = direct.service.claims.iterdir()
    claim, dispatch, response = [
        relay.read_json(folder / f"{name}.json", 100000)
        for name in ("claim", "dispatch", "response")
    ]
    assert ("paper_diagram" in dispatch["cli_diagnostics"]) is render
    assert str(origin) not in json.dumps(response) and THREAD not in json.dumps(response)
    assert direct.service.serve(claim["request"]) == response and len(calls) == 1
    with closing(Store(tmp_path)) as store:
        store.set("live_deadline", direct.policy.expires_at)
        store.set("live_pilot_model_accounting", store.put_json(direct.accounting()))
        paper_dispatches(store, config, completed=True)
        if render:
            with pytest.raises(relay.RelayError):
                relay.validate_request(claim["request"], direct.policy, paper_harness=False)
            assert diagram.load(root, digest(png())) == png()
            (root / "figures" / (digest(png()) + ".png")).write_bytes(png(2))
        else:
            dispatch["cli_diagnostics"]["paper_diagram"] = {"tool": diagram.MODEL_TOOL}
            (folder / "dispatch.json").write_text(json.dumps(dispatch))
        with pytest.raises(IntegrityError):
            paper_dispatches(store, config, completed=True)


def test_restore_checkpoint_diagram(tmp_path):
    from scientisttwo.integrations.paperorchestra.mixed import restore_diagrams
    archive = tmp_path / "archive"
    (archive / "figures").mkdir(parents=True)
    sha = digest(png())
    original = archive / "figures" / (sha + ".png")
    original.write_bytes(png())
    with closing(Store(tmp_path)) as store:
        req = {"role": ROLE, "inputs": INPUTS}
        store.set("request/diagram", store.put_json(req))
        op = "model/diagram/0"
        store.cache("paper-dispatch/" + op, req, {"operation": op, "cli_success": True})
        store.cache("live-agent/diagram", req, {"payload": {"output": sha}})
        assert restore_diagrams(store, archive) == {sha}
        assert restore_diagrams(store, archive) == {sha}
        assert diagram.load(tmp_path / "model-ledger", sha) == png()
        original.write_bytes(png(2))
        with pytest.raises(ValueError):
            restore_diagrams(store, archive)
