"""Make sure the official raw and parsed response consumers see identical source."""

import json

import pytest

from scientisttwo.integrations.paperorchestra import copy_transport, runtime
from scientisttwo.store import IntegrityError
from test_paperorchestra_source_copy import CURRENT, INTRO, RELATED, TEMPLATE, TEX, marker


@pytest.mark.parametrize("role,header", [
    ("section_writing", TEMPLATE), ("format_revision", CURRENT), ("content_refinement", CURRENT)
])
@pytest.mark.parametrize("compressed", [True, False])
def test_upstream_copy_delivery_and_sealed_wire_identity(tmp_path, role, header, compressed):
    class Transport:
        synthetic = False
        request = None

        def __call__(self, request):
            self.request = dict(upstream_role=request.role, prompt=request.prompt, response_instruction="Write.")
            assert copy_transport.offer(self.request)
            return runtime.ModelResponse(wire, observed_tokens=29, copy_source=True)

    worklog = '```json\n{"edits": []}\n```\n' if role == "content_refinement" else ""
    full = worklog + "```latex\n" + TEX + "```"
    wire = full
    if compressed:
        for block in (INTRO, RELATED):
            wire = wire.replace(block, marker(block) + "\n")
    transport = Transport()
    writer = runtime._Runtime(tmp_path, tmp_path, transport, None, runtime.RuntimeConfig())
    writer.phase = role
    parser = {"section_writing": runtime._parse_latex, "format_revision": lambda s: {"raw_response": s},
              "content_refinement": runtime._parse_refinement}[role]
    answer = writer.call(prompt=header + "\n" + TEX, result_parsing_func=parser)
    assert answer == {"raw_response": full, "parsed_response": parser(full)}
    assert writer.observed_tokens == 29
    record = json.loads((tmp_path / "model_calls/001.json").read_text())
    assert record["raw_response"] == wire
    copy_transport.verify(transport.request, record, revision=False)
    with pytest.raises(IntegrityError):
        copy_transport.verify(transport.request, record, revision=True)
    record["source_copy"]["decoded_sha256"] = "a" * 64
    with pytest.raises(IntegrityError):
        copy_transport.verify(transport.request, record, revision=False)


def test_no_implicit_copy_in_enhancer_or_reviewer_and_no_worklog_expansion():
    prompt = CURRENT + "\n" + TEX
    for role, enhancer in (("content_refinement", True), ("peer_review", False), ("outline", False)):
        inputs = dict(upstream_role=role, prompt=prompt, paper_draft_enhancement=enhancer)
        assert not copy_transport.offer(inputs) and "source_copy" not in inputs
    with pytest.raises(ValueError, match="Misplaced"):
        copy_transport.decode("content_refinement", prompt, marker(INTRO) + "\n```latex\n" + TEX + "```")
