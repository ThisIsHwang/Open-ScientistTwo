"""Check the actual instructions sent to each paper tool and writer role."""

from scientisttwo.backends import structured_schema
from scientisttwo.integrations.paperorchestra.controller_writer import (
    ControllerTransport,
    PaperOrchestraResponse,
)
from scientisttwo.integrations.paperorchestra.runtime import ModelRequest
from scientisttwo.live.models import Candidate
from scientisttwo.live.parent_edits import ParentPatch
from scientisttwo.research.contracts import FullSetHandoff, RepeatHandoff
from scientisttwo.research.paper import Finding
from scientisttwo.research.paper_tools import catalog
from test_scientisttwo_v1 import make


def test_submission_guidance_matches_the_requested_schema():
    def instructions(model):
        tools = catalog(structured_schema(model.model_json_schema()))
        return next(t["description"] for t in tools if t["name"] == "stage_artifact")

    for model in (Candidate, ParentPatch, FullSetHandoff):
        assert "run instructions" in instructions(model)
        assert "approved dependencies" in instructions(model)
    assert "revised_idea to null" in instructions(FullSetHandoff)
    assert "read-only audit" in instructions(Finding)
    assert "@revision" in instructions(PaperOrchestraResponse)
    for model in (RepeatHandoff, Finding, PaperOrchestraResponse):
        assert "patch" not in instructions(model)


def test_only_content_writers_are_asked_to_add_a_table(tmp_path):
    controller, store, _ = make(tmp_path)
    seen = {}

    def capture(role, inputs):
        assert role == "paperorchestra_model"
        seen[inputs["upstream_role"]] = inputs["instruction"]
        return {"output": "Synthetic response"}

    controller.backend.responder = capture
    try:
        store.set("paper/current_attribution", store.put_json({}))
        ledger = {"includes_final": False, "sources": {}, "entries": {}}
        for attempt, previous, roles in (
            ("draft", None, ["outline", "literature_review", "section_writing"]),
            (
                "revision",
                "Draft",
                ["peer_review", "content_refinement", "format_review", "format_revision"],
            ),
        ):
            transport = ControllerTransport(
                controller, attempt, ledger, None, previous_latex=previous
            )
            for role in roles:
                transport(ModelRequest(role, "Synthetic request", controller.config.model, "text"))
        assert {
            role for role, text in seen.items() if "Include a main comparison table" in text
        } == {"section_writing", "content_refinement"}
        assert "only formatting and layout" in seen["format_revision"]
        assert "Fill only Introduction and Related Work" in seen["literature_review"]
        for role in ("content_refinement", "format_revision"):
            assert "ScientistTwo manuscript tools" in seen[role]
            assert "do not run tools" not in seen[role]
    finally:
        store.close()
