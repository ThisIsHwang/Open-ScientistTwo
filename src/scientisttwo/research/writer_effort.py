"""Role policy for the Astra writing epoch, included in each fresh source identity."""

from collections.abc import Mapping
from typing import Final


CODEX_WRITER_EFFORT: Final = "high"
WRITER_ROLES: Final = frozenset({"draft", "initial_drafter", "draft_enhancer"})
PAPERORCHESTRA_WRITER_ROLES: Final = frozenset({
    "outline", "literature_review", "section_writing", "content_refinement", "format_revision",
})


def writing_role(role: str, inputs: Mapping) -> bool:
    """The controller and standalone transport supply role names outside manuscript text."""
    if role == "paperorchestra_model":
        upstream = inputs.get("upstream_role")
        return isinstance(upstream, str) and upstream in PAPERORCHESTRA_WRITER_ROLES
    if role.startswith("paperorchestra/"):
        return role.removeprefix("paperorchestra/") in PAPERORCHESTRA_WRITER_ROLES
    return role in WRITER_ROLES
