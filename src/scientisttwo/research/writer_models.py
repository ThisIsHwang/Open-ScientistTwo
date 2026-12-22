"""Codex model selection for new local writing runs, independent of manuscript text."""

from collections.abc import Mapping
from typing import Final

from ..store import IntegrityError


CODEX_WRITER_MODEL: Final = "gpt-6.2-sol"
WRITER_ROLES: Final = frozenset({"draft", "initial_drafter", "draft_enhancer"})
PAPERORCHESTRA_WRITER_ROLES: Final = frozenset({
    "outline", "literature_review", "section_writing", "content_refinement", "format_revision",
})


def writer_models(base: str) -> tuple[str, ...]:
    """Only the base and the authoring model may be admitted to a local ledger."""
    return (base,) if base == CODEX_WRITER_MODEL else (base, CODEX_WRITER_MODEL)


def routed_config(config) -> bool:
    """Use the frozen source set, so historical single-model runs keep their identity."""
    return (
        getattr(getattr(config, "provider", None), "kind", None) == "codex"
        and "research/writer_models.py" in getattr(config, "implementation", {})
    )


def codex_model(base: str, role: str, inputs: Mapping) -> str:
    """Select by controller role only. Review, experiments and drawing keep the base."""
    if role in WRITER_ROLES:
        return CODEX_WRITER_MODEL
    if role == "paperorchestra_model":
        upstream = inputs.get("upstream_role")
        if isinstance(upstream, str) and upstream in PAPERORCHESTRA_WRITER_ROLES:
            return CODEX_WRITER_MODEL
    return base


def backend_model(backend, base: str, role: str, inputs: Mapping) -> str:
    """A controller can also use an API, a scripted backend or a fixed-model relay."""
    resolve = getattr(backend, "model_for_request", None)
    if resolve is None:
        return base
    if getattr(backend, "model", base) != base:
        raise IntegrityError("Backend base model differs from the campaign model")
    return resolve(role, inputs)
