"""Codex model and reasoning policy for new runs and frozen local campaigns."""

from collections.abc import Mapping
from typing import Final

from ..providers.config import REASONING_EFFORT
from ..store import IntegrityError
from .writer_effort import CODEX_WRITER_EFFORT, writing_role


ORCHESTRA_ROLES: Final = frozenset({"paperorchestra_model", "paperorchestra_bindings"})
CODEX_WRITER_MODEL: Final = "gpt-6.3-astra"
LEGACY_WRITER_MODEL: Final = "gpt-6.2-sol"


def writer_models(base: str, *, legacy=False) -> tuple[str, ...]:
    """Only the base and the authoring model may be admitted to a local ledger."""
    writer = LEGACY_WRITER_MODEL if legacy else CODEX_WRITER_MODEL
    return (base,) if base == writer else (base, writer)


def routed_config(config) -> bool:
    """Use the frozen source set, so historical single-model runs keep their identity."""
    return (
        getattr(getattr(config, "provider", None), "kind", None) == "codex"
        and "research/writer_models.py" in getattr(config, "implementation", {})
    )


def routed_effort_config(config) -> bool:
    """The previous two-model policy predates role-specific reasoning."""
    return routed_config(config) and "research/writer_effort.py" in config.implementation


def codex_model(base: str, role: str, inputs: Mapping, *, legacy=False) -> str:
    if writing_role(role, inputs):
        return LEGACY_WRITER_MODEL if legacy else CODEX_WRITER_MODEL
    return base


def codex_effort(base: str, role: str, inputs: Mapping, *, legacy=False) -> str:
    """Even when both roles use the same model, review keeps the study effort."""
    return CODEX_WRITER_EFFORT if not legacy and writing_role(role, inputs) else REASONING_EFFORT


def backend_model(backend, base: str, role: str, inputs: Mapping) -> str:
    """A controller can also use an API, a scripted backend or a fixed-model relay."""
    resolve = getattr(backend, "model_for_request", None)
    if resolve is None:
        return base
    if getattr(backend, "model", base) != base:
        raise IntegrityError("Backend base model differs from the campaign model")
    return resolve(role, inputs)


def backend_effort(backend, base: str, role: str, inputs: Mapping) -> str | None:
    """Only current local Codex writers add effort fields to sealed artifacts."""
    resolve = getattr(backend, "effort_for_request", None)
    if resolve is None or not getattr(backend, "route_writing", False) or backend.legacy_writer:
        return None
    if backend.model != base:
        raise IntegrityError("Backend base model differs from the campaign model")
    return resolve(role, inputs)
