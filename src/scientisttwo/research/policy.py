"""Frozen workflow choices; model backend and experiment task are independent."""

from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Literal
import unicodedata

from pydantic import Field, model_validator

from ..models import Record


PAPER_PROFILE = "scientisttwo-codex-max"
LOCAL_PAPER_MAX_TOKENS = 60_000_000
SearchProvider = Literal["browser", "vertex_google", "google_scholar", "google", "public", "openalex_s2"]
DEFAULT_SEARCH: SearchProvider = "openalex_s2"


def search_options(provider: SearchProvider):
    if provider == "vertex_google":
        return {"request_timeout_seconds": 60}
    return {}


def benchmark_titles():
    return json.loads(Path(__file__).with_name("benchmark_titles.json").read_text())


class PaperProblem(Record):
    """Original paper inputs, frozen separately from the reproduced observations."""

    title: str = Field(min_length=1, max_length=1000)
    url: str = Field(pattern=r"^https://[^\s]+$", max_length=2000)
    problem: str = Field(min_length=1, max_length=100_000)
    table: str = Field(min_length=1, max_length=2000)
    metric: str = Field(min_length=1)
    direction: Literal["maximize", "minimize"]
    reported_value: float = Field(allow_inf_nan=False, strict=True)
    benchmark_grid_sha256: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$", exclude_if=lambda value: value is None
    )
    # N0 is not specified. Figure 9 distinguishes the initial batch from k=1..4.
    initial_count: int = Field(default=2, ge=1, le=4)
    # Freeze this at preparation so a resumed review cannot drift into future literature.
    review_cutoff: str = Field(default_factory=lambda: datetime.now(timezone.utc).date().isoformat(),
                              pattern=r"^\d{4}-\d{2}-\d{2}$")
    search_provider: SearchProvider = DEFAULT_SEARCH
    review_guidelines: str | None = Field(default=None, min_length=1, max_length=30_000)
    review_examples: str = Field(default="", max_length=100_000)
    benchmark_id: str | None = Field(
        default=None, pattern=r"^(neurips25|iclr26|icml26|h100-emnlp26|h100-neurips26)-\d\d$"
    )

    @model_validator(mode="after")
    def validate_task(self):
        if any(not value.strip() for value in (self.title, self.problem, self.table, self.metric)):
            raise ValueError("A paper requires a nonblank title, problem, table and primary metric")
        if date.fromisoformat(self.review_cutoff) > datetime.now(timezone.utc).date():
            raise ValueError("The review cutoff cannot be in the future")
        if self.benchmark_id and self.benchmark_id.startswith("h100-"):
            from .h100 import get_topic

            target = get_topic(self.benchmark_id).target()
            if any(getattr(self, key) != value for key, value in target.items()):
                raise ValueError("Problem differs from the selected H100 paper or published target")
        elif self.benchmark_id:
            text = unicodedata.normalize("NFKD", self.title).casefold()
            normalized = "".join(c for c in text if c.isalnum())
            if (
                benchmark_titles().get(self.benchmark_id)
                != hashlib.sha256(normalized.encode()).hexdigest()
            ):
                raise ValueError("Problem title differs from the selected Appendix A.1 row")
        return self


class ResearchPolicy(Record):
    # Manifest revisions identify immutable historical contracts, never a CLI switch.
    version: Literal[1, 2] = 1
    profile: Literal[
        "offline-pilot", "research-pilot", "paper-methodology", "scientisttwo-codex-max"
    ] = "research-pilot"
    paper: PaperProblem | None = None
    seed_ideas: int = Field(default=3, ge=2, le=8)
    # Pilots and older manifests use a fixed attempt count. §3.1 fills the
    # ScientistTwo seed pool subject to campaign resources only.
    novelty_attempts: int | None = Field(default=2, ge=1, le=3)
    max_ablation_plans: int = Field(default=3, ge=1, le=6)
    writing_refinements: int = Field(default=1, ge=0, le=2)
    baseline_mode: Literal["prepared_reference", "reconstruct_from_sources"] = "prepared_reference"
    literature: dict = Field(default_factory=dict)
    network_literature: bool = False
    closing_fraction: float = Field(default=0.2, ge=0, lt=0.5)
    estimated_tokens_per_call: int = Field(default=15000, ge=1)
    compiler_image: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    require_pdf: bool = False
    template_directory: str | None = None
    # The schema default preserves previously frozen manifests. New live research
    # CLI manifests explicitly select PaperOrchestra; offline fixtures stay light.
    writer_backend: Literal["canonical", "paperorchestra"] = "canonical"
    paperorchestra_root: str | None = None
    # Legacy and isolated exports have no controller search service.
    paperorchestra_literature: Literal["frozen", "hybrid"] = "frozen"
    paperorchestra_discovery: Literal["legacy", "outline"] = "legacy"
    paperorchestra_plotting: Literal["supplied", "paperbanana"] = "supplied"
    paperorchestra_plot_image: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    paperorchestra_reference_dir: str | None = None
    paperorchestra_reference_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    paperorchestra_reflections: int = Field(default=1, ge=1, le=3)
    paperorchestra_ensemble: int = Field(default=3, ge=1, le=3)
    # Optional dedicated direct Codex runtime. All upstream roles use this
    # model at max, independently of research and external peer review.
    paperorchestra_codex_model: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,99}$"
    )
    # Standalone/pilot limits remain frozen. New studies share the campaign limit.
    paperorchestra_max_calls: int | None = Field(default=24, ge=1, le=120)
    # Optional adapter mitigation, not a model token cap. None retains the
    # original complete-response request and its existing 250000-character schema.
    paperorchestra_max_response_chars: int | None = Field(
        default=None, ge=1, le=250_000, strict=True
    )
    # A soft scope choice; complete source and evidence validation remain mandatory.
    paperorchestra_writing_scope: Literal["upstream", "concise_note"] = "upstream"
    # Some Slurm Podman profiles enforce physical RAM but inherit the host's
    # swap policy. This must be selected and recorded explicitly.
    paperorchestra_swap_policy: Literal["deny", "inherit"] = "deny"

    @model_validator(mode="after")
    def pdf_contract(self):
        if self.paperorchestra_codex_model is not None and (
            self.version != 2 or self.profile != PAPER_PROFILE or self.writer_backend != "paperorchestra"
        ):
            raise ValueError("Dedicated PaperOrchestra model requires a direct ScientistTwo v2 study")
        if self.version == 2 and self.profile != PAPER_PROFILE:
            raise ValueError("The revised research manifest requires ScientistTwo")
        if (self.paperorchestra_max_calls is None) != (self.version == 2):
            raise ValueError("Writer budget differs from the frozen manifest version")
        if self.novelty_attempts is None and self.profile != PAPER_PROFILE:
            raise ValueError("Pilot novelty screening requires an attempt count")
        if self.paperorchestra_literature == "hybrid" and self.profile != PAPER_PROFILE:
            raise ValueError("Hybrid literature requires the ScientistTwo search profile")
        if self.writer_backend == "paperorchestra":
            if self.compiler_image is None:
                raise ValueError("PaperOrchestra requires a pinned PDF image")
            if not self.paperorchestra_root:
                from ..integrations.paperorchestra.runtime import bundled_upstream_root

                # Preserve explicit frozen paths. Actual byte verification is a
                # writer/preflight operation, not a model-schema side effect.
                self.paperorchestra_root = str(bundled_upstream_root())
            if self.template_directory is not None:
                raise ValueError("PaperOrchestra uses its pinned upstream template")
            self.require_pdf = True
        if self.require_pdf and self.compiler_image is None:
            raise ValueError("Required PDF generation needs an explicitly pinned compiler image")
        return self


def profile_updates(name=PAPER_PROFILE, *, problem: PaperProblem | None = None):
    if name not in {"offline-pilot", "research-pilot", "paper-methodology", PAPER_PROFILE}:
        raise ValueError("Unknown research workflow profile")
    if name == PAPER_PROFILE:
        provider = problem.search_provider if problem else DEFAULT_SEARCH
        return {
            "engine_version": "research-v2",
            "workflow": ResearchPolicy(
                version=2,
                profile=name,
                paper=problem,
                paperorchestra_literature="hybrid",
                paperorchestra_discovery="outline",
                paperorchestra_plotting="paperbanana",
                paperorchestra_reflections=3,
                paperorchestra_max_calls=None,
                seed_ideas=(problem.initial_count if problem else 2) + 4,
                novelty_attempts=None,
                baseline_mode="reconstruct_from_sources",
                max_ablation_plans=6,
                network_literature=True,
                literature={
                    "providers": [provider],
                    "max_sources": 2,
                    **search_options(provider),
                    "max_results_per_provider": 10,
                    "retrieve_arxiv_html": False,
                    "max_requests": 600,
                },
                closing_fraction=0,
                writing_refinements=0,
            ),
            "limitation_rounds": 16,
            "search_rounds": 4,
            "engineering_retries": 2,
            "ablation_refinements": 1,
            "review_rounds": 2,
            "meta_refinements": 1,
            "manuscript_revisions": 0,
            "success_target": 4,
        }
    if problem is not None:
        raise ValueError("Paper inputs require the ScientistTwo reproduction profile")
    paper = name == "paper-methodology"
    return {
        "engine_version": "research-v2",
        "workflow": ResearchPolicy(
            profile=name, seed_ideas=5 if paper else 3, max_ablation_plans=6 if paper else 3
        ),
        "limitation_rounds": 16 if paper else 2,
        "search_rounds": 4 if paper else 2,
        "engineering_retries": 2 if paper else 1,
        "ablation_refinements": 1,
        "review_rounds": 2 if paper else 1,
        "meta_refinements": 1,
        "manuscript_revisions": 1,
        "success_target": 4,
    }
