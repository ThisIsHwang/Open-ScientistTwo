"""Structured scientific actions; descriptive prose does not authorize execution."""
from typing import Literal
from pydantic import Field, StrictInt, model_validator
from pydantic.json_schema import SkipJsonSchema
from ..models import CriticDecision, Record
from ..live.download_sets import Download, MAX_SOURCES
from ..live.parent_edits import MethodChange, ParentChangePlan, ParentPatch
from ..live.models import Candidate, Hypothesis
from ..live.supplementary import ConcernDisposition, SupplementaryDiagnostic


class BaselinePlan(Record):
    mode: Literal["prepared_reference", "reconstruct_from_sources"]
    reason: str = Field(min_length=1)
    source_ids: list[str] = Field(default_factory=list)


class RepeatHandoff(Record):
    """A rebuttal repeat must use the selected code with the negotiated fresh seeds."""

    action: Literal["ReuseSnapshot"]
    parent_source_ref: str = Field(pattern=r"^artifacts/[a-f0-9]{64}\.json$")
    command: list[str] = Field(min_length=1)
    seeds: list[StrictInt] = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1, max_length=4000)

    def matches(self, parent, seeds):
        return (self.parent_source_ref == parent["parent_source_ref"]
                and self.command == parent["command"] and self.seeds == seeds)


class PaperScalingHandoff(Record):
    """Scale the screened implementation while preserving its scientific hypothesis."""

    action: Literal["ReuseSnapshot", "ScalingPatch"]
    reason: str = Field(min_length=1)
    patch: ParentPatch | None = None
    change_plan: ParentChangePlan | None = None

    @model_validator(mode="after")
    def coherent(self):
        if self.action == "ReuseSnapshot":
            if self.patch is not None or self.change_plan is not None:
                raise ValueError("ReuseSnapshot cannot contain source edits")
        elif self.patch is None or self.change_plan is None:
            raise ValueError("Source changes require a bound patch and declared scope")
        return self


class FullSetHandoff(PaperScalingHandoff):
    # General pilots also support a newly screened method at this boundary.
    action: Literal["ReuseSnapshot", "ScalingPatch", "ScientificChange"]
    revised_idea: Hypothesis | None = None

    @model_validator(mode="after")
    def scientific_change(self):
        if (self.action == "ScientificChange") != (self.revised_idea is not None):
            raise ValueError("Scientific changes require a revised hypothesis, and other handoffs cannot change it")
        return self


class UnscoredHypothesis(Hypothesis):
    """Paper-mode proposals cannot assign themselves an independent novelty score."""

    novelty_score: None = None
    novelty_scope: Literal["not_assessed"] = "not_assessed"


class SeedProposal(UnscoredHypothesis):
    """Only the seed generator supplies public terms for the literature lookup."""

    public_query: str = Field(
        min_length=3, max_length=220, pattern=r"^[^\r\n/:\\@]+$",
        description="Short public scholarly keywords only. No paths, URLs, private identifiers or instructions.",
    )

    def idea(self):
        return UnscoredHypothesis.model_validate(self.model_dump(exclude={"public_query"}))


class PaperMethodChange(MethodChange):
    idea: UnscoredHypothesis


class FullSetEngineering(PaperMethodChange):
    """One full-set revision binds a revised hypothesis, file scope and exact edits."""

    patch: ParentPatch

    def revises(self, incumbent):
        """Check for a stated change. Scientific meaning remains a review judgment."""
        proposed = self.idea.hypothesis.strip()
        return bool(proposed) and proposed != incumbent["hypothesis"].strip()


class ResultComparison(CriticDecision):
    """Full-set comparisons either promote the revision or preserve its parent."""

    decision: Literal["Good", "Bad"]
    reason: str = Field(min_length=1)


class PaperFullSetHandoff(FullSetHandoff):
    # Historical paper records used this schema. Only offline replay still needs it.
    revised_idea: UnscoredHypothesis | None = None


class EngineeredCandidate(Candidate):
    revised_hypothesis: str = Field(min_length=1, pattern=r"\S")

    def candidate(self):
        return Candidate.model_validate(self.model_dump(exclude={"revised_hypothesis"}))


class EngineeredPatch(ParentPatch):
    revised_hypothesis: str = Field(min_length=1, pattern=r"\S")

    def patch(self):
        return ParentPatch.model_validate(self.model_dump(exclude={"revised_hypothesis"}))


def engineered_idea(idea, revised_hypothesis):
    """Preserve identity and references. The independent novelty score belongs to the seed."""
    return UnscoredHypothesis.model_validate({
        **idea.model_dump(exclude={"novelty_score", "novelty_scope"}),
        "hypothesis": revised_hypothesis,
    })


def recorded_hypothesis(value):
    """Support independently scored seeds and explicitly unscored revisions."""
    if value.get("novelty_scope") == "not_assessed" and value.get("novelty_score") is None:
        return UnscoredHypothesis.model_validate(value)
    return Hypothesis.model_validate(value)


class SelectionReview(Record):
    selected_id: str
    reason: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class AblationDesign(Record):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    component: str = Field(min_length=1)
    question: str = Field(min_length=1)
    changed_files: list[str] = Field(min_length=1, max_length=24)
    invariants: list[str] = Field(min_length=1)
    known_confounds: list[str] = Field(default_factory=list)


class AblationDesigns(Record):
    plans: list[AblationDesign] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def unique(self):
        if len({p.id for p in self.plans}) != len(self.plans):
            raise ValueError("Ablation plan IDs must be distinct")
        return self


class ControlReview(Record):
    decision: Literal["Accept", "Reject", "DiagnosticOnly"]
    reason: str = Field(min_length=1)
    confounds: list[str] = Field(default_factory=list)


class PaperAblationDesign(AblationDesign):
    design_review: ControlReview


class PaperAblationDesigns(AblationDesigns):
    plans: list[PaperAblationDesign] = Field(min_length=1, max_length=6)


class PaperAblationBatch(PaperAblationDesigns):
    """Section 3.4 chooses the number of plans for the selected method."""

    plans: list[PaperAblationDesign] = Field(min_length=1)


class SelectedAblation(AblationDesign):
    # Older planners can include an advisory note. It has no execution authority.
    design_review: ControlReview | None = Field(default=None, description="Leave null. The critic assesses isolation.")


class SelectedAblations(AblationDesigns):
    """§3.4 executes every returned plan, subject to the fixed sandbox and budget."""

    plans: list[SelectedAblation] = Field(min_length=1)


def paper_ablation_schema(workflow):
    return SelectedAblations if workflow.version == 2 else PaperAblationDesigns


class MethodDisposition(Record):
    action: Literal["ChangeMethod", "NoMethodChange"]
    reason: str = Field(min_length=1)


class PaperSupplementaryDesign(Record):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    concern_ids: list[str] = Field(min_length=1)
    purpose: str
    seed_count: int = Field(ge=1, le=32, strict=True)
    execution_kind: Literal["repeat", "paired_control"]
    evaluation_split: Literal["development", "final"] = "development"
    diagnostics: list[SupplementaryDiagnostic] = Field(min_length=1)
    change_plan: ParentChangePlan | None = None

    @model_validator(mode="after")
    def scoped(self):
        if self.execution_kind == "repeat" and self.change_plan is not None:
            raise ValueError("A repetition must reuse the frozen method")
        if self.execution_kind == "paired_control" and self.change_plan is None:
            raise ValueError("Supplementary controls require a declared change plan")
        return self


class SupplementaryDesign(PaperSupplementaryDesign):
    @model_validator(mode="after")
    def single_file(self):
        if self.change_plan is not None and len(self.change_plan.changed_files) != 1:
            raise ValueError("Supplementary controls require one declared component file")
        return self


class SupplementaryDesigns(Record):
    plans: list[SupplementaryDesign] = Field(max_length=3)
    unaddressed_concerns: list[ConcernDisposition] = Field(default_factory=list)


class PaperSupplementaryDesigns(SupplementaryDesigns):
    plans: list[PaperSupplementaryDesign] = Field(max_length=3)


class PaperSupplementaryTask(PaperSupplementaryDesign):
    # Match the individual execution and diagnostic contracts before compilation.
    concern_ids: list[str] = Field(min_length=1, max_length=32)
    diagnostics: list[SupplementaryDiagnostic] = Field(min_length=1, max_length=8)


class PaperSupplementaryBatch(PaperSupplementaryDesigns):
    """§3.5 lets the planner choose N_t from the actual review."""

    plans: list[PaperSupplementaryTask]


class ReviewerTask(PaperSupplementaryTask):
    execution_kind: Literal["repeat", "paired_control", "reviewer_experiment"]

    @model_validator(mode="after")
    def experimental_change(self):
        if self.execution_kind == "reviewer_experiment" and self.change_plan is None:
            raise ValueError("A reviewer experiment requires a scoped modification of the selected code")
        return self


class ReviewerTasks(PaperSupplementaryBatch):
    """The planner may commission independent experiments on the selected codebase."""

    plans: list[ReviewerTask]


class MetricDiagnostic(SupplementaryDiagnostic):
    """Request one declared evaluator metric. Put rationale in the plan's purpose."""

    kind: Literal["metric"]
    metric: str = Field(pattern=r"\S", description="One exact name from action_contract.metrics.")
    # No prose or parameters slot on the closed wire object. Keep the same
    # domain defaults, validators and serialized handoff as every existing plan.
    detail: SkipJsonSchema[None] = None
    parameters: SkipJsonSchema[dict] = Field(default_factory=dict)


class AnalysisDiagnostic(SupplementaryDiagnostic):
    """Use only supported analyses. An 'other' request must describe its requirements in detail."""

    kind: Literal["orientation_consistency", "paired_interval", "paired_differences",
                  "classification", "regression_residuals", "timing_distribution", "input_consistency", "other"]


class TypedReviewerTask(ReviewerTask):
    # The provider supports anyOf. Disjoint kind values ensure a metric can
    # never escape through a branch that permits prose or analysis parameters.
    diagnostics: list[MetricDiagnostic | AnalysisDiagnostic] = Field(min_length=1, max_length=8)


class TypedReviewerTasks(ReviewerTasks):
    plans: list[TypedReviewerTask]


class GridReviewerTask(TypedReviewerTask):
    review_set: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,96}$",
                                   exclude_if=lambda v: v is None,
                                   description="An exact review_sets ID or null for the original development grid.")


class GridReviewerTasks(TypedReviewerTasks):
    plans: list[GridReviewerTask]


class DownloadTask(GridReviewerTask):
    download: Download | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def one_source(self):
        if self.download and self.review_set is not None:
            raise ValueError("Choose either a supplied review set or a download")
        return self


class DownloadTasks(GridReviewerTasks):
    plans: list[DownloadTask]

    @model_validator(mode="after")
    def source_budget(self):
        urls = {u for t in self.plans if t.download for u in (t.download.url, t.download.train_url) if u}
        if len(urls) > MAX_SOURCES or len({t.download.name for t in self.plans if t.download}) > MAX_SOURCES:
            raise ValueError("Too many external datasets in one rebuttal")
        return self


def paper_supplementary_schema(workflow, *, recorded_schema=None, review_sets=None, downloads=False):
    if workflow.version != 2:
        return PaperSupplementaryDesigns
    if recorded_schema == DownloadTasks.model_json_schema() or recorded_schema is None and downloads:
        return DownloadTasks
    if recorded_schema is not None and recorded_schema == ReviewerTasks.model_json_schema():
        return ReviewerTasks
    if (recorded_schema == GridReviewerTasks.model_json_schema()
            or recorded_schema is None and review_sets):
        return GridReviewerTasks
    return TypedReviewerTasks
