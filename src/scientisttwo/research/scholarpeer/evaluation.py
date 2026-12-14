"""Separate Appendix H judging. Never send judge outputs into manuscript development."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import random
from statistics import fmean, pstdev
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, create_model, model_validator

from ...models import Record
from ..policy import DEFAULT_SEARCH, SearchProvider
from .prompts import INSTRUCTION, render, search_scope
from .workflow import TERM, TEXT

DIMENSIONS = (
    "Technical Accuracy",
    "Constructive Value",
    "Analytical Depth",
    "Novelty and Significance Assessment",
    "Overall",
)
SOURCES = "Novelty and Significance Assessment External Sources Used"
Rating = Annotated[int, Field(ge=1, le=10, strict=True)]
Winner = Literal["A", "B", "Tie"]
Document = Annotated[str, Field(min_length=1, max_length=400_000)]


class Paper(Record):
    search_provider: SearchProvider = DEFAULT_SEARCH
    paper_text: Document
    cutoff_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")

    @model_validator(mode="after")
    def valid_cutoff(self):
        if date.fromisoformat(self.cutoff_date) > datetime.now(timezone.utc).date():
            raise ValueError("Expected a historical cutoff or today's date")
        return self


class Submission(Paper):
    task: Literal["review"]
    title: TEXT
    abstract: TEXT
    review_guidelines: Document | None = None
    review_examples: str = Field(default="", max_length=100_000)

    @property
    def review_cutoff(self):
        return self.cutoff_date


class Single(Paper):
    task: Literal["hmax"]
    ai_review: Document
    human_review: list[Document] = Field(min_length=1)


class Comparison(Paper):
    task: Literal["pairwise"]
    review_a: Document
    review_b: Document


class Gains(Record):
    task: Literal["gains"]
    model_a: TEXT
    model_b: TEXT
    sxs_evaluations: list[dict] = Field(min_length=1)


TASK = TypeAdapter(Annotated[Submission | Single | Comparison | Gains, Field(discriminator="task")])


class QueryPlan(Record):
    queries: list[TERM] = Field(min_length=2, max_length=6)


def _judgment(pairwise):
    fields = {}
    for name in DIMENSIONS:
        if name.startswith("Novelty"):
            fields[SOURCES] = (
                list[TEXT],
                Field(description="IDs of supplied search results actually used"),
            )
        fields[name + " Reason"] = (TEXT, ...)
        if pairwise:
            fields[name + " Better Assistant"] = (Winner, ...)
        else:
            fields[name + " Score"] = (Rating, ...)
    return create_model("SideBySide" if pairwise else "HMax", __base__=Record, **fields)


HMax = _judgment(False)
SideBySide = _judgment(True)


class Factor(Record):
    category: TEXT
    explanation: TEXT


class GainsReport(Record):
    gains: list[Factor] = Field(max_length=5)
    losses: list[Factor] = Field(max_length=5)


def judge(job, ask, search, seed):
    if isinstance(job, Gains):
        params = job.model_dump(exclude={"task", "search_provider"})
        params["num_samples"] = len(job.sxs_evaluations)
        params["sxs_evaluations"] = json.dumps(job.sxs_evaluations, ensure_ascii=False)
        prompt = render("gains", **params)
        report = ask(
            "gains",
            "judge_gains",
            {
                "published_prompt": prompt,
                "instruction": INSTRUCTION + " Represent category maps as lists of factors.",
            },
            GainsReport,
        )
        result = {}
        for field in ("gains", "losses"):
            factors = getattr(report, field)
            categories = {f.category: f.explanation for f in factors}
            if len(categories) != len(factors):
                raise ValueError("Duplicate gain/loss category")
            result[job.model_a + " " + field.title()] = categories
        return result

    paired = isinstance(job, Comparison)
    rng = random.Random(seed)
    trials = []
    for i in range(3):
        values = job.model_dump(exclude={"task", "search_provider"})
        swap = paired and rng.choice([True, False])
        if swap:
            values["review_a"], values["review_b"] = values["review_b"], values["review_a"]
        if not paired:
            values["human_review"] = json.dumps(job.human_review, ensure_ascii=False)
        prompt = render(job.task, **values)
        plan = ask(
            f"{i}/queries",
            "judge_queries",
            {
                "published_prompt": prompt,
                "instruction": "Prepare only short public topic searches "
                "to verify novelty claims for this evaluation. Omit identifiers and private information.",
            },
            QueryPlan,
        )
        records = search.find(plan.queries)
        reply = ask(
            f"{i}/decision",
            "judge_" + job.task,
            {
                "published_prompt": prompt,
                "search_results": records,
                "search_scope": search_scope(job.search_provider),
                "instruction": INSTRUCTION + " Cite supplied source IDs in external sources. "
                "Return only the final JSON evaluation, with concise evidence for each rating.",
            },
            SideBySide if paired else HMax,
        ).model_dump()
        index = {v["id"]: v for v in records}
        if not reply[SOURCES] or not set(reply[SOURCES]) <= index.keys():
            raise ValueError("Judge must cite retrieved scholarly sources")
        reply[SOURCES] = [index[sid] for sid in dict.fromkeys(reply[SOURCES])]
        if swap:
            for dimension in DIMENSIONS:
                name = dimension + " Better Assistant"
                reply[name] = {"A": "B", "B": "A", "Tie": "Tie"}[reply[name]]
        trials.append({"swapped": swap, "judgment": reply})
    summary = {}
    for dimension in DIMENSIONS:
        if paired:
            winners = [v["judgment"][dimension + " Better Assistant"] for v in trials]
            summary[dimension] = {k: winners.count(k) for k in ("A", "B", "Tie")}
        else:
            scores = [v["judgment"][dimension + " Score"] for v in trials]
            summary[dimension] = {"mean": fmean(scores), "std": pstdev(scores)}
    return {
        "trials": trials,
        "summary": summary,
        "labels": "Verdicts in input order. Reasons use the presented order indicated by swapped.",
    }
