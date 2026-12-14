"""The 2026 single-GPU study. All preparation is local and model-free."""

import json
from pathlib import Path
from typing import Literal

from pydantic import Field

from ..models import Record

VENUES = ("emnlp26", "neurips26")
IDS = tuple(f"h100-{v}-{i:02}" for v in VENUES for i in range(1, 6))


class Topic(Record):
    title: str
    question_ko: str
    url: str = Field(
        pattern=r"^https://(aclanthology\.org/2026\.emnlp-main\.\d+/|arxiv\.org/abs/26\d{2}\.\d+v\d+)$"
    )
    oral_program: str = Field(
        pattern=r"^https://(docs\.google\.com/spreadsheets/|neurips\.cc/virtual/2026/oral/)"
    )
    session: str
    code: str = Field(pattern=r"^https://github\.com/[\w.-]+/[\w.-]+/tree/[0-9a-f]{40}$")
    table: str
    metric: str
    direction: Literal["maximize", "minimize"]
    reported_value: float
    hardware: str
    protocol: str
    search_space: dict[str, list[int | float]] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    guardrails: dict[str, dict] = {}
    hours_per_seed: int = Field(ge=1, le=24)
    campaign_days: int = Field(ge=1, le=28)

    def target(self):
        return self.model_dump(
            include={"title", "url", "table", "metric", "direction", "reported_value"}
        )

    def problem(self, identifier):
        from .policy import PaperProblem

        text = (
            f"{self.protocol}\nReference implementation at {self.code}.\n"
            f"Proposed extension for the single-H100 study (independent of the paper)\n"
            f"{self.question_ko}\n"
            "Run one configuration at a time on one H100 80 GB. Start with a memory probe. "
            "Use the following choices for candidate exploration only. Screen on development "
            "data, hold the evaluation protocol fixed and avoid a Cartesian grid. "
            "Report any differences from the paper and test the proposed mechanism with "
            "matched controls.\n" + json.dumps(self.search_space, sort_keys=True)
        )
        return PaperProblem(benchmark_id=identifier, problem=text, **self.target())

    def limits(self):
        return {
            "campaign_seconds": self.campaign_days * 86400,
            "max_calls": 1200,
            "max_experiments": 480,
            "call_seconds": 1800,
            "token_stop_threshold": 16_000_000,
        }

    def resources(self):
        return {
            "seconds": self.hours_per_seed * 3600,
            "grading_seconds": 7200,
            "cpus": 16,
            "threads": 16,
            "memory_mb": 131072,
            "shm_mb": 16384,
            "tmp_mb": 8192,
        }

    def development(self):
        return {
            "metric": self.metric,
            "direction": self.direction,
            "seeds": self.seeds,
            "metric_specs": self.guardrails,
        }

    def validate_task(self, native, development):
        """Also run on manifest reload so guardrails cannot silently disappear."""
        if native.benchmark != "workspace":
            raise ValueError(
                "H100 topics need a prepared workspace with a matching final evaluator"
            )
        gpu = native.resources.gpus
        if not gpu or gpu == "all" or "," in gpu:
            raise ValueError("Select exactly one allocated GPU with device=<index or UUID>")
        if native.metric != self.metric or native.direction != self.direction:
            raise ValueError("The final evaluator must match the H100 target metric and direction")
        if development.seeds != self.seeds:
            raise ValueError("Development seeds differ from the H100 protocol")
        for name, rule in self.guardrails.items():
            spec = development.metric_specs.get(name)
            if (
                not spec
                or spec.tolerance > 1e-6
                or any(getattr(spec, k) != v for k, v in rule.items())
            ):
                raise ValueError(f"Missing or changed H100 metric constraint for {name}")


def topics():
    data = json.loads(Path(__file__).with_name("h100_topics.json").read_text(encoding="utf-8"))
    if set(data) != set(IDS):
        raise ValueError("Expected five EMNLP and five NeurIPS oral papers")
    return {key: Topic.model_validate(data[key]) for key in IDS}


def get_topic(identifier):
    if identifier not in IDS:
        raise ValueError("Unknown H100 topic. See 'scientisttwo workflow h100'.")
    return topics()[identifier]
