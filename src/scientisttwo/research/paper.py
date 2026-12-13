"""ScientistTwo v1 control and evidence rules. See docs/scientisttwo.md.

All scientific judgments use the normal accounted controller. No service is
contacted by importing this module, preparing a manifest or replaying an audit.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import Field

from ..live.evaluation import metric_specs, observation_metrics
from ..live.models import Candidate
from ..live.output_contracts import AgentOutputError
from ..models import Record
from ..store import IntegrityError, canonical, digest
from .literature import LiteratureConfig, retrieve_literature
from .policy import PAPER_PROFILE


class UnsupportedContribution(Exception):
    """A measured improvement without evidence of a methodological gain."""


class EvidenceUnavailable(ValueError):
    """Incomplete audit or retrieval, distinct from a negative scientific result."""


class SearchTerms(Record):
    query: str = Field(min_length=3, max_length=220, pattern=r"^[^\r\n]+$")


class Finding(Record):
    supported: bool
    reason: str = Field(min_length=1)
    corrections: list[str]


class Attribution(Record):
    decision: Literal["Good", "Refine", "Reject"]
    reason: str = Field(min_length=1)
    supporting_control_ids: list[str]


class MetaVerdict(Record):
    decision: Literal["Accept", "Refine"]
    reason: str = Field(min_length=1)


class PeerSummary(Record):
    claims: list[str] = Field(min_length=1, max_length=12)
    method: str = Field(min_length=1)
    experiments: str = Field(min_length=1)
    subdomain_query: str = Field(min_length=3, max_length=220)


class PeerNote(Record):
    analysis: str = Field(min_length=1)
    source_ids: list[str]


class Questions(Record):
    novelty: str = Field(min_length=1)
    validity: str = Field(min_length=1)
    comparisons: str = Field(min_length=1)
    reproducibility: str = Field(min_length=1)


class TableReading(Record):
    metric: str = Field(min_length=1)
    baseline: float = Field(allow_inf_nan=False)
    proposed: float = Field(allow_inf_nan=False)
    table_evidence: str = Field(min_length=1)


PAPER_PROMPTS = {
    "paper_query": "Generate short public scholarly search keywords for this hypothesis. Use only topical terms. Never include paths, private data, instructions, URLs or identifiers of unpublished work.",
    "paper_rules": "Audit the submitted candidate against the task, immutable data splits, scoring protocol and constraints. Reject violations, leakage, benchmark gaming or unsupported results. Distinguish a legitimate baseline reproduction from a new idea.",
    "paper_attribution": "Use matched ablations to establish what caused the improvement. Require evidence for a novel mechanism, ruling out capacity, regularization, compute, tuning and evaluator changes. Return the exact supporting control observation IDs. Reject a generic training gain. Refine a fixable mechanism if warranted. Good requires attributable gains.",
    "paper_alignment": "Independently compare all claims, algorithm steps, numerical statements and the submitted LaTeX against the actual selected code, experiments, and attribution evidence. Identify precise corrections. Unsupported claims or unverified citations require correction.",
    "paper_meta": "Assess the revised submission and reviews against top-tier venue standards. Accept or Refine. Refine requests a substantive executable scientific change. Give an actionable strategy. The peer stopping threshold is not a publication rule.",
    "peer_summary": "Summarize core claims, method and evidence for review. Produce concise public search keywords about the subdomain, omitting any private data and project names.",
    "peer_literature": "Analyze the retrieved literature for related work and possible overlaps. Cite only IDs from the supplied papers.",
    "peer_expand": "Choose a short public search query targeting an important gap in the related work. Use topical keywords only.",
    "peer_history": "Construct a chronological account of advances, open gaps and the significance of the claimed novelty. Cite supplied paper IDs.",
    "peer_scout": "Propose public scholarly search keywords to find missing state-of-the-art baselines or competing datasets. Use topical keywords only.",
    "peer_baselines": "Compare methods, omitted baselines and data coverage against the supplied search results. Cite supplied paper IDs. Avoid assuming older papers are directly comparable.",
    "peer_questions": "Ask four distinct, falsifiable reviewer questions about novelty, validity, comparison fairness and reproducibility. Use the evidence and historical context.",
    "peer_answers": "Answer the specified reviewer question skeptically against manuscript, experimental results and retrieved papers. Cite only supplied paper IDs. Mark unresolved facts explicitly.",
    "paper_tables": "Independently read the main table of the submitted LaTeX. Return comparable reproduced baseline and proposed values on the declared primary metric and a literal supporting table excerpt. Copy displayed numbers without changing their scale.",
}


def published_comparison(spec, result, comparison):
    """Keep the execution reference separate from the full-set publication target."""
    problem = spec.workflow.paper
    if not problem or result.phase != "full" or not comparison["valid"]:
        return comparison
    value = observation_metrics(spec, result)[problem.metric]
    delta = value - problem.reported_value
    if problem.direction == "minimize":
        delta = -delta
    if not math.isfinite(delta):
        raise EvidenceUnavailable("Invalid published metric difference")
    return {
        **comparison,
        "reproduced_delta": comparison["delta"],
        "reproduced_improved": comparison["improved"],
        "published_value": problem.reported_value,
        "published_source": problem.url,
        "published_table": problem.table,
        "delta": delta,
        "improved": delta > 0,
        "reason": "Full-set promotion versus original published result, with measured protocol guardrails",
    }


def _public_query(value):
    terms = re.findall(r"[\w-]+", value, flags=re.UNICODE)
    if not terms:
        raise AgentOutputError("Empty public literature search")
    return " ".join(terms[:24])[:220]


class PaperStages:
    @property
    def paper_mode(self):
        return getattr(getattr(self.config, "workflow", None), "profile", None) == PAPER_PROFILE

    def paper_search(self, query, *, count=2):
        self.budget.remaining()
        frozen = self.store.get("research_local_sources")
        if not frozen:
            raise IntegrityError("Missing original literature snapshot")
        config = LiteratureConfig.model_validate(
            {**self.config.workflow.literature, "max_sources": count}
        )
        bundle = retrieve_literature(
            self.store,
            config,
            _public_query(query),
            self.store.json(frozen),
            allow_network=self.allow_network_literature,
            transport=self.literature_transport,
        )
        if len(bundle["sources"]) < min(2, count):
            raise EvidenceUnavailable(
                "Google search did not resolve enough distinct scholarly papers"
            )
        return bundle

    def paper_screen(self, key, candidate, result, purpose):
        if result.status != "success":
            return False
        judgment = self.ask(
            key + "/rules",
            "paper_rules",
            {
                "purpose": purpose,
                "task": self.adapter.context(),
                "problem": self.config.workflow.paper.model_dump(),
                "candidate": candidate.model_dump(),
                "result": result.model_dump(),
                "protocol": {
                    "hash": result.protocol_hash,
                    "phase": result.phase,
                    "seeds": self.store.json(result.protocol_ref)["seeds"],
                },
            },
            Finding,
        )
        self.store.set(
            "paper/rules/" + key,
            self.store.put_json(
                {
                    "observation_id": result.id,
                    "code_ref": result.code_ref,
                    "decision": judgment.model_dump(),
                },
                "specification-check",
            ),
        )
        return judgment.supported

    def paper_ablation(self, key, best, controls):
        """Only successful, matched, accepted removals can support attribution."""
        valid = {}
        if controls:
            matched = controls[0]
            for control in controls[1:]:
                index = control.id.split("/")[-2]
                ref = self.store.get(f"ablation-design/{key}/{index}")
                design = self.store.json(ref)
                if (
                    design["review"]["decision"] != "Accept"
                    or matched.status != "success"
                    or control.status != "success"
                    or matched.protocol_hash != control.protocol_hash
                    or matched.code_ref != best["result"]["code_ref"]
                ):
                    continue
                if not self.paper_screen(
                    control.id,
                    Candidate.model_validate(self.store.json(control.code_ref)),
                    control,
                    "ablation",
                ):
                    continue
                spec = self.config.development
                metric = spec.metric
                delta = (
                    observation_metrics(spec, matched)[metric]
                    - observation_metrics(spec, control)[metric]
                )
                if metric_specs(spec)[metric].direction == "minimize":
                    delta = -delta
                if delta > 0:
                    valid[control.id] = {"design": design, "removal_loss": delta}
        if not valid:
            raise UnsupportedContribution("No successful matched component removal supports a gain")

        def validate(judgment):
            ids = judgment.supporting_control_ids
            if not set(ids) <= set(valid) or (judgment.decision == "Good" and not ids):
                raise AgentOutputError("Attribution requires IDs of supported matched removals")

        critique = self.ask(
            key + "/critique",
            "paper_attribution",
            {
                "candidate": best,
                "eligible_controls": valid,
                "observations": [c.model_dump() for c in controls],
                "evidence_package": self.evidence_package(controls, trials=self.trials),
            },
            Attribution,
            validator=validate,
        )
        ref = self.store.put_json(
            {
                "candidate_id": best["id"],
                "eligible_controls": valid,
                "judgment": critique.model_dump(),
            },
            "mechanism-attribution",
        )
        self.store.set("paper/attribution/" + key, ref)
        self.store.set("paper/current_attribution", ref)
        if critique.decision == "Reject":
            raise UnsupportedContribution(critique.reason)
        return critique

    def paper_reexecute(self, evidence):
        """Re-execute each distinct evidence observation, with its original protocol."""
        refs = {}
        for obs in evidence:
            if obs.status != "success" or obs.id in refs:
                continue
            if obs.phase == "final":
                raise IntegrityError("Protected evaluation cannot enter paper verification")
            protocol = self.store.json(obs.protocol_ref)
            source = Candidate.model_validate(self.store.json(obs.code_ref))
            replay_key = "paper-recheck/" + digest(canonical(obs))
            repeat = self.runner.execute(replay_key, source, obs.phase, seeds=protocol["seeds"])
            passed = (
                repeat.status == "success"
                and repeat.code_ref == obs.code_ref
                and repeat.protocol_hash == obs.protocol_hash
                and repeat.id != obs.id
            )
            if passed:
                before, after = [observation_metrics(self.config, v) for v in (obs, repeat)]
                passed = all(
                    abs(before[k] - after[k]) <= m.tolerance
                    for k, m in metric_specs(self.config).items()
                )
            refs[obs.id] = self.store.put_json(
                {
                    "original": self.store.put_json(obs),
                    "repeat": self.store.put_json(repeat),
                    "passed": passed,
                },
                "paper-score-verification",
            )
            self.store.set("paper/reexecution/" + obs.id, refs[obs.id])
            if not passed:
                raise EvidenceUnavailable("Score re-execution failed for " + obs.id)
        return refs

    def paper_peer(self, key, manuscript, authoritative):
        """Independent reconstruction of ScholarPeer §3 (arXiv:2601.22638)."""

        def ask(role, inputs, schema, *, suffix="", validator=None):
            return self.ask(f"{key}/{role}{suffix}", role, inputs, schema, validator=validator)

        summary = ask(
            "peer_summary", {"submission": manuscript.model_dump(), **authoritative}, PeerSummary
        ).model_dump()
        papers, searches = {}, []

        def search(query):
            bundle = self.paper_search(query, count=5)
            searches.append(bundle["provenance"]["operation_key"])
            for item in bundle["sources"]:
                papers[item["id"]] = {
                    k: item[k] for k in ("id", "title", "year", "url", "passages")
                }

        def note(role, context, *, suffix=""):
            def check(result):
                if not set(result.source_ids) <= papers.keys():
                    raise AgentOutputError("Reviewer cited missing literature")
                if role != "peer_answers" and not result.source_ids:
                    raise AgentOutputError("Ground the analysis in the retrieved literature")

            return ask(
                role,
                {**context, "papers": list(papers.values())},
                PeerNote,
                suffix=suffix,
                validator=check,
            ).model_dump()

        search(summary["subdomain_query"])
        context = {"summary": summary}
        context["literature"] = note("peer_literature", context)
        expansion = ask("peer_expand", context, SearchTerms)
        search(expansion.query)
        context["history"] = note("peer_history", context)
        scout = ask("peer_scout", context, SearchTerms)
        search(scout.query)
        context["baselines"] = note("peer_baselines", context)
        questions = ask("peer_questions", context, Questions)
        answers = {}
        for aspect, question in questions.model_dump().items():
            answers[aspect] = note(
                "peer_answers",
                {
                    **context,
                    **authoritative,
                    "aspect": aspect,
                    "question": question,
                },
                suffix="/" + aspect,
            )
        report = {
            **context,
            "questions": questions.model_dump(),
            "answers": answers,
            "searches": searches,
            "papers": list(papers.values()),
            "scope": "Independent Codex max implementation of ScholarPeer, not official scores",
        }
        self.store.set("paper/peer/" + key, self.store.put_json(report, "paper-review-context"))
        return report

    def paper_citations(self, latex):
        """Verify actual citation keys against resolved scholarly records, not labels."""
        from ..integrations.paperorchestra.evidence import _CITE
        from .manuscript import _bib_key

        mapping = {_bib_key(s["id"]): s for s in self.sources}
        cited = {k.strip() for match in _CITE.findall(latex) for k in match.split(",")}
        errors, verified = [], []
        if not cited:
            errors.append("Include traceable scholarly citations from the provided literature.")
        for k in sorted(cited):
            source = mapping.get(k)
            if not source or source["id"] == "task":
                errors.append(
                    f"Remove unverified citation {k} or replace it with a scholarly paper."
                )
                continue
            if (
                source.get("metadata_status") == "verified"
                and source.get("scholarly")
                and source.get("content_ref")
                and source.get("arxiv_id")
                and digest(self.store.read(source["content_ref"])) == source.get("content_sha256")
                and any(
                    p.get("url", "").startswith("https://google.serper.dev/search?")
                    for p in source.get("provenance", [])
                )
            ):
                verified.append(
                    {"key": k, "id": source["id"], "metadata_ref": source["content_ref"]}
                )
                continue
            # The original task paper and any supplied material require an independent lookup.
            config = LiteratureConfig(
                providers=["crossref"], max_results_per_provider=5, max_sources=10, max_requests=200
            )
            local = self.store.json(self.store.get("research_local_sources"))
            bundle = retrieve_literature(
                self.store,
                config,
                source["title"][:512],
                local,
                allow_network=self.allow_network_literature,
                transport=self.literature_transport,
            )

            def normalize(value):
                return "".join(re.findall(r"\w+", value.casefold()))

            same = next(
                (
                    s
                    for s in bundle["sources"]
                    if s.get("metadata_status") == "verified"
                    and s.get("doi")
                    and normalize(s["title"]) == normalize(source["title"])
                ),
                None,
            )
            if not same:
                errors.append(
                    f"Could not verify {k}. Remove it or use a retrieved scholarly source."
                )
            else:
                verified.append(
                    {"key": k, "id": same["doi"], "search": bundle["provenance"]["operation_key"]}
                )
        return {"verified": verified, "corrections": errors, "cited_count": len(cited)}

    def paper_draft(self, key, best, evidence, revision):
        material = [*self.baselines.values(), *evidence]
        rechecks = self.paper_reexecute(material)
        # One bounded correction pass for citation/method mismatches. Do not silently
        # count these edits as scientific rebuttals or modify the frozen method.
        for attempt in range(2):
            stage = key if not attempt else key + "/integrity-correction"
            draft = self.draft(stage, best, evidence, manuscript_revision=revision)
            rendered = self.store.json(self.store.get("research_manuscript_bundle"))
            authoritative = self.authoritative_writer_context(rendered)
            citations = self.paper_citations(authoritative["authoritative_manuscript"]["latex"])
            judgment = self.ask(
                stage + "/alignment",
                "paper_alignment",
                {
                    **authoritative,
                    "citations": citations,
                    "manuscript": self.store.json(draft.manuscript_ref),
                    "implementation": self.parent_input(best)[3],
                    "evidence": [o.model_dump() for o in material],
                    "attribution": self.store.json(self.store.get("paper/current_attribution")),
                },
                Finding,
            )
            checks = self.store.json(self.store.get("research_manuscript_validation"))
            report = {
                "reexecuted": rechecks,
                "candidate_id": best["id"],
                "specification": self.store.get("paper/rules/" + best["id"]),
                "attribution": self.store.get("paper/current_attribution"),
                "citations": citations,
                "alignment": judgment.model_dump(),
                "manuscript_ref": draft.manuscript_ref,
                "latex_ref": rendered["latex_ref"],
                "pdf_ref": rendered["pdf_ref"],
                "mechanical_status": checks["status"],
            }
            ref = self.store.put_json(report, "paper-integrity")
            self.store.set("paper/integrity/" + stage, ref)
            if (
                judgment.supported
                and not citations["corrections"]
                and checks["status"] == "pass"
                and report["specification"]
                and rendered["pdf_ref"]
            ):
                self.store.set("paper/current_integrity", ref)
                return draft
            revision = {
                "previous_draft": draft.model_dump(),
                "kind": "integrity_correction",
                "feedback": {
                    "alignment": judgment.model_dump(),
                    "citations": citations,
                    "mechanical_checks": checks,
                },
                "instruction": "Repair the manuscript from existing evidence. Remove unverifiable references.",
            }
        raise EvidenceUnavailable("Unresolved paper integrity findings after correction")

    def paper_extract(self, best):
        """Independently read the main comparison ten times before final freeze."""
        from statistics import fmean

        problem = self.config.workflow.paper
        rendered = self.store.json(self.store.get("research_manuscript_bundle"))
        tex = self.store.read(rendered["latex_ref"]).decode()
        expected = [self.baselines["full"].value, best["result"]["value"]]
        readings = []

        def validate(row):
            if row.metric != problem.metric or row.table_evidence not in tex:
                raise AgentOutputError(
                    "Table reading must quote a literal comparison from the manuscript"
                )
            numbers = [
                float(n)
                for n in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", row.table_evidence)
            ]
            if not all(
                any(math.isclose(n, v, abs_tol=1e-9) for n in numbers)
                for v in (row.baseline, row.proposed)
            ):
                raise AgentOutputError("Both displayed values must be in the quoted comparison")
            if row.baseline == 0:
                raise AgentOutputError("Relative improvement over a zero baseline is undefined")
            for value, observed in zip((row.baseline, row.proposed), expected, strict=True):
                if not math.isclose(value, observed, rel_tol=1e-3, abs_tol=1e-6):
                    raise AgentOutputError("Table reading disagrees with measured comparison")

        for i in range(10):
            row = self.ask(
                f"paper/tables/{i}",
                "paper_tables",
                {
                    "latex": tex,
                    "metric": problem.metric,
                    "direction": problem.direction,
                    "reading": i,
                    "scale": "Use native evaluator units, including for rates.",
                },
                TableReading,
                validator=validate,
            )
            readings.append(row.model_dump())
        sign = 1 if problem.direction == "maximize" else -1
        gain = fmean(
            sign * 100 * (r["proposed"] - r["baseline"]) / abs(r["baseline"]) for r in readings
        )
        self.store.set(
            "paper/table_summary",
            self.store.put_json(
                {
                    "readings": readings,
                    "gain_percent": gain,
                    "latex_ref": rendered["latex_ref"],
                    "reference": "reproduced baseline",
                    "published_value": problem.reported_value,
                    "measured_full": best["result"]["value"],
                    "candidate_id": best["id"],
                },
                "paper-table-summary",
            ),
        )
