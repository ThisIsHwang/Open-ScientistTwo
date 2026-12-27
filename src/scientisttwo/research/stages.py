"""Scientific role handoffs for the shared research-v2 engine."""
import itertools
import math
import unicodedata

from ..live.models import Candidate, Hypothesis
from ..live.output_contracts import AgentOutputError
from ..live.parent_edits import (ParentChangePlan, apply_parent_patch, ParentEditError,
                                 validate_executable_parent_change)
from ..live.source_tree import candidate_snapshot, compare_source_trees
from ..live.runtime import LiveBudgetExhausted
from ..store import canonical, IntegrityError
from .contracts import (BaselinePlan, FullSetHandoff, SelectionReview, AblationDesigns, paper_ablation_schema,
                        ControlReview, MethodDisposition, PaperScalingHandoff,
                        SeedProposal, recorded_hypothesis)
from .literature import (LiteratureConfig, NoveltyAssessment, SeedNoveltyAssessment,
                         retrieve_literature, validate_novelty)
from .diagnostic_stages import DiagnosticStages
from .paper import EvidenceUnavailable, PaperStages, ablation_reference, published_comparison
from .scholarpeer.workflow import CALLS, rebuttal_rejection, run_review
from .scholarpeer.search import ScholarSearch


ROLE_INSTRUCTIONS = {
    "initial_idea": "Propose one testable seed hypothesis addressing the verified limitations. Use supplied documents only for source_ids. Novelty is independently assessed later; do not certify originality.",
    "additional_idea": "Propose one distinct hypothesis addressing the verified limitations and differences from existing ideas. Respond to prior novelty criticism without inventing references. Novelty is independently assessed.",
    "novelty_checker": "Independently compare the idea with the supplied retrieved passages. Identify overlap and specific distinction, with uncertainty and limitations. Use only bundle source IDs. No global novelty certification; metadata-only records are not fully read papers.",
    "baseline_plan": "Identify the permitted baseline preparation mode and its provenance. Prepared references are immutable. Reconstruction is allowed only when explicitly offered by the task; incomplete starters are not reproduced scientific baselines.",
    "baseline_coder": "Reconstruct the declared baseline within supplied approved files, dependencies and task constraints. Return reproducible candidate code, not model-written scores. Preserve evaluation and data protocols.",
    "baseline_engineer": "Repair the supplied reconstructed baseline using actual execution diagnostics. Preserve the declared reference method, data and scoring protocol; edit only task-permitted source. Do not replace it with an improved research candidate or fabricate scores.",
    "full_set_coder": "Inspect the exact screened snapshot and full-set evaluation contract. Return ReuseSnapshot when no edit is needed. A ScalingPatch may change only task-declared scaling paths. ScientificChange requires renewed subset screening; never disguise a method change as scaling.",
    "selection_review": "Explain selection among the offered eligible full-set results. Choose only an eligible ID under the controller-owned comparison policy. Consider recorded methodology critiques and limitations; never override failed constraints.",
    "ablation_planner": "Plan component removal tests, without code. Name the scientific question, changed files, invariants and known confounds. Multiple files may implement one component. Do not equate file isolation with causal isolation.",
    "ablation_coder": "Implement only the declared ablation against the exact supplied parent. Return unique anchored edits; preserve other bytes, command, initialization and protocol unless explicitly in the plan. Never fabricate measurements.",
    "control_reviewer": "Inspect the declared question and materialized source difference before execution. Accept a supported control, Reject an invalid design, or DiagnosticOnly for a useful but confounded comparison. Identify changes to active capacity, initialization, normalization and compute. This is a scientific judgment, not proof of causal isolation.",
    "method_disposition": "Determine whether feedback justifies a new executable method. Return NoMethodChange if only editorial changes or no defensible method change is warranted; do not force a source comment or formatting edit. Otherwise return ChangeMethod with a concrete rationale.",
    "initial_drafter": "Write a complete research manuscript in the canonical schema using the evidence ledger and source passages. Include actual negative/inconclusive results and limitations. Numerical claims and literature assertions need the provided evidence identifiers; no new experiments or fabricated measurements.",
    "writing_critic": "Review the complete manuscript for factual grounding, citation support, missing sections and clarity. Do not invent empirical evidence. Distinguish mechanically verified facts from scientific interpretation.",
    "draft_enhancer": "Revise the complete previous manuscript using supplied writing/peer/meta feedback and current evidence only. Preserve experimental facts; fix or remove unsupported claims. Do not request code execution or invent new results.",
    "paperorchestra_model": "Execute the supplied original PaperOrchestra writing or review prompt using only the supplied evidence and media. Return its complete requested output as text in output. Do not invent measurements, sources or completed experiments. Follow the controller's explicit evidence and revision constraints; do not run tools or experiments.",
    "paperorchestra_bindings": "Index the exact supplied PaperOrchestra manuscript into the requested structured evidence binding schema. Bind the exact source hash, literal sections and claim quotations; do not rewrite the manuscript. Use only supplied evidence/source IDs. Unsupported claims must fail validation, never be concealed or reclassified to make them pass.",
    "scientific_review": "Independently review the submitted manuscript and evidence. Use a 1–10 scale for the overall score and every rubric rating and explicitly return score_scale=10; 8/10 is the early-stop threshold. Do not use a five-point scale or silently convert a prior score. Judge the declared task scope, confidence and stable actionable concerns. Distinguish execution, responses and scientific resolution. Do not invent experiments or concern IDs merely because a score is low. High scores cannot excuse failed factual checks. Review acceptance is internal only.",
    "rebuttal_coder": "Implement the accepted supplementary experiment using its specified action and declared file scope. The controller owns exact seeds, scoring and diagnostics.",
    "rebuttal_planner": "Map each review concern to an exact supported supplementary task or an explicit unaddressed disposition. Choose a task from action_contract.execution_kinds and declare seeds, metrics/diagnostics and permitted changes without writing code. Unsupported requests remain unfulfilled; prose cannot request hidden actions.",
}


class ResearchAdmissionDeferred(RuntimeError):
    """An optional block was not admitted so existing evidence can be closed out."""


def proposal_identity(text):
    """Preserve case and mathematical symbols while ignoring whitespace variants."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def legacy_proposal_identity(text):
    """Only for replaying pre-candidate-counting campaign decisions."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def scaling_contract(adapter, parent, context):
    """Resolve opt-in scale-up edits against this exact screened candidate."""
    contract = adapter.context()
    resolve = getattr(adapter, "scaling_paths_for", None)
    declared = resolve(parent) if callable(resolve) else contract.get("scaling_paths", [])
    paths = [path for path in declared if path in context["editable_paths"]]
    if callable(resolve) or "scaling_paths" in contract:
        contract = {**contract, "scaling_paths": paths}
    return contract, paths


def _seed_collision(idea, existing, rejected=(), *, normalize=proposal_identity):
    for field in ("title", "hypothesis"):
        value = normalize(getattr(idea, field))
        if not value:
            return f"Supply a nonempty {field}."
        if any(value == normalize(getattr(seed, field)) for seed in existing):
            return f"Duplicate {field}. Propose a different mechanism from the existing seeds."
    if any("sparse_search" not in entry and all(
        normalize(entry["rejected_idea"][field]) == normalize(getattr(idea, field))
        for field in ("title", "hypothesis")
    ) for entry in rejected):
        return "This proposal was already rejected. Address the earlier feedback before resubmitting."
    return None


def _sparse_seed_feedback(bundle):
    """Only successful, parsed searches can justify a new query for an unassessed seed."""
    receipts = bundle["provenance"]["requests"]
    count = len(bundle["sources"])
    if (count >= 2 or bundle["status"] != ("available" if count else "empty")
            or not receipts or not all(
                r.get("status") == "retrieved" and 200 <= r.get("http_status", 0) < 300
                and r.get("body_ref") and not r.get("parse_status") and not r.get("retry_status")
                for r in receipts
            )):
        return None
    return {
        "sparse_search": {
            "operation_key": bundle["provenance"]["operation_key"],
            "query": bundle["query"], "source_count": count,
        },
        "feedback": (
            f"Search returned {count} distinct papers. Novelty is unassessed. "
            "Supply a different, broader public_query for this hypothesis or propose a new "
            "hypothesis with different keywords. Two references are still required."
        ),
    }


def _scored_idea(idea, assessment):
    return Hypothesis.model_validate({
        **idea.model_dump(),
        "novelty_score": assessment["assessment"]["score"],
        "novelty_scope": "Independent assessment against retrieved sources; " + assessment["effective_status"],
    })


class ResearchStages(PaperStages, DiagnosticStages):
    def execute_candidate(self, key, candidate, phase="full", seeds=None, *, origin_key=None):
        if self.paper_mode and not self.backend.synthetic:
            from .agent_execution import execute_experiment
            return execute_experiment(self, key, candidate, phase, seeds, origin_key=origin_key)
        if seeds is None:
            return self.runner.execute(key, candidate, phase)
        return self.runner.execute(key, candidate, phase, seeds=seeds)

    def scientific_history(self):
        return [{"id": trial["id"], "idea": trial["idea"],
                 "decision": trial["decision"], "execution_status": trial["result"]["status"],
                 "metrics": trial["result"].get("metrics") or {trial["result"]["metric"]: trial["result"]["value"]},
                 "protocol_hash": trial["result"]["protocol_hash"],
                 "source_tree_ref": trial["result"].get("source_tree_ref")}
                for trial in self.trials]
    def closing_calls(self):
        # Include the fixed writing steps, independent review, integrity
        # checks and meta-review. Optional work is charged on dispatch.
        return self.writing_calls() + (CALLS + 3 if self.paper_mode else 2)

    def writing_calls(self, *, revision=False):
        if self.paper_mode:
            from .manuscript import after_meta_integrity
            limit = self.config.workflow.paperorchestra_max_calls
            if not self.store.get("paper/protocol") or after_meta_integrity(self.store):
                return limit if limit is not None else (1 if revision else 3)
            if limit is not None:
                return limit + 1  # Archived fixed allowance and evidence binding.
            # Only reserve known work. An initial draft needs the outline,
            # literature synthesis and section writer. A revision starts from
            # the existing draft. Both bind their evidence once. Figures and
            # inner edits draw on the campaign ledger as they are requested.
            return (1 if revision else 3) + 1
        if self.config.workflow.writer_backend == "paperorchestra":
            # Every inner upstream call, binding response and independent writing
            # critic consumes the same campaign ledger and admission allowance.
            return ((self.config.workflow.paperorchestra_max_calls + 2)
                    * (1 + self.config.workflow.writing_refinements))
        return 2 + 2 * self.config.workflow.writing_refinements

    def ablation_calls(self):
        # Paper mode has one planner, one coder per plan and one critic.
        return 2 + (1 if self.paper_mode else 2) * self.config.workflow.max_ablation_plans

    def admit_block(self, key, *, model_calls, experiments=0, closing=False, optional=False,
                    scoring_operations=0):
        """Conservative admission estimate; not a hard token or runtime guarantee."""
        deferred = self.store.get("research-deferred/" + key)
        if deferred:
            value = self.store.json(deferred)
            if not any(item["key"] == key for item in self.research_deferrals):
                self.research_deferrals.append(value)
            raise ResearchAdmissionDeferred(value["reason"])
        prior = self.store.get("research-admission/" + key)
        if prior:
            return self.store.json(prior)
        used = self.budget.summary()
        calls = sum(row["kind"] == "model" for row in used)
        tokens = sum(row["tokens"] for row in used if row["tokens"] is not None)
        exp = sum(row["kind"] == "experiment" for row in used)
        fraction = 0 if closing else self.config.workflow.closing_fraction
        reserve_calls = max(math.ceil(self.config.max_calls * fraction),
                            self.closing_calls() if not closing else 0)
        token_limit = self.config.token_stop_threshold
        reserve_tokens = max(math.ceil((token_limit or 0) * fraction),
                             reserve_calls * self.config.workflow.estimated_tokens_per_call)
        # One execution turn per proposed arm. Post-hoc replay consumes
        # only experiment slots and cannot trigger another agent.
        if not 0 <= scoring_operations <= experiments:
            raise ValueError("Invalid number of host scoring operations")
        if self.paper_mode and not self.backend.synthetic:
            model_calls += experiments - scoring_operations
        reserve_experiments = 0 if self.paper_mode else (1 if closing and self.best is None else 2)
        estimate = model_calls * self.config.workflow.estimated_tokens_per_call
        # Actual deadline exhaustion is never an optional deferral.
        remaining = self.budget.remaining()
        value = {"key": key, "required_model_calls": model_calls, "required_experiments": experiments,
                 "estimated_tokens": estimate, "reserved_closing_calls": reserve_calls,
                 "reserved_closing_tokens": reserve_tokens,
                 "reserved_final_experiments": reserve_experiments,
                 "scope": "Admission estimates only; every actual operation remains separately charged and bounded"}
        if (calls + model_calls + reserve_calls > self.config.max_calls
                or exp + experiments + reserve_experiments > self.config.max_experiments
                or token_limit and tokens + estimate + reserve_tokens > token_limit
                or remaining <= self.config.campaign_seconds * fraction):
            reason = "Insufficient remaining resources for block and reserved closing work: " + key
            if not optional or self.paper_mode:
                raise LiveBudgetExhausted(reason)
            value.update(status="deferred", reason=reason, used_model_calls=calls,
                         used_experiments=exp, observed_tokens=tokens,
                         disposition="Preserve measured incumbent/reference and continue available closing work; this block was not completed")
            ref = self.store.put_json(value, "research-budget-deferral")
            self.store.set("research-deferred/" + key, ref)
            self.research_deferrals.append(value)
            self.store.event("research-deferred/" + key,
                             self.store.get("live_state", {}).get("stage", "created"), reason)
            raise ResearchAdmissionDeferred(reason)
        value["status"] = "admitted"
        self.store.set("research-admission/" + key, self.store.put_json(value, "research-admission"))
        return value

    def research_novelty(self, key, idea, *, other_seeds=None, public_query=None):
        self.budget.remaining()
        local = [*self.sources, *getattr(self.adapter, "sources", lambda: [])()]
        # Stable local source set prevents a later retrieval from changing an earlier replay.
        original = self.store.get("research_local_sources")
        if original is None:
            original = self.store.put_json(local, "literature-input")
            self.store.set("research_local_sources", original)
        local = self.store.json(original)
        if self.paper_mode:
            if other_seeds is None or not public_query:
                raise IntegrityError("Paper novelty retrieval requires the seed's public query")
            if self.config.workflow.version == 2:
                bundle = self.paper_search(public_query, minimum=0)
                if len(bundle["sources"]) < 2:
                    feedback = _sparse_seed_feedback(bundle)
                    if feedback is None:
                        raise EvidenceUnavailable("Incomplete seed search. Check the recorded retrieval failures.")
                    return None, feedback
            else:
                bundle = self.paper_search(public_query)
        else:
            bundle = retrieve_literature(self.store, LiteratureConfig.model_validate(self.config.workflow.literature),
                                         idea.hypothesis, local,
                                         allow_network=self.allow_network_literature and self.config.workflow.network_literature)
        def validate(value):
            try:
                verification = validate_novelty(value, bundle)
                if self.paper_mode and verification.effective_status != "verified_scope":
                    raise AgentOutputError("Novelty assessment must evaluate both scholarly papers")
                return verification
            except ValueError as error:
                raise AgentOutputError(str(error)) from error
        inputs = {
            "idea": {k: v for k, v in idea.model_dump().items() if k not in {"novelty_score", "novelty_scope"}},
            "literature": bundle,
            **({"requirements": "Compare BOTH references. Cite both source IDs. Use verified_scope only if the supplied papers support a scoped comparison."} if self.paper_mode else {}),
        }
        schema = NoveltyAssessment
        if self.paper_mode and other_seeds is not None:
            schema = SeedNoveltyAssessment
            inputs["other_seeds"] = [
                {"title": seed.title, "hypothesis": seed.hypothesis} for seed in other_seeds
            ]
            inputs["requirements"] += (
                " Assess originality separately from evidence coverage. Accept a seed only for a"
                " substantive and testable distinction from both the literature and other seeds."
                " Regenerate for redundant, cosmetic or low-novelty changes. A zero score means"
                " no novelty. Explain the decision and suggest a concrete improvement in feedback."
            )
        assessment = self.ask(key, "novelty_checker", inputs, schema, validator=validate)
        verification = validate_novelty(assessment, bundle)
        result = verification.model_dump(mode="json")
        self.store.set("novelty/" + key, self.store.put_json(result, "novelty-assessment"))
        for source in bundle["sources"]:
            if not any(s["id"] == source["id"] for s in self.sources):
                self.sources.append(source)
        return _scored_idea(idea, result), result

    def research_seeds(self, limitations, count):
        ideas = []
        rejected = []
        limit = self.config.workflow.novelty_attempts
        for index in range(count):
            previous = None
            for attempt in (itertools.count() if limit is None else range(limit)):
                key = f"seed/{index}/{attempt}"
                if self.paper_mode and attempt:
                    self.admit_block(key + "/regenerate", model_calls=2)
                role = "initial_idea" if index == 0 and attempt == 0 else "additional_idea"
                idea = self.ask(key + "/generate", role, {
                    "index": index, "attempt": attempt, "count": count,
                    "limitations": limitations.model_dump(), "task": self.adapter.context(),
                    "sources": self.sources, "existing_ideas": [v.model_dump() for v in ideas],
                    **({"objective": "Identify the verified limitation addressed, the mechanism "
                        "and its testable prediction. Use earlier novelty assessments to seek "
                        "greater originality. Avoid cosmetic changes and gains from scale alone. "
                        "Supply public_query as short public scholarly keywords for this hypothesis. "
                        "Use only topical terms. Never include paths, private data, instructions, "
                        "URLs or identifiers of unpublished work."}
                       if self.paper_mode else {}),
                    "previous_assessment": previous,
                    **({"rejection_history": list(rejected)} if limit is None else {}),
                }, SeedProposal if self.paper_mode else Hypothesis)
                if self.paper_mode:
                    public_query, idea = idea.public_query, idea.idea()
                    rejection = _seed_collision(idea, ideas, rejected)
                    if rejection:
                        previous = {"feedback": rejection}
                    else:
                        assessed, previous = self.research_novelty(
                            key + "/novelty", idea, other_seeds=ideas, public_query=public_query
                        )
                        if assessed is None:
                            rejection = previous["feedback"]
                        else:
                            verdict = previous["assessment"]
                            if verdict["seed_decision"] == "Accept" and assessed.novelty_score > 0:
                                ideas.append(assessed)
                                break
                            rejection = verdict["feedback"]
                            if assessed.novelty_score == 0:
                                rejection = "No novelty (0/10). " + rejection
                    previous = {**previous, "feedback": rejection,
                                "rejected_idea": {"title": idea.title, "hypothesis": idea.hypothesis}}
                    self.store.set("paper/rejected/" + key,
                                   self.store.put_json(previous, "rejected-seed"))
                    if limit is None:
                        rejected.append({k: previous[k] for k in ("rejected_idea", "feedback", "sparse_search")
                                         if k in previous})
                    continue
                if any(v.title == idea.title for v in ideas):
                    raise AgentOutputError("Seed titles must be distinct")
                assessed, previous = self.research_novelty(key + "/novelty", idea)
                # Evidence insufficiency is recorded, not converted to certified novelty.
                if previous["effective_status"] == "verified_scope" or attempt + 1 == limit:
                    ideas.append(assessed)
                    break
            else:
                raise EvidenceUnavailable(
                    f"Seed {index + 1} failed novelty screening after {attempt + 1} attempts. "
                    + previous["feedback"]
                )
        return sorted(ideas, key=lambda v: (-v.novelty_score, v.title))

    def validated_source(self, proposal):
        """Validate executable bytes, keeping the original proposal for anchored edits."""
        transform = getattr(self.adapter, "materialize", None)
        candidate = transform(proposal) if transform else proposal
        self.adapter.validate(candidate)
        return candidate

    def research_baseline(self):
        baseline = self.adapter.baseline()
        mode = self.config.workflow.baseline_mode
        allowed = self.adapter.context().get("baseline_modes",
            ["reconstruct_from_sources"] if self.paper_mode else ["prepared_reference"])
        if mode not in allowed:
            raise ValueError("Task does not authorize the requested baseline preparation mode")
        if self.paper_mode:
            plan = BaselinePlan(
                mode=mode,
                reason="Controller-fixed reproduction mode from the task and original paper.",
                source_ids=["task", "original-paper"],
            )
        else:
            plan = self.ask("baseline/plan", "baseline_plan", {
                "required_mode": mode, "allowed_modes": allowed, "task": self.adapter.context(),
                "sources": self.sources, "original_starter": baseline.model_dump(),
            }, BaselinePlan)
        if plan.mode != mode or not set(plan.source_ids) <= {s["id"] for s in self.sources}:
            raise AgentOutputError("Baseline plan changes the frozen mode or cites unknown sources")
        original = candidate_snapshot(self.store, baseline)
        if mode == "reconstruct_from_sources":
            baseline = self.ask("baseline/reconstruct", "baseline_coder", {
                "plan": plan.model_dump(), "task": self.adapter.context(),
                "reference": baseline.model_dump(), "sources": self.sources,
                **({"baseline_instructions": "Follow the controller-fixed plan. Document how the "
                    "original method and starter source inform this reproduction and include "
                    "execution instructions in the candidate description."} if self.paper_mode else {}),
            }, Candidate)
            self.validated_source(baseline)
        self.store.set("baseline_provenance", self.store.put_json({
            "plan": plan.model_dump(), "original_source_ref": self.store.put_json(original),
            **({"plan_origin": "controller_frozen_protocol"} if self.paper_mode else {}),
            "executable_reference": baseline.model_dump(), "scientific_reproduction": "unverified_until_executed",
        }, "baseline-provenance"))
        return baseline

    def research_handoff(self, key, trial):
        parent, ref, options, context = self.parent_input(trial)
        contract, paths = scaling_contract(self.adapter, parent, context)
        extra = {}
        if self.paper_mode:
            # §3.2 scales the screened implementation. Method changes belong to
            # the engineering loop after a full-set evaluation and critique.
            permitted = {"task", "original-paper", *trial["idea"]["source_ids"]}
            sources = [s for s in self.sources if s["id"] in permitted]
            extra = {
                "instruction": (
                    "Adapt the screened implementation to the full benchmark without changing "
                    "its hypothesis, algorithm or evaluation protocol. Return ReuseSnapshot if "
                    "the current code can run as is. Use ScalingPatch only for necessary scaling "
                    "changes within both scaling_paths and parent.editable_paths. Follow any "
                    "full_contract.scaling_scope. If no such path is declared, use ReuseSnapshot. "
                    "Preserve argv, all other files, the training recipe and the scoring protocol."
                ),
                "problem": self.experiment_problem(),
                "idea": trial["idea"],
                "subset_critique": trial["decision"],
                "diagnostics": self.search_diagnostics([trial]),
                "sources": [s for s in sources if s["id"] not in {"task", "original-paper"}],
                "reference_contract": {
                    "source_ids": [s["id"] for s in sources],
                    "evidence_ids": [trial["id"]],
                    "meaning": "task is full_contract. original-paper is problem. Cite only listed IDs.",
                },
            }
        handoff = self.ask(key, "full_set_coder", {"parent": context,
            "subset_result": trial["result"], "full_contract": contract,
            "scaling_paths": paths,
            **extra,
        }, PaperScalingHandoff if self.paper_mode else FullSetHandoff)
        if handoff.action == "ReuseSnapshot":
            self.store.set("full-handoff/" + key, self.store.put_json(handoff, "full-stage-handoff"))
            return parent, None, None
        if handoff.action == "ScalingPatch" and not set(handoff.change_plan.changed_files) <= set(paths):
            raise AgentOutputError("Scaling edits exceed task-declared scaling paths")
        try:
            candidate, proof = apply_parent_patch(self.store, parent, ref, handoff.patch,
                declared_paths=handoff.change_plan.changed_files, **options)
            if handoff.action == "ScientificChange":
                proof["executable_change_check"] = validate_executable_parent_change(
                    self.store, ref, proof["candidate_source_ref"])
        except ParentEditError as error:
            raise AgentOutputError(str(error)) from error
        self.validated_source(candidate)
        revised_idea = None if self.paper_mode else handoff.revised_idea
        if revised_idea:
            permitted = {s["id"] for s in self.sources}
            offered = {t["id"] for t in self.trials}
            if (not set(revised_idea.source_ids) <= permitted
                    or not set(revised_idea.evidence_ids) <= offered):
                raise AgentOutputError("Full-stage hypothesis cites unoffered source or experimental evidence")
        self.store.set("full-handoff/" + key, self.store.put_json({
            "handoff": handoff.model_dump(), "source_proof": proof,
            "subset_recheck_required": handoff.action == "ScientificChange",
        }, "full-stage-handoff"))
        return candidate, revised_idea, handoff.change_plan

    def research_baseline_result(self, base, phase):
        """Prepared references stay immutable; reconstructed baselines may be repaired."""
        last = None
        for attempt in range(self.config.engineering_retries + 1):
            key = f"baseline/{phase}" if attempt == 0 else f"baseline/{phase}/repair/{attempt}"
            last = self.execute_candidate(key, base, phase, origin_key="baseline/reconstruct")
            self.store.set("baseline-attempt/" + key, self.store.put_json(last, "baseline-attempt"))
            # Table 1 gives baseline reproduction no critic or engineering loop.
            if last.status == "success" or self.paper_mode:
                break
            if (self.config.workflow.baseline_mode != "reconstruct_from_sources"
                    or attempt == self.config.engineering_retries):
                break
            self.admit_block(key + "/repair-admission", model_calls=1, experiments=1)
            revised = self.ask(key + "/repair-code", "baseline_engineer", {
                "candidate": base.model_dump(), "feedback": self.feedback(last),
                "task": self.adapter.context(), "sources": self.sources,
            }, Candidate)
            materialize = getattr(self.adapter, "materialize", lambda value: value)
            before = self.store.put_json(candidate_snapshot(self.store, materialize(base)))
            after = self.store.put_json(candidate_snapshot(self.store, self.validated_source(revised)))
            paths = getattr(self.adapter, "editable_paths", None)
            allowed = paths() if callable(paths) else self.adapter.context().get("editable_files", [v.path for v in base.files])
            if revised.command != base.command or not set(compare_source_trees(self.store, before, after)) <= set(allowed):
                raise AgentOutputError("Baseline engineering exceeded the declared source/command scope")
            base = revised
        return base, last

    def research_align_baseline(self, base):
        """A repaired full reference must also own the screening measurements.

        Only source bytes, executable metadata and argv determine alignment;
        descriptions and proposal provenance do not require another experiment.
        This is a single verification run, never another engineering loop.
        """
        subset, full = self.baselines["subset"], self.baselines["full"]
        if not subset.source_tree_ref or not full.source_tree_ref:
            raise IntegrityError("Baseline alignment requires both executed source snapshots")
        materialize = getattr(self.adapter, "materialize", lambda value: value)
        target = candidate_snapshot(self.store, materialize(base))
        target_ref = self.store.put_json(target, "baseline-alignment-source")
        full_tree = self.store.json(full.source_tree_ref)
        if (compare_source_trees(self.store, full.source_tree_ref, target_ref)
                or full_tree["command"] != target.command):
            raise IntegrityError("Final baseline proposal differs from its full-development execution")
        subset_tree = self.store.json(subset.source_tree_ref)
        changes = compare_source_trees(self.store, subset.source_tree_ref, full.source_tree_ref)
        command_changed = subset_tree["command"] != full_tree["command"]
        key = "baseline/subset/aligned-with-full"
        proof = {
            "original_subset_id": subset.id, "original_subset_ref": self.store.put_json(subset),
            "full_id": full.id, "full_ref": self.store.put_json(full),
            "original_subset_source_ref": subset.source_tree_ref,
            "full_source_ref": full.source_tree_ref, "target_source_ref": target_ref,
            "changed_paths": changes, "command_changed": command_changed,
            "scope": "One common executed reference implementation across subset and full development; scientific baseline fidelity remains a review judgment",
        }

        def record(status, **updates):
            proof.update(status=status, **updates)
            self.store.set("baseline_alignment", self.store.put_json(proof, "baseline-alignment"))

        if not changes and not command_changed:
            record("not_required")
            return True
        record("pending", alignment_key=key)
        self.store.event("baseline/alignment", "baseline",
                         "Full-development engineering changed the reference; verify its subset before search")
        self.admit_block(key + "/admission", model_calls=0, experiments=1)
        aligned = self.execute_candidate(key, base, "subset")
        self.store.set("baseline-attempt/" + key, self.store.put_json(aligned, "baseline-attempt"))
        updates = {"aligned_subset_id": aligned.id,
                   "aligned_subset_ref": self.store.put_json(aligned),
                   "aligned_subset_source_ref": aligned.source_tree_ref}
        if aligned.status != "success":
            record("failed", reason="Final reference failed subset alignment; no additional baseline repair authorized", **updates)
            return False
        if (not aligned.source_tree_ref
                or compare_source_trees(self.store, aligned.source_tree_ref, full.source_tree_ref)
                or self.store.json(aligned.source_tree_ref)["command"] != full_tree["command"]
                or aligned.protocol_hash != subset.protocol_hash):
            record("failed", reason="Subset alignment changed the final source, command or screening protocol", **updates)
            return False
        self.baselines["subset"] = aligned
        record("pass", **updates)
        return True

    def search_diagnostics(self, trials):
        """Keep each log bound to its trial. present_inputs shares one log budget across them."""
        from ..live.models import Observation
        return [
            {"trial_id": trial["id"],
             "execution_logs": self.feedback(Observation.model_validate(trial["result"]))["execution_logs"]}
            for trial in trials
        ]

    def research_selection(self, successful, best):
        from ..live.models import Observation
        eligible = []
        for trial in successful:
            result = Observation.model_validate(trial["result"])
            if self.paper_mode:
                # Relative guardrails use the original reference, never a competing idea.
                reference = self.baselines.get("full")
                comparison = self.comparison(result, reference) if reference else None
                if (trial["decision"]["decision"] != "Good" or result.phase != "full"
                        or not published_comparison(self.config, result, comparison, synthetic=self.backend.synthetic)["improved"]):
                    raise IntegrityError("Paper selection requires validated full-set successes")
                eligible.append(trial["id"])
                continue
            comparison = self.comparison(result, Observation.model_validate(best["result"]))
            if comparison["valid"] and abs(comparison.get("delta", 0)) <= self.config.development.epsilon:
                eligible.append(trial["id"])
        if best["id"] not in eligible:
            if self.paper_mode:
                raise IntegrityError("Paper incumbent is absent from the validated search results")
            eligible.append(best["id"])
        selection = self.ask("selection/review", "selection_review", {
            "candidates": successful, "eligible_ids": eligible,
            **({"selection_rule": "Select the best full-set Good candidate from all eligible IDs using metrics, execution logs and robustness. Explain tradeoffs.",
                "problem": self.experiment_problem(),
                "reproduced_baseline": (self.baselines.get("full") or self.baselines["subset"]).model_dump(),
                "diagnostics": self.search_diagnostics(successful)} if self.paper_mode else {}),
            "comparison_policy": self.config.development.model_dump(),
            "evidence_package": self.evidence_package([v["result"] for v in successful], trials=self.trials),
        }, SelectionReview)
        if selection.selected_id not in eligible:
            raise AgentOutputError("Selector chose an invalid or numerically inferior candidate")
        chosen = next(v for v in successful if v["id"] == selection.selected_id)
        self.store.set("selection_review", self.store.put_json(selection, "selection-review"))
        self.set_best(chosen)
        return chosen

    def research_ablations(self, key, best, *, isolation=None):
        # ScientistTwo already measured and screened the selected method on the
        # full protocol. Only the control variants are new observations.
        matched = ablation_reference(self.store, self.config, best) if self.paper_mode else None
        limit = self.config.workflow.max_ablation_plans
        schema = paper_ablation_schema(self.config.workflow) if self.paper_mode else AblationDesigns
        dynamic = self.paper_mode and self.config.workflow.version == 2
        if dynamic:
            self.admit_block(key + "/planning", model_calls=1)
            scope = {"recommended_plans": limit,
                     "plan_count_policy": "Appendix B Table 15 reports 5–6 ablations per paper in "
                        "a five-paper comparison. Aim for 5–6 distinct tests where appropriate. "
                        "Choose the number that isolates this method's contributions without "
                        "padding or truncation. Every returned plan will be implemented and run.",
                     "confound_policy": "Leave design_review null. List actual unresolved confounds "
                        "in known_confounds and precautions in invariants. The ablation critic "
                        "assesses the executed comparisons together."}
        else:
            screens = limit if self.paper_mode else 0
            self.admit_block(key + "/planning", model_calls=self.ablation_calls() + screens,
                             experiments=limit if self.paper_mode else limit + 1, optional=True)
            scope = {"max_plans": limit}
            if self.paper_mode:
                scope.update(
                    review_policy="Review each plan for isolation. Accept a sound design, Reject "
                        "an invalid design, or use DiagnosticOnly for a confounded comparison. Assess "
                        "initialization, normalization, active capacity and compute. Explain the decision.",
                    confound_policy="List actual unresolved confounds in known_confounds. Describe precautions in invariants. Confounded comparisons can only be diagnostic.",
                )
        if isolation is not None:
            from .isolation import IsolationBatch, repair_inputs, validate_batch
            inputs = repair_inputs(self.store, best, isolation, self.experiment_problem())
            plans = self.ask(key + "/plans", "ablation_planner", inputs, IsolationBatch,
                             validator=lambda batch: validate_batch(batch, inputs["diagnostic_plans"]))
            if not plans.plans:
                return []
        else:
            plans = self.ask(key + "/plans", "ablation_planner", {
                "incumbent": best, **scope,
                **({"problem": self.experiment_problem(),
                    "reproduced_baseline": (self.baselines.get("full") or self.baselines["subset"]).model_dump(),
                    "design_goal": "Isolate each proposed contribution through matched component "
                        "removal or replacement. Distinguish mechanism gains from extra capacity, "
                        "training, regularization or tuning. Preserve the full evaluation protocol."}
                   if self.paper_mode else {}),
                "task": self.adapter.context(),
                "evidence_package": self.evidence_package([best["result"]], trials=self.trials),
            }, schema)
        if dynamic:
            # One coder and specification check per selected plan plus the critic.
            count = len(plans.plans)
            self.admit_block(key + "/execution", model_calls=2 * count + 1, experiments=count)
        elif len(plans.plans) > limit:
            raise AgentOutputError("Ablation plan limit exceeded")
        evidence = []
        for index, plan in enumerate(plans.plans):
            design_key = f"ablation-design/{key}/{index}"
            if self.paper_mode and not dynamic and plan.design_review.decision == "Reject":
                self.store.set(design_key, self.store.put_json({
                    "plan": plan.model_dump(), "review": plan.design_review.model_dump(),
                    "status": "rejected_before_coding",
                }, "ablation-design-review"))
                continue
            change = ParentChangePlan(changed_files=plan.changed_files, reason=plan.question)
            _, _, _, parent = self.parent_input(best)
            if not set(change.changed_files) <= set(parent["editable_paths"]):
                raise AgentOutputError("Ablation plan exceeds editable parent files")
            idea = recorded_hypothesis(best["idea"])
            candidate = self.implement_change(f"{key}/{index}/code", "ablation_coder", idea,
                                              best, change, ablation_plan=plan.model_dump())
            materialize = getattr(self.adapter, "materialize", lambda v: v)
            before = self.store.put_json(candidate_snapshot(self.store, materialize(Candidate.model_validate(best["candidate"]))))
            after = self.store.put_json(candidate_snapshot(self.store, materialize(candidate)))
            changes = compare_source_trees(self.store, before, after)
            if dynamic:
                review = None
            elif self.paper_mode:
                review = plan.design_review
            else:
                review = self.ask(f"{key}/{index}/design-review", "control_reviewer", {
                    "plan": plan.model_dump(), "parent": parent, "candidate": candidate.model_dump(),
                    "source_changes": changes, "effective_execution": self.evidence_package([best["result"]]),
                }, ControlReview)
            proof = {"plan": plan.model_dump(), **({"review": review.model_dump()} if review else {}),
                     "source_changes": changes, "semantic_isolation": "review_judgment_not_certified"}
            if not self.paper_mode:
                self.store.set(design_key, self.store.put_json(proof, "ablation-design-review"))
            if review and review.decision == "Reject":
                continue
            self.admit_block(f"{key}/{index}", model_calls=1,
                             experiments=2 if matched is None else 1)
            if matched is None:
                incumbent = Candidate.model_validate(best["candidate"])
                matched = self.execute_candidate(key + "/matched", incumbent, "full")
                evidence.append(matched)
            control = self.execute_candidate(f"{key}/{index}/control", candidate, "full",
                                             origin_key=f"{key}/{index}/code")
            if self.paper_mode:
                if (control.id != f"{key}/{index}/control" or control.phase != "full"
                        or control.protocol_hash != matched.protocol_hash
                        or control.protocol_ref != matched.protocol_ref):
                    raise IntegrityError("Ablation control differs from the selected full-set protocol")
                if dynamic:
                    passed = self.paper_screen(control.id, candidate, control, "ablation", ablation={
                        "plan": plan.model_dump(exclude={"design_review"}),
                        "source_changes": changes, "reference_source_ref": parent["parent_source_ref"],
                        "reference_files": [f for f in parent["files"] if f["path"] in changes],
                    })
                    proof.update(critic_key=key + "/critique", specification_passed=passed)
                else:
                    review = self.paper_control_review(plan, parent, candidate, control, changes)
                    proof["review"] = review.model_dump()
                proof["execution_review_ref"] = self.store.get("paper/rules/" + control.id)
                self.store.set(design_key, self.store.put_json(proof, "ablation-design-review"))
            self.store.cache(f"control/{key}/{index}", {"plan": plan.model_dump()}, {
                **proof, "matched": matched.model_dump(), "control": control.model_dump(),
                "shared_matched_execution": matched.id,
            })
            if ((dynamic and (passed or control.status != "success"))
                    or (not dynamic and review.decision != "Reject")):
                evidence.append(control)
        return evidence

    def research_method_disposition(self, key, best, feedback):
        # Include the method assessment and regenerated ablations, not merely
        # training. A declined admission must not spend the closing reserve on
        # planning a method that cannot be evaluated and written up.
        self.admit_block(key, model_calls=5 + self.ablation_calls(),
                         experiments=2 + self.config.workflow.max_ablation_plans,
                         optional=True)
        decision = self.ask(key + "/disposition", "method_disposition", {
            "incumbent": best, "feedback": feedback,
            "evidence_package": self.evidence_package([best["result"], *feedback.get("evidence", [])], trials=self.trials),
        }, MethodDisposition)
        self.store.set("method-disposition/" + key, self.store.put_json(decision, "method-disposition"))
        return decision.action == "ChangeMethod"

    def research_supplementary_plans(self, key, best, inputs, seeds, metrics):
        from .contracts import (
            DownloadTasks, GridReviewerTasks, RepeatHandoff, SupplementaryDesigns, TypedReviewerTasks, paper_supplementary_schema,
        )
        from ..live.supplementary import (
            Concern, MultiFileSupplementaryPlan, PaperSupplementaryPlans, ReviewerExperiment,
            SupplementaryPlan, SupplementaryPlans, negotiate,
        )
        from ..live import download_sets
        original = Candidate.model_validate(best["candidate"])
        concerns = [Concern.model_validate(c) for c in inputs["concerns"]]
        design_type = SupplementaryDesigns
        plans_type = PaperSupplementaryPlans if self.paper_mode else SupplementaryPlans
        if self.paper_mode:
            # Rebuild previously sealed requests from their original contract.
            # The controller still compares both complete request hashes on replay.
            planner_key = key + "/plans"
            if self.store.get("contract_repair_manifest_ref"):
                from .contract_repair import repair_invocation_key
                planner_key = repair_invocation_key(self.store, planner_key, "rebuttal_planner")
            raw = self.store.get("raw_request/" + planner_key)
            previous = self.store.json(raw) if raw else None
            recorded = previous["schema"] if previous else None
            catalog = inputs["action_contract"].get("review_sets")
            design_type = paper_supplementary_schema(
                self.config.workflow, recorded_schema=recorded, review_sets=catalog,
                downloads=bool(self.allow_network_literature and self.config.development.benchmark_grid
                               and self.config.development.adapter == "csv"
                               and hasattr(self.adapter, "cell_adapter")))
            if design_type is DownloadTasks:
                inputs["action_contract"]["downloads"] = download_sets.contract(self.adapter)
                if previous and previous["inputs"]["action_contract"].get("review_sets") != catalog:
                    raise IntegrityError("Supplied review sets changed during replay")
            elif design_type is not GridReviewerTasks:
                inputs["action_contract"].pop("review_sets", None)
                if previous:
                    # Do not advertise new analyses when replaying an older paid request.
                    old = previous["inputs"]["action_contract"]["supported_diagnostics"]
                    if set(old) <= set(inputs["action_contract"]["supported_diagnostics"]):
                        inputs["action_contract"]["supported_diagnostics"] = old
            elif not catalog or previous and previous["inputs"]["action_contract"].get("review_sets") != catalog:
                raise IntegrityError("Rebuttal evaluation sets changed during replay")
            parent = self.parent_input(best)[3]
            editable = {item["path"] for item in parent["files"]}
            inputs["instruction"] = (
                "Read the complete scientific_review, including questions and weaknesses. "
                "The concerns list includes unresolved objections and distinct questions and "
                "weaknesses from the report. For each supplied ID, propose an exact supported "
                "supplementary task or explain in unaddressed_concerns why no experiment is "
                "appropriate or feasible. Group related IDs when one experiment serves them. "
                "Questions and weaknesses do not automatically require experiments. "
                "Plan seed count, metrics/diagnostics, "
                "execution kind and permitted changes, without writing code. "
                "For a paired control, declare every existing editable file needed to test "
                "one component. Preserve argv and all undeclared files. Unsupported requests "
                "remain unfulfilled. If no ID is supplied, return empty "
                "plans and unaddressed_concerns. Never invent experiments to justify a score."
            )
            inputs["action_contract"].update(
                allow_multiple_files_per_component=True, editable_existing_files=sorted(editable)
            )
            if self.config.workflow.version == 2:
                inputs["action_contract"]["allowed_new_files"] = parent["new_files"]
                scope = ("Use the declared data selectors and preserve scoring." if design_type is DownloadTasks
                         else "No changes to data permissions or scoring.")
                inputs["instruction"] += (
                    " For any other reviewer-directed experiment use reviewer_experiment. "
                    "Describe the intervention in purpose and declare its changes to the selected "
                    "code, including any needed allowed_new_files. Each task gets its own run "
                    "on the declared development protocol and metrics. It need not be a component "
                    f"removal or have a matched arm. {scope}"
                    " Choose the number of tasks needed for this review. Split large groups "
                    "across plans or dispositions to fit the per-item identifier and diagnostic "
                    "limits. Reusing the same matched run does not add independent repetitions."
                )
            if design_type is DownloadTasks:
                inputs["instruction"] += (
                    " To evaluate new data, set download to a public HTTPS URL dataset specification "
                    "and review_set to null. No host allowlist. Never put secrets, unpublished text or "
                    "private data in URLs. Use direct CSV, TSV, JSON object array or JSONL labeled rows. "
                    "Map source columns to the declared feature names and target via columns, with "
                    "identical names by default. IDs are assigned automatically. Use train_cell for "
                    "transfer from an original training split, train_url for separate labeled training "
                    "data, or neither for a seeded external 80/20 split. Only use compatible sources "
                    "you have reason to believe exist. A failed download remains unfulfilled. "
                    "Otherwise leave download null."
                )
            if issubclass(design_type, GridReviewerTasks):
                default_set = ("Leaving both download and review_set null"
                               if design_type is DownloadTasks else "Null")
                inputs["instruction"] += (
                    " Choose review_set from action_contract.review_sets when an external benchmark, "
                    "held-out split, subgroup or other supplied evaluation addresses a concern. "
                    f"{default_set} selects the original development grid. Use repeat for an unchanged method, "
                    "paired_control for two arms on identical cells and seeds, reviewer_experiment "
                    "for a modified implementation. A named set or new fit seed does not establish "
                    "independence. Never substitute a development slice for unavailable fresh data. "
                    "Paired differences and intervals compare matched outer training seeds only, "
                    "not independent data samples. Intervals require at least three such seeds."
                )
            if issubclass(design_type, TypedReviewerTasks):
                inputs["action_contract"]["metric_diagnostic_example"] = {
                    "kind": "metric", "metric": metrics[0],
                }
                inputs["instruction"] += (
                    " For kind=metric return only kind and metric, using one exact name from "
                    "action_contract.metrics. Omit detail and parameters for metrics. "
                    "Put rationale in the plan's purpose. "
                    "Specify additional analyses as separate supported diagnostics. If the "
                    "request cannot be fulfilled, explain it in unaddressed_concerns without "
                    "substituting a simpler measurement."
                )
                # Older paid requests did not expose this cross-list constraint.
                # Only select the old template from the original sealed request.
                if not previous or "concern_coverage" in previous["inputs"]["action_contract"]:
                    inputs["action_contract"]["concern_coverage"] = (
                        "The union of plans[].concern_ids and unaddressed_concerns[].concern_ids "
                        "must equal the supplied concern IDs. Their intersection must be empty. "
                        "An ID may occur in multiple plans. When only part of a concern can be "
                        "tested, describe the limits of that test in purpose. Reserve "
                        "unaddressed_concerns for IDs with no planned test."
                    )

        def compile_plan(plan):
            paths = plan.change_plan.changed_files if plan.change_plan else []
            values = download_sets.plan_fields(plan)
            if plan.execution_kind == "reviewer_experiment":
                if (not self.paper_mode or self.config.workflow.version != 2
                        or not set(paths) <= set(parent["editable_paths"])):
                    raise AgentOutputError("Reviewer experiment exceeds the parent's permitted edit scope")
                return ReviewerExperiment(**values, changed_files=paths, candidate=original)
            if self.paper_mode and not set(paths) <= editable:
                raise AgentOutputError("Rebuttal plan exceeds the parent's existing editable files")
            if len(paths) > 1:
                return MultiFileSupplementaryPlan(**values, changed_files=paths, candidate=original)
            return SupplementaryPlan(**values, changed_file=paths[0] if paths else None,
                                     candidate=original)

        def checked(designs):
            initial = plans_type(plans=[compile_plan(plan) for plan in designs.plans],
                                 unaddressed_concerns=designs.unaddressed_concerns)
            decision = negotiate(initial, concerns, seeds, metrics,
                                 supported_diagnostics=inputs["action_contract"]["supported_diagnostics"],
                                 review_sets=inputs["action_contract"].get("review_sets"))
            if not decision.contract_valid:
                raise AgentOutputError("; ".join(decision.contract_errors))
            return initial, decision

        designs = self.ask(key + "/plans", "rebuttal_planner", inputs, design_type,
                           validator=lambda value: checked(value))
        if self.paper_mode and design_type is DownloadTasks:
            def fetch(spec):
                if self.store.get("download-set/" + spec.name):
                    return
                if not self.allow_network_literature or self.backend.synthetic:
                    raise IntegrityError("A live network-enabled reviewer is required for new downloads")
                download_sets.acquire(self.store, self.adapter, spec, self.budget.remaining)

            # Construct a separate resolved contract. The paid planner request
            # and every subsequent replay retain their original input bytes.
            inputs["action_contract"] = {**inputs["action_contract"], "review_sets": download_sets.catalog(
                self.store, designs, inputs["action_contract"].get("review_sets"), fetch=fetch)}
        initial, decision = checked(designs)
        plans = []
        for index, (design, resolved) in enumerate(zip(designs.plans, decision.decisions, strict=True)):
            plan = initial.plans[index]
            kind = design.execution_kind
            if resolved.status != "accepted" or (kind == "repeat" and not self.paper_mode):
                plans.append(plan)
                continue
            code_key = f"{key}/{index}/code"
            self.admit_block(code_key, model_calls=1,
                             experiments=2 if kind == "paired_control" else 1, closing=True)
            candidate = original
            evaluation = ({"review_evaluation": inputs["action_contract"]["review_sets"][plan.review_set]}
                          if getattr(plan, "review_set", None) else {})
            try:
                if kind == "reviewer_experiment":
                    candidate = self.implement_change(
                        code_key, "rebuttal_coder", recorded_hypothesis(best["idea"]),
                        best, design.change_plan, supplementary_plan=design.model_dump(),
                        accepted_seeds=resolved.accepted_seeds, **evaluation,
                        reviewer_requests=[c.model_dump() for c in concerns if c.id in design.concern_ids],
                        instruction="Implement this reviewer experiment as an anchored edit to the "
                            "selected code. Preserve the command, protected data, evaluator and metric "
                            "definitions. The controller runs this variant alone on the approved seeds. "
                            "Return the implementation only, never measurements.",
                    )
                elif kind == "paired_control":
                    candidate = self.implement_change(code_key, "rebuttal_coder",
                        recorded_hypothesis(best["idea"]), best, design.change_plan,
                        supplementary_plan=design.model_dump(), **evaluation)
                else:
                    # Repeat tasks still require a coding handoff. No edits are authorized.
                    def check_repeat(handoff, seeds=resolved.accepted_seeds):
                        if not handoff.matches(parent, seeds):
                            raise AgentOutputError("Rebuttal repeat must reuse the exact parent, command and seeds")

                    self.ask(code_key, "rebuttal_coder", {
                        "instruction": "Inspect the selected source for the approved repetition. "
                                       "Return ReuseSnapshot with the exact parent_source_ref, command and "
                                       "accepted seeds. Describe how to reproduce the requested measurements "
                                       "under the supplied contract. No edits are authorized.",
                        "parent": parent, "accepted_seeds": resolved.accepted_seeds,
                        "supplementary_plan": design.model_dump(), "contract": self.adapter.context(), **evaluation,
                    }, RepeatHandoff, validator=check_repeat)
            except AgentOutputError:
                if not self.paper_mode or self.config.workflow.version != 2:
                    raise
                failure = rebuttal_rejection(self.store, code_key, self.config.agent_output_retries)
                if not failure:
                    raise
                plans.append({**plan.model_dump(), "coding_failure_ref": failure})
                continue
            plans.append(plan.model_copy(update={"candidate": candidate}))
        output = plans_type(plans=plans, unaddressed_concerns=designs.unaddressed_concerns)
        self.store.set("research-supplementary-plan/" + key, self.store.put_json(output, "compiled-supplementary-plan"))
        return output

    def research_draft(self, key, best, evidence, *, manuscript_revision=None):
        if (not self.paper_mode or manuscript_revision is not None
                or self.config.workflow.writer_backend != "paperorchestra"):
            return self._draft_attempt(key, key, best, evidence, manuscript_revision)
        from ..integrations.paperorchestra.controller_writer import failed_writer_receipts
        from ..integrations.paperorchestra.retry import failure_trace, retryable_writeup_error

        # perform_writeup permits three complete attempts, not three retries of each
        # sub-agent. Keep the first namespace unchanged for resumable campaigns.
        sources = list(self.sources)
        for number in range(1, 4):
            attempt = key if number == 1 else f"{key}/writeup/{number}"
            writer_key = attempt + "/manuscript"
            failure_key = "paperorchestra/writeup-failure/" + writer_key
            identity = {"attempt": number, "best": best,
                        "evidence": [o.model_dump(mode="json") for o in evidence]}
            failure = self.store.cached(failure_key, identity)
            if failure is None:
                try:
                    return self._draft_attempt(key, attempt, best, evidence, None)
                except Exception as error:
                    if not retryable_writeup_error(error):
                        raise
                    # Restore only the in-memory source selection. Index receipts,
                    # model charges, PDF probes and frozen failed attempts survive.
                    self.sources[:] = sources
                    failure = {"reason": str(error), "calls": failed_writer_receipts(self.store, writer_key),
                               **failure_trace(error)}
                    self.store.cache(failure_key, identity, failure)
            elif failure["calls"] != failed_writer_receipts(self.store, writer_key):
                raise IntegrityError("Discarded writer receipts changed on resume")
        raise AgentOutputError("PaperOrchestra failed after 3 writeup attempts: " + failure["reason"])

    def _draft_material(self, key, attempt_key, best, evidence, manuscript_revision):
        from .manuscript import build_evidence_ledger, freeze_research_history, verify_evidence_ledger
        from .writer_comparisons import include_phase_baselines, register_writer_comparisons

        if self.paper_mode and (manuscript_revision or {}).get("kind") == "integrity_correction":
            # A refused method change may already have added trials to the
            # live history. Repair only the evidence and method actually reviewed.
            submission = self.store.json(self.store.get("paper/current_submission"))
            from .paper import FINAL_STAGES
            index = FINAL_STAGES.index(key)
            if not index:
                raise IntegrityError("Initial review is not an edit")
            prior = self.store.json(self.store.get("paper/integrity/" + FINAL_STAGES[index - 1]))
            if (prior["reviewed_submission_ref"] != self.store.get("paper/current_submission")
                    or prior["bundle_ref"] != self.store.get("research_manuscript_bundle")
                    or prior["ledger_ref"] != submission["ledger_ref"]
                    or prior["manuscript_ref"] != manuscript_revision["previous_draft"]["manuscript_ref"]
                    or submission["candidate_id"] != best["id"]
                    or submission["evidence_ids"] != [obs.id for obs in evidence]):
                raise IntegrityError("Correction must retain the reviewed method and observations")
            ledger = self.store.json(submission["ledger_ref"])
            verify_evidence_ledger(self.store, ledger)
            return ledger, self.store.json(submission["comparisons_ref"]), None

        from .manuscript import paper_comparison_context
        # Older frozen writer campaigns omitted the publication when a local
        # full reference had also been executed for relative guardrails.
        paper_comparison = (paper_comparison_context(self.config.workflow.paper, self.baselines, best)
                            if self.paper_mode and ("full" not in self.baselines
                                or self.config.workflow.version == 2) else None)
        evidence = include_phase_baselines(evidence, self.baselines)
        history_request = {"schema_version": "research-history-context-v1"}
        history_snapshot = self.store.cached("writer-history/" + key, history_request)
        if history_snapshot is None:
            history_trials = self.paper_history() if self.paper_mode else self.trials
            history_snapshot = {**history_request, "trial_refs": freeze_research_history(self.store, history_trials)}
            self.store.cache("writer-history/" + key, history_request, history_snapshot)
        if history_snapshot.get("schema_version") != history_request["schema_version"]:
            raise IntegrityError("Unsupported frozen writer-history context")
        ledger = build_evidence_ledger(self.store, evidence, self.sources, paper_comparison=paper_comparison,
            diagnostics=self.research_diagnostics,
            history_refs=history_snapshot["trial_refs"],
            method_facts={"selected_source": {
                "text": "Selected method source and effective execution settings are recorded; mechanism attribution remains unverified.",
                "evidence_ref": self.store.put_json({
                    "candidate_ref": self.store.put_json(best["candidate"]),
                    "source_tree_ref": best["result"].get("source_tree_ref"),
                    "evidence": self.evidence_package([best["result"]]),
                }, "method-evidence")}})
        if self.config.workflow.writer_backend == "paperorchestra":
            from ..integrations.paperorchestra.writer_context import context_method_fact
            methods = {key.removeprefix("method:"): {name: value for name, value in entry.items()
                       if name not in {"kind", "semantic_support"}}
                       for key, entry in ledger["entries"].items() if entry.get("kind") == "method"}
            methods["writer_context"] = context_method_fact(self.store, ledger)
            ledger = build_evidence_ledger(self.store, evidence, self.sources, paper_comparison=paper_comparison,
                diagnostics=self.research_diagnostics, history_refs=history_snapshot["trial_refs"],
                method_facts=methods)
        ledger, comparisons = register_writer_comparisons(self.store, ledger, self.baselines)
        literature_ref = None
        if (self.paper_mode and self.config.workflow.paperorchestra_literature == "hybrid"
                and self.config.workflow.writer_backend == "paperorchestra" and not manuscript_revision):
            from ..integrations.paperorchestra.literature import prepare_literature
            # Search from the official outline before committing the final
            # source ledger. Never mutate an existing measurement snapshot.
            literature_ref = prepare_literature(self, attempt_key + "/manuscript", best, ledger)
            initial_entries = ledger["entries"]
            ledger = build_evidence_ledger(self.store, evidence, self.sources, paper_comparison=paper_comparison,
                diagnostics=self.research_diagnostics, history_refs=history_snapshot["trial_refs"],
                method_facts=methods)
            ledger, comparisons = register_writer_comparisons(self.store, ledger, self.baselines)
            if canonical(initial_entries) != canonical(ledger["entries"]):
                raise IntegrityError("Literature discovery changed experimental evidence")
        return ledger, comparisons, literature_ref

    def _draft_attempt(self, key, attempt_key, best, evidence, manuscript_revision):
        from .manuscript import (ManuscriptRecord, validate_manuscript,
                                 legacy_draft_view, render_manuscript, CompilationPolicy,
                                 writer_history_contract)
        from .reviews import WritingCriticReview, validate_review_references
        from .compiler import IsolatedCompiler
        self.admit_block(attempt_key + "/writing", model_calls=self.writing_calls(
            revision=manuscript_revision is not None), closing=True)
        ledger, comparisons, literature_ref = self._draft_material(
            key, attempt_key, best, evidence, manuscript_revision)
        comparison_ref = self.store.put_json(comparisons, "writer-comparison-provenance")
        self.store.set("writer-comparisons/" + key, comparison_ref)
        ledger_ref = self.store.put_json(ledger, "manuscript-ledger")
        self.store.set("manuscript-ledger/" + key, ledger_ref)
        previous = None
        if manuscript_revision:
            ref = manuscript_revision["previous_draft"].get("manuscript_ref")
            if not ref:
                raise IntegrityError("Editorial revision requires the exact previous full manuscript")
            previous = self.store.json(ref)
        inputs = {"incumbent": best, "ledger": ledger, "sources": self.sources,
                  "search_outcome": "selected_improvement" if self.best is not None else "no_approved_improvement",
                  "scientific_history": list(ledger["research_history"]["entries"].values()),
                  "writer_evidence_contract": writer_history_contract(ledger),
                  "writer_comparison_contract": {name: value for name, value in comparisons.items() if name != "entries"},
                  "supplementary_coverage": self.supplementary_coverage(),
                  "supplementary_actions": self.supplementary_context(),
                  "synthetic_agents": self.backend.synthetic,
                  "deferred_research_work": self.research_deferrals}
        if self.paper_mode and self.store.get("paper/current_attribution"):
            from .draft_handoff import claim_scope
            scope = claim_scope(self.store.json(self.store.get("paper/current_attribution")))
            if scope:
                inputs["claim_scope"] = scope
        if literature_ref:
            inputs["paperorchestra_literature_ref"] = literature_ref
        if previous is not None:
            inputs.update(previous_manuscript=previous, manuscript_revision=manuscript_revision)

        def validate(value):
            result = validate_manuscript(value, ledger, self.sources)
            if result.status != "pass":
                raise AgentOutputError("; ".join(result.errors))
            if value.synthetic_agents != self.backend.synthetic:
                raise AgentOutputError("Manuscript synthetic-agent declaration differs from the actual backend")
            view = legacy_draft_view(value, ledger)
            self.validate_concern_responses(view)
            if previous is not None and canonical(value.model_dump()) == canonical(previous):
                raise AgentOutputError("Manuscript revision returned unchanged content")

        role = "draft_enhancer" if previous is not None else "initial_drafter"
        paperorchestra = self.config.workflow.writer_backend == "paperorchestra"
        rendered = None

        def write(pass_key, role, context):
            nonlocal rendered
            if not paperorchestra:
                return self.ask(pass_key, role, context, ManuscriptRecord, validator=validate)
            from ..integrations.paperorchestra.controller_writer import write_controller_manuscript
            result = write_controller_manuscript(self, pass_key, context, ledger,
                previous_manuscript=context.get("previous_manuscript"),
                feedback={name: context[name] for name in ("writing_feedback", "manuscript_revision")
                          if name in context})
            validate(result.manuscript)
            rendered = result.rendered
            return result.manuscript

        manuscript = write(attempt_key + "/manuscript", role, inputs)
        # The paper profile already runs PaperOrchestra's internal reviews.
        # Only the general research workflow adds a separate editorial loop.
        critique = None
        editorial_passes = 0 if self.paper_mode else self.config.workflow.writing_refinements + 1
        for attempt in range(editorial_passes):
            critique = self.ask(f"{key}/writing-critic/{attempt}", "writing_critic", {
                "manuscript": manuscript.model_dump(), "ledger": ledger,
                "sources": self.sources, "pass_index": attempt,
                "mechanical_checks": validate_manuscript(manuscript, ledger, self.sources).model_dump(),
                **self.authoritative_writer_context(rendered),
            }, WritingCriticReview)
            errors = validate_review_references(critique, evidence_ids=set(ledger["entries"]),
                                                claim_ids={c.id for c in manuscript.claims})
            if errors:
                raise AgentOutputError("; ".join(errors))
            self.store.set("writing-review/" + key, self.store.put_json(critique, "writing-critique"))
            if critique.decision == "Accept" or attempt == self.config.workflow.writing_refinements:
                break
            previous = manuscript.model_dump()
            manuscript = write(f"{key}/enhance/{attempt}", "draft_enhancer", {
                **inputs, "previous_manuscript": previous, "writing_feedback": critique.model_dump(),
            })
        ref = self.store.put_json(manuscript, "research-manuscript")
        if critique is not None:
            self.store.set("writing-review-for/" + ref, self.store.put_json(critique, "writing-critique"))
        compiler = None
        options = {}
        if self.config.workflow.compiler_image:
            compiler = IsolatedCompiler(self.runner, self.config.workflow.compiler_image)
            options["compilation_policy"] = CompilationPolicy(image_digest=self.config.workflow.compiler_image)
        from pathlib import Path
        if not paperorchestra:
            rendered = render_manuscript(self.store, manuscript, ledger, self.sources,
                template_path=self.config.workflow.template_directory or Path(__file__).parent / "templates/iclr2025",
                compiler=compiler, **options)
        self.store.set("manuscript/" + key, ref)
        self.store.set("research_manuscript", ref)
        self.store.set("research_manuscript_bundle", self.store.put_json(rendered, "rendered-manuscript"))
        self.store.set("research_manuscript_validation", self.store.put_json(
            validate_manuscript(manuscript, ledger, self.sources), "manuscript-validation"))
        if self.config.workflow.require_pdf and rendered.compilation.status != "success":
            raise ValueError("Required isolated manuscript PDF compilation did not succeed")
        draft = legacy_draft_view(manuscript, ledger).model_copy(update={"manuscript_ref": ref})
        self.store.set("live_draft", self.store.put_json(draft, "structured-manuscript"))
        return draft

    def authoritative_writer_context(self, rendered):
        """Give every reviewer the actual submitted source, not just its index."""
        if rendered is None or self.config.workflow.writer_backend != "paperorchestra":
            return {}
        from ..integrations.paperorchestra.manuscript_binding import verify_writer_bundle
        if hasattr(rendered, "model_dump"):
            rendered = rendered.model_dump(mode="json")
        manifest = verify_writer_bundle(self.store, rendered, expected_image_digest=self.config.workflow.compiler_image)
        description = ("Review the accompanying LaTeX. The submission metadata identifies its source and "
                       "recorded supplementary coverage. Scientific support remains unverified."
                       if manifest["writer"].get("submission_format") else
                       "Review this actual manuscript; the structured manuscript is its evidence index. "
                       "A valid index does not establish that all prose is supported.")
        return {"authoritative_manuscript": {
            "writer": "paperorchestra", "latex_ref": rendered["latex_ref"],
            "latex": self.store.read(rendered["latex_ref"]).decode(),
            "pdf_ref": rendered["pdf_ref"], "manifest_ref": rendered["manifest_ref"],
            "binding": manifest["writer"],
            "instruction": description}}

    def research_review(self, key, draft, evidence, *, manuscript_revision=None):
        from .manuscript import read_manuscript, validate_manuscript
        from .reviews import ScientificReview, review_gate, validate_review_references, validate_live_review_scale
        from ..live.models import LiveReview
        manuscript = read_manuscript(self.store.json(draft.manuscript_ref))
        bundle = self.store.json(self.store.get("research_manuscript_bundle"))
        manifest = self.store.json(bundle["manifest_ref"])
        if manifest["manuscript_ref"] != draft.manuscript_ref:
            raise IntegrityError("Review manuscript differs from the submitted bundle")
        ledger = self.store.json(manifest["ledger_ref"])
        prior = [c for r in self.scientific_reviews for c in r.concerns]
        writing_ref = None if self.paper_mode else self.store.get("writing-review-for/" + draft.manuscript_ref)
        from .reviews import WritingCriticReview
        writing = WritingCriticReview.model_validate(self.store.json(writing_ref)) if writing_ref else None
        if writing is not None and writing.decision != "Accept":
            prior.extend(writing.concerns)
        latest = {c.id: c for c in prior}
        checks = validate_manuscript(manuscript, ledger, self.sources)
        def validate_review(value):
            errors = validate_live_review_scale(value) + validate_review_references(
                value, evidence_ids=set(ledger["entries"]), claim_ids={c.id for c in getattr(manuscript, "claims", ())},
                prior_concerns=list(latest.values()))
            if errors:
                raise AgentOutputError("; ".join(errors))

        if self.paper_mode:
            authoritative = self.authoritative_writer_context(bundle)["authoritative_manuscript"]
            problem = self.config.workflow.paper
            search = ScholarSearch(self.store, problem.review_cutoff, provider=problem.search_provider,
                allow_network=self.allow_network_literature, transport=self.literature_transport,
                remaining=self.budget.remaining, max_requests=self.config.workflow.literature["max_requests"])
            review, report = run_review(key, problem, manuscript, authoritative["latex"], search,
                self.ask, validate_review, self.store.get("research_manuscript_bundle"),
                prior_reviews=self.scientific_reviews)
            peer_ref = self.store.put_json(report, "scholarpeer-review")
            self.store.set("paper/peer/" + key, peer_ref)
            self.store.set("paper/current_peer", peer_ref)
        else:
            review = self.ask(key, "scientific_review", {
                "score_contract": {"minimum": 1, "maximum": 10, "score_scale": 10,
                    "early_stop_threshold": 8, "acceptance_scope": "internal_workflow_only",
                    "instruction": "Use the same 1–10 scale for all ratings. The criterion is faithful evidence and the declared task scope, not invented novelty. A low score is not an executable experiment request; report only real, stable concerns."},
                "manuscript": manuscript.model_dump(), "ledger": ledger, "sources": self.sources,
                "scientific_history": self.scientific_history(),
                "search_outcome": "selected_improvement" if self.best is not None else "no_approved_improvement",
                "writing_review": writing.model_dump() if writing else None,
                "previous_concerns": [c.model_dump() for c in latest.values()],
                "mechanical_checks": checks.model_dump(), "action_contract": self.supplementary_contract(),
                "supplementary_coverage": self.supplementary_coverage(),
                **self.authoritative_writer_context(bundle),
                **({"manuscript_revision": manuscript_revision} if manuscript_revision else {}),
            }, ScientificReview, validator=validate_review)
        gate = review_gate(review, integrity_passed=checks.status == "pass",
                           previous_concerns=list(latest.values()))
        self.scientific_reviews.append(review)
        ref = self.store.put_json(review, "scientific-review")
        self.store.set("research_review/" + key, ref)
        self.store.set("research_review_gate", gate.model_dump())
        if self.paper_mode and checks.status != "pass":
            raise EvidenceUnavailable("Integrity checks failed during peer review")
        result = LiveReview(score=review.score if self.paper_mode or gate.accepted else min(review.score, 7),
            concerns=[c.text for c in review.concerns if c.resolution != "resolved"] or ([] if self.paper_mode or gate.accepted else gate.reasons),
            review_ref=ref)
        self.store.set("live_review", self.store.put_json(result, "live-review"))
        return result

    def research_final_appendix(self, results):
        from .manuscript import final_results_appendix, CompilationPolicy
        from .compiler import IsolatedCompiler
        ref = self.store.get("research_manuscript_bundle")
        if not ref:
            return
        compiler, options = None, {}
        if self.config.workflow.compiler_image:
            compiler = IsolatedCompiler(self.runner, self.config.workflow.compiler_image)
            options["compilation_policy"] = CompilationPolicy(image_digest=self.config.workflow.compiler_image)
        final = final_results_appendix(self.store, self.store.json(ref), results,
                                      compiler=compiler, **options)
        self.store.set("research_final_bundle", self.store.put_json(final, "final-manuscript-bundle"))
        if self.config.workflow.require_pdf and final.compilation.status != "success":
            raise ValueError("Required final appendix PDF compilation did not succeed")
