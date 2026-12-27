"""Controller-owned research transitions with replayable, budgeted agent roles."""

from copy import deepcopy
import math
from pathlib import Path
import time

from . import paper_tools
from .writer_models import backend_model
from .browser_search import BrowserPending
from ..backends import BackendError
from ..runner import PrerequisiteError
from ..models import AgentResult, CriticDecision, Refinement
from ..store import IntegrityError, canonical, digest
from ..live.adapters import implementation_identity
from ..live.models import (
    Candidate,
    ControlPlans,
    Draft,
    LimitationAssessment,
    PaperLimitationAssessment,
    LiveMetaReview,
    LiveReview,
    Seeds,
)
from ..live.runtime import AmbiguousCall, Budget, LiveBudgetExhausted
from ..live.evaluation import compare_observations, observation_metrics, metric_specs
from ..live.evidence_context import build_evidence_context
from ..live.output_contracts import AgentOutputError, applies, invocation_scope, validate_output
from ..live.parent_edits import (
    MethodChange, ParentChangePlan, ParentPatch, ParentEditError, parent_context, apply_parent_patch,
    validate_executable_parent_change,
)
from ..live.supplementary import (
    SupplementaryPlans, SupplementaryExecution, negotiate, normalize_concerns, summarize_coverage,
)
from ..live.source_tree import candidate_snapshot, compare_source_trees
from ..artifacts import load_bundle
from ..live.context import (
    ContextProtocolError,
    input_characters,
    present_inputs,
    validate_presentation,
)
from .scholarpeer.workflow import (
    ROLES as PEER_ROLES, cumulative_coverage, current_review_method, rebuttal_concerns, rebuttal_coverage,
)
from .scholarpeer.prompts import BUNDLE_SHA256
from .contracts import (
    EngineeredCandidate, EngineeredPatch, FullSetEngineering, PaperMethodChange,
    ResultComparison, engineered_idea,
)
from .stages import ResearchAdmissionDeferred, ResearchStages, ROLE_INSTRUCTIONS, proposal_identity
from .paper import (PAPER_PROMPTS, EvidenceUnavailable, MetaVerdict, UnsupportedContribution,
                    published_comparison)


# Table 1 uses different references and promotion decisions in §3.2. Keep
# these roles distinct even when a shared output type is sufficient.
SEARCH_CRITICS = {"subset": "subset_critic", "full": "full_set_critic"}
SEARCH_ENGINEERS = {"subset": "subset_engineer", "full": "full_set_engineer"}
_SEARCH_VERDICT = (
    " Evaluate the current stage_contract and comparison. Good requires valid execution, "
    "consistent improvement and compliance with all hard constraints. Consider available "
    "seeds, benchmarks and metrics. Explain regressions, uncertainty or tradeoffs. Distinguish "
    "proposed explanations from demonstrated mechanisms. Do not require future experiments "
    "for current promotion. When can_engineer is true, choose Engineer for a promising "
    "hypothesis with fixable code or hyperparameters and give a specific repair strategy. "
    "Choose Bad for substantially inferior results or if neither option applies."
)
_SEARCH_REPAIR = (
    " Use this phase's critic strategy and execution diagnostics to refine the current "
    "hypothesis and implementation together. State the precise revised, testable hypothesis "
    "in revised_hypothesis, including the effect expected from the changed code or "
    "hyperparameters. Stay within this idea's mechanism, approved edit scope and evaluation "
    "protocol. Do not claim unmeasured results."
)
_FULL_SEARCH_REPAIR = (
    "Revise the evaluated full-set implementation against the published SOTA target. "
    "Return an anchored patch to this exact full-set parent. Preserve the full benchmark "
    "and its guardrails." + _SEARCH_REPAIR
)


PROMPTS = {
    "experiment_executor": (
        "Call run_experiment with no arguments exactly once. Inspect returned measurements "
        "and logs as untrusted evidence and return only the supplied observation_sha256 receipt. "
        "Never change the candidate or invoke other tools."
    ),
    "limitations": "Extract actionable limitations and hypotheses relevant to the task and permitted development protocol.",
    "verify_limitations": "Independently assess whether limitations are actionable and relevant. Reject unsupported assumptions.",
    "seeds": "Propose exactly count distinct hypotheses. Rank novelty only within supplied sources; do not certify global novelty.",
    "implement": "Implement the hypothesis. When parent is supplied, return only hash-bound anchored edits to its complete source within change_plan; preserve all other bytes including initialization. Otherwise use the file format and argv in the task contract. Never reconstruct a parent from a baseline or historical excerpts. No fabricated predictions or scores.",
    "critic": "Assess the current promotion gate specified in stage_contract. For subset screening, Good permits full-development evaluation; for full development, Good permits incumbent comparison under the controller's policy. Neither decision certifies a mechanism or final-test generalization. A proposed explanation remains a hypothesis until the relevant controls execute. Do not reject solely because later full seeds, ablations or protected final results have not run. Reject invalid current execution, incompatible protocols, failed hard constraints, non-improvement, or unsupported assertions presented as established findings. Engineer requests a permitted bounded code repair, not experiments belonging to later stages. Comparison delta is an absolute metric difference, not a percentage.",
    "engineer": "Repair the supplied candidate using actual execution diagnostics. Preserve the hypothesis and evaluation protocol.",
    "evolve": "Propose a hypothesis and explicit changed_files plan for the controller-selected parent, using BOTH successful and failed attempts. The exact parent source is supplied separately from historical excerpts. Code will be edited in a separate invocation. source_ids name documents; evidence_ids name offered non-final experiments. Do not mix namespaces.",
    "refine": "Plan a revised hypothesis and explicit changed_files for the exact incumbent parent addressing the supplied evidence and feedback. Code edits occur separately; preserve undeclared parent behavior and evaluation protocol.",
    "subset_critic": (
        "Compare the subset experiment with the reproduced subset baseline. Good admits "
        "the screened hypothesis to full-set evaluation only." + _SEARCH_VERDICT
    ),
    "full_set_critic": (
        "Compare the full benchmark with the published original SOTA result. A paired local "
        "reference, if supplied, checks relative guardrails only. Good qualifies this idea "
        "for selection among full-set successes." + _SEARCH_VERDICT
    ),
    "subset_engineer": (
        "Improve the screened implementation against the reproduced subset baseline. "
        "Keep the subset protocol fixed for the next subset trial." + _SEARCH_REPAIR
    ),
    "full_set_engineer": (
        "Address the ablation or meta-review critique by revising the incumbent hypothesis and "
        "its implementation together. Submit a testable idea, a change_plan declaring exactly "
        "the edited files, and a hash-bound patch against the supplied parent source. "
        "Preserve the full-set protocol and undeclared source. Cite only offered references. "
        "Execute the approved revision through the experiment tool in the execution turn. Do not invent results."
    ),
    "result_comparison": (
        "Compare the executed full-set revision with the incumbent on all measured metrics, "
        "the requested change and methodological validity. Good requires strict improvement "
        "and all applicable guardrails. Otherwise choose Bad and explain why the incumbent "
        "should be retained. This comparison concludes the revision."
    ),
    "ablations": "Plan one to three component removal/control experiments. Each may change exactly one existing source file, named changed_file; all other files and argv must be byte-identical. State what it isolates. These are file-scoped controls; do not claim semantic isolation is certified.",
    "ablation_critic": "Use executed controls to assess mechanism attribution and whether a method revision is warranted.",
    "draft": "Produce evidence-grounded claims exactly matching supplied successful observations. When manuscript_revision is supplied, revise its previous_draft to address the explicit meta and reviewer feedback using only existing evidence; change claims, wording or limitations, never code or experimental results. Do not claim new experiments or resolved concerns without support. Address every supplementary concern with its actual execution coverage; unfulfilled or unsupported work cannot be marked executed. Executed does not mean scientifically resolved. Identical content hashes do not imply checkpoint reuse or independent seeds; consult execution receipts and protocol summaries. Free-form empirical prose is not requested.",
    "review": "Review the draft and evidence package, including executed control source, seed/protocol summaries and distinct execution receipts. Identical content hashes alone prove neither checkpoint reuse nor new independent seeds. Score 1-10 and identify concrete concerns. Consult the supplementary action contract; unsupported diagnostics must remain unresolved. This is internal review, not conference acceptance.",
    "rebuttal": "Map every supplied concern ID to a structured supplementary plan or explicit unaddressed disposition. Specify exact seed_count, split, metric/diagnostics and repeat versus paired_control. Purpose is explanation only and cannot request additional actions. Only the advertised contract executes; unsupported work is recorded unfulfilled, never silently substituted. Preserve argv and all files except one declared changed_file; unchanged repeats use null.",
    "meta": "Choose exactly Accept, ReviseManuscript, or ReviseMethod. Use ReviseManuscript for changes to interpretation, wording, evidence presentation or limitations using existing results; it invokes drafting and review only, never implementation or experiments. Use ReviseMethod only for a justified executable method change requiring new experiments. Never request a source comment as a method change. Accept means an internal evidence-scoped review, not publication acceptance. Respect the supplied revision limits; if a required revision remains unresolved, state it rather than falsely accepting. Consider full search history, rejected and failed attempts, supplementary coverage and unresolved concerns. Content hashes are not execution evidence; use the evidence package.",
}
PROMPTS.update(ROLE_INSTRUCTIONS)
PROMPTS.update(PAPER_PROMPTS)
PROMPTS.update(PEER_ROLES)

TERMINAL_BLOCKS = {"invalid_agent_output", "manuscript_revision_limit", "baseline_alignment_failed"}

ALLOWED = {
    "created": {"limitations"},
    "limitations": {"baseline", "complete"},
    "baseline": {"search", "complete"},
    "search": {"ablation", "draft", "freeze", "complete"},
    "ablation": {"draft", "ablation", "freeze", "complete"},
    "draft": {"review", "complete"},
    "review": {"draft", "meta", "complete"},
    "meta": {"draft", "ablation", "freeze", "complete"},
    "freeze": {"final", "complete"},
    "final": {"complete"},
    "complete": set(),
}


class ResearchController(ResearchStages):
    def __init__(self, store, config, adapter, backend, runner, *, budget=None,
                 allow_network_literature=False, literature_transport=None):
        self.store, self.config, self.adapter = store, config, adapter
        self.backend, self.runner = backend, runner
        self.paper_attempts = (getattr(getattr(backend, "executor", None), "paper_attempts", None)
                               if not backend.synthetic else None)
        self.budget = budget or Budget(store, config)
        self.research_enabled = config.engine_version == "research-v2"
        self.allow_network_literature = allow_network_literature
        self.literature_transport = literature_transport
        if backend.synthetic and config.workflow.network_literature and not (self.paper_mode and literature_transport):
            raise ValueError("Scripted/offline campaigns cannot enable live literature access")
        self.trials, self.baselines, self.best = [], {}, None
        self.supplementary_records = {}
        self.manuscript_revisions_used = 0
        self.scientific_reviews = []
        self.research_diagnostics = []
        self.research_deferrals = []
        if self.store.get("live_state", {}).get("status") in {"complete", "blocked"}:
            self.restore_review_state()
        self.sources = [
            {"id": "task", "title": config.native.task_id, "text": self._task_source_text()},
            *[s.model_dump() for s in config.sources],
        ]
        if self.paper_mode:
            # A custom task context need not describe the publication or metric.
            # Expose its frozen target alongside the text, without review material.
            problem = self.experiment_problem()
            self.sources.append({"id": "original-paper", "text": problem.pop("problem"), **problem})
        self._initial_sources = deepcopy(self.sources)

    def _task_source_text(self):
        context = self.adapter.context()
        if self.store.get("contract_repair_manifest_ref"):
            from .contract_repair import recorded_task_source_text
            return recorded_task_source_text(self.store, context)
        return str(context)

    def transition(self, key, stage, reason):
        if self.store.db.execute("SELECT 1 FROM events WHERE key=?", ("live/" + key,)).fetchone():
            return
        state = self.store.get("live_state", {"stage": "created"})
        if stage not in ALLOWED[state["stage"]]:
            raise IntegrityError(f"Illegal live transition: {state['stage']} -> {stage}")
        self._running(state, key, stage, reason)

    def resumed_dispatch(self, operation):
        """Replaying a stage or reserving a call alone does not resume work."""
        state = self.store.get("live_state", {})
        if (state.get("status") not in {"blocked", "interrupted"}
                or state.get("outcome") in TERMINAL_BLOCKS
                or self.store.get("live_frozen") or self.store.get("live_final") or self.store.get("paper/result")):
            return
        self._running(state, "resumed/" + operation, state["stage"], "Resumed local model dispatch")

    def _running(self, state, key, stage, reason):
        event_reason = reason
        if state.get("status") in {"blocked", "interrupted"}:
            # Keep the exact prior stop without echoing private error text in events.
            prior = self.store.put_json(state, "prior-live-state")
            event_reason += f" (previous {state['status']} state in {prior})"
            state.pop("outcome", None)
        state.update(stage=stage, status="running", reason=reason)
        with self.store.db:
            self.store.db.execute(
                "INSERT INTO events VALUES(?,?,?,?)", ("live/" + key, time.time(), stage, event_reason)
            )
            self.store.db.execute(
                "INSERT OR REPLACE INTO metadata VALUES('live_state',?)",
                (canonical(state).decode(),),
            )

    def ask(self, key, role, inputs, schema, *, validator=None):
        """Keep paid completion evidence separate from accepted output contracts.

        Every cached or newly completed response is revalidated. A correction
        has its own deterministic operation key, so an interrupted or resumed
        invocation cannot reset its allowance or repeat a possibly paid call.
        """
        if self.store.get("contract_repair_manifest_ref"):
            from .contract_repair import repair_invocation_key
            key = repair_invocation_key(self.store, key, role)
        if self.store.get("live_frozen") or self.store.get("paper/result"):
            raise IntegrityError("No agent invocation after final candidate freeze or research completion")
        if not applies(schema) and validator is None:
            return self._ask_once(key, role, inputs, schema)
        scope = invocation_scope(self.store, role, inputs, self.sources)
        original_inputs = deepcopy(inputs)
        if role in PEER_ROLES:
            original_inputs["reference_contract"] = {
                "source_ids": [s["id"] for s in inputs.get("search_results", [])],
                "meaning": "Only records in this request are eligible external search evidence.",
            }
        elif role == "scientific_review":
            original_inputs["reference_contract"] = {
                "source_ids": list(scope.source_ids),
                "evidence_ids": sorted(inputs.get("ledger", {}).get("entries", {})),
                "claim_ids": sorted(c["id"] for c in inputs.get("manuscript", {}).get("claims", [])),
                "meaning": "Review evidence IDs name supplied typed ledger entries; claim IDs name manuscript claims. Do not substitute experiment IDs or invent concerns.",
            }
        elif role == "rebuttal_planner":
            original_inputs["reference_contract"] = {
                "concern_ids": sorted(c["id"] for c in inputs.get("concerns", [])),
                "meaning": "Only these actual review concern IDs may be addressed; an empty list does not authorize invented score-related concerns.",
            }
        else:
            original_inputs["reference_contract"] = scope.prompt()
        # §3.2 allows a single repair per Engineer decision. The workspace can
        # restage within that turn. A completed, rejected repair cannot start
        # another turn without a new experiment and critique.
        search_repair = self.paper_mode and schema in {EngineeredCandidate, EngineeredPatch}
        from . import output_recovery as recovery
        corrections = 0 if search_repair else self.config.agent_output_retries
        if type(corrections) is not int or not 0 <= corrections <= recovery.MAX_CORRECTIONS:
            raise IntegrityError("Invalid agent output correction allowance")
        feedback = None
        for correction in range(corrections + 1):
            call_key = recovery.step_key(key, correction)
            current_inputs = deepcopy(original_inputs)
            if correction:
                current_inputs["output_correction"] = feedback
            try:
                parsed = self._ask_once(call_key, role, current_inputs, schema)
            except BackendError:
                if (not self.paper_attempts or correction >= corrections
                        or not recovery.can_advance(self.store, key, correction)):
                    raise
                feedback = recovery.reject(self, call_key, schema)
                if not feedback:
                    raise
                continue
            row = self.store.db.execute(
                "SELECT output_ref FROM calls WHERE key=?", ("live-agent/" + call_key,)
            ).fetchone()
            if row is None:
                raise IntegrityError("Completed agent output has no durable response")
            prior = self.store.get("agent-output/" + call_key)
            maximum = (self.store.json(prior)["maximum_corrections"] if prior else
                       feedback["maximum_corrections"] if correction else corrections)
            recovery.verify_limit(self.store, maximum, corrections, config=self.config)
            if correction and maximum != feedback["maximum_corrections"]:
                raise IntegrityError("Correction proof differs from its request allowance")
            proof = {
                "invocation_key": key, "response_key": call_key,
                "request_ref": self.store.get("request/" + call_key),
                "response_ref": row[0], "reference_contract": original_inputs["reference_contract"],
                "correction": correction, "maximum_corrections": maximum,
                "scope": "Reference/seed contracts and declared action/source constraints; not scientific sufficiency or semantic method-code equivalence",
            }
            try:
                if applies(schema):
                    validate_output(parsed, scope)
                if search_repair and not paper_tools.revises_hypothesis(
                    inputs, parsed.revised_hypothesis
                ):
                    raise AgentOutputError("Revise the hypothesis alongside the repaired code")
                if validator is not None:
                    validator(parsed)
            except AgentOutputError as error:
                proof.update(status="rejected", error=str(error))
                recovery.commit_proof(self.store, call_key, proof, prior)
                self.store.event("agent-output/" + call_key + "/rejected",
                                 self.store.get("live_state", {"stage": "created"})["stage"], str(error))
                if (correction == corrections or (self.paper_attempts
                        and not recovery.can_advance(self.store, key, correction))):
                    raise AgentOutputError(f"{role}: {error}; output-correction allowance exhausted") from error
                feedback = recovery.semantic_feedback(
                    self.store, key, proof, parsed.model_dump(mode="json"), corrections
                )
            else:
                proof["status"] = "accepted"
                recovery.commit_proof(self.store, call_key, proof, prior)
                return parsed
        raise AssertionError("Output correction loop must return or raise")

    def _ask_once(self, key, role, inputs, schema):
        # Final scores are never input to a role, including after resume.
        if self.store.get("live_frozen") or self.store.get("paper/result"):
            raise IntegrityError("No agent invocation after final candidate freeze or research completion")
        if role == "paperorchestra_model" and getattr(self.config.workflow, "version", 1) == 2:
            # Do not re-inject the controller's authoring instructions after projection.
            raw_inputs = dict(inputs)
        else:
            raw_inputs = {"instruction": PROMPTS[role], **inputs}
        if self.paper_mode and role in {
            "implement", "result_comparison", "ablation_coder",
            *SEARCH_CRITICS.values(), *SEARCH_ENGINEERS.values(),
        }:
            raw_inputs["problem"] = self.experiment_problem()
            # §3.4 and §3.6 reuse the full engineer with a different assignment:
            # a new hypothesis and plan against an incumbent, not a search repair.
            if role == "full_set_engineer" and schema is EngineeredPatch:
                raw_inputs["instruction"] = _FULL_SEARCH_REPAIR
        if self.paper_mode and paper_tools.enabled(role, inputs):
            if not self.backend.synthetic and not getattr(self.backend, "paper_harness", False):
                raise BackendError("Live ScientistTwo coding requires the isolated Codex tool harness")
            if role in {"baseline_coder", "baseline_engineer", "implement", "subset_engineer"} and "parent" not in inputs:
                # Snapshot overlays often contain no files at all. Expose the exact
                # editable source, never the private evaluator or held-out inputs.
                proposal = inputs.get("candidate") or inputs.get("baseline") or inputs.get("reference")
                if proposal and proposal.get("base_snapshot_ref"):
                    context = self.parent_input({"id": key, "candidate": proposal})[3]
                    supplied = {item["path"] for item in proposal["files"]}
                    raw_inputs["implementation"] = {
                        "editable_paths": context["editable_paths"], "new_files": context["new_files"],
                        "files": [item for item in context["files"] if "materialized_content" in item
                                  or item["path"] not in supplied],
                    }
        model = backend_model(self.backend, self.config.model, role, raw_inputs)
        raw_request = {
            "role": role,
            "inputs": raw_inputs,
            "schema": schema.model_json_schema(),
            "model": model,
            "prompt_version": "research-v2-complete-workflow" if self.research_enabled else "native-live-v6-typed-manuscript-revisions",
        }
        request_guard = getattr(self.backend, "validate_request_for_storage", None)
        if request_guard is not None:
            request_guard(raw_request)
        raw_ref = self.store.put_json(raw_request, "agent-raw-request")
        if self.store.get("raw_request/" + key) not in (None, raw_ref):
            raise IntegrityError("Checkpoint raw request changed on resume: " + key)
        self.store.set("raw_request/" + key, raw_ref)
        inputs, changes = present_inputs(
            role,
            raw_inputs,
            history_code_chars=self.config.history_code_chars,
            log_tail_chars=self.config.log_tail_chars,
            history_prompt_limit=(self.config.max_prompt_chars
                                  if self.paper_mode and role in {"evolve", "selection_review"} else None),
            archive_candidate=lambda candidate: self.store.put_json(
                candidate, "historical-proposal"
            ),
        )
        request = {**raw_request, "inputs": inputs}
        request_ref = self.store.put_json(request, "agent-request")
        if self.store.get("request/" + key) not in (None, request_ref):
            raise IntegrityError("Checkpoint request changed on resume: " + key)
        self.store.set("request/" + key, request_ref)
        proof = {
            "raw_request_ref": raw_ref,
            "presented_request_ref": request_ref,
            "raw_input_characters": input_characters(raw_inputs),
            "presented_input_characters": input_characters(inputs),
            "max_prompt_chars": self.config.max_prompt_chars,
            "measurement": "Exact canonical JSON input characters; excludes backend envelope "
            "and output schema, and does not estimate tokens",
            "transformations": changes,
        }
        try:
            validate_presentation(
                inputs,
                max_prompt_chars=self.config.max_prompt_chars,
                protected_paths=[
                    getattr(self.config.native, field, None)
                    for field in ("private_dir", "evaluator_dir")
                ],
            )
        except ContextProtocolError as error:
            proof.update(status="blocked", reason=str(error))
            self.store.set("context/" + key, self.store.put_json(proof, "agent-context-proof"))
            self.store.event(
                "context/" + key,
                self.store.get("live_state", {}).get("stage", "created"),
                str(error),
            )
            raise
        proof["status"] = "pass"
        self.store.set("context/" + key, self.store.put_json(proof, "agent-context-proof"))
        cached = self.store.cached("live-agent/" + key, request)
        if writer := getattr(self, "mixed_writer", None):
            from ..integrations.paperorchestra.mixed import routes
            if routes(role, inputs):
                return writer.invoke(self, key, request, schema)
        if cached and not self.paper_attempts:
            result = AgentResult.model_validate(cached)
            if result.model != model or result.synthetic != self.backend.synthetic:
                raise IntegrityError("Cached agent/model provenance mismatch")
            return schema.model_validate(result.payload)
        if (not cached and key.startswith(("limitations/", "verify/", "seed/"))
                and self.paper_mode and self.config.workflow.novelty_attempts is None):
            # Rejections and contract corrections can consume the initial pool
            # estimate. Protect closing work again before each new dispatch.
            self.admit_block("dispatch/" + key, model_calls=1)
        if self.paper_attempts:
            return self.paper_attempts.invoke(self, key, request, schema)
        for attempt in range(self.config.model_retries + 1):
            operation = f"model/{key}/{attempt}"
            prior = self.budget.reserve(operation, "model", request)
            if prior:
                if prior["status"] == "running":
                    raise AmbiguousCall(
                        "Model outcome was not committed; refusing to repeat a possibly billed call: "
                        + operation
                    )
                if prior["status"] == "success":
                    result = AgentResult.model_validate(self.store.json(prior["result_ref"]))
                    if result.model != model or result.synthetic != self.backend.synthetic:
                        raise IntegrityError("Recovered agent/model provenance mismatch")
                    self.store.cache("live-agent/" + key, request, result)
                    return schema.model_validate(result.payload)
                continue
            self.backend.timeout = min(self.config.call_seconds, self.budget.remaining())
            started = time.monotonic()
            try:
                result = self.backend.invoke(role, inputs, schema)
                if result.synthetic != self.backend.synthetic or result.model != model:
                    raise IntegrityError("Agent/model provenance mismatch")
                parsed = schema.model_validate(result.payload)
                tokens = sum(
                    v
                    for k, v in result.usage.items()
                    if k in {"input_tokens", "output_tokens"}
                    and isinstance(v, int)
                    and not isinstance(v, bool)
                    and v >= 0
                )
                # A recovered success must have its tool evidence even if the process
                # stops before the memoized response is written.
                self.store.set(
                    "events/" + operation,
                    self.store.put_json(getattr(self.backend, "events", []), "model-events"),
                )
                self.budget.finish(operation, "success", result, time.monotonic() - started, tokens)
                self.store.cache("live-agent/" + key, request, result)
                return parsed
            except (BackendError, ValueError, OSError) as error:
                # API completions retain usage even if JSON/domain validation
                # failed. Missing usage is explicit and must block dispatch on
                # resume; never silently convert it into a zero-cost retry.
                from ..providers.backend import APIBackendError
                failure = {"error": str(error)}
                failure_tokens = 0
                if isinstance(error, APIBackendError):
                    failure.update(usage_known=error.usage_known, usage=error.usage,
                                   api_call_id=error.call_id, api_receipt_ref=error.receipt_ref)
                    if error.usage_known:
                        failure_tokens = sum(error.usage.get(k, 0) for k in ("input_tokens", "output_tokens"))
                self.budget.finish(
                    operation, "failed", failure, time.monotonic() - started, failure_tokens
                )
                self.store.event(
                    operation + "/failure",
                    self.store.get("live_state", {"stage": "created"})["stage"], str(error)
                )
                if isinstance(error, APIBackendError) and not error.usage_known:
                    raise
        raise BackendError("Model retry limit exhausted: " + key)

    def comparison(self, result, reference):
        # Paper comparisons always follow the frozen direction and guardrails.
        # Adapters calculate the scores. Only pilot protocols own custom gates.
        if self.research_enabled and not self.paper_mode and callable(getattr(self.adapter, "compare", None)):
            return self.adapter.compare(result, reference)
        return compare_observations(self.config.development, result, reference)

    def record(self, key, idea, candidate, result, decision, parents=()):
        trial = {
            "id": key,
            "idea": idea.model_dump(),
            "candidate": candidate.model_dump(),
            "result": result.model_dump(),
            "decision": decision.model_dump(),
            "parents": list(parents),
        }
        saved = self.store.cache("live-trial/" + key, {"key": key}, trial)
        if canonical(saved) != canonical(trial):
            raise IntegrityError("Trial differs from its committed checkpoint: " + key)
        self.trials.append(trial)
        self.store.event("decision/" + key, self.store.get("live_state")["stage"], decision.reason)
        return trial

    def feedback(self, result):
        logs = []
        for ref in result.log_refs:
            receipt = self.store.json(ref)
            logs.append(self.store.read(receipt["log_ref"]).decode(errors="replace"))
        return {"observation": result.model_dump(), "execution_logs": logs}

    def evidence_package(self, observations, *, trials=()):
        value = build_evidence_context(self.store, observations, trials=trials)
        if self.research_enabled:
            from .execution_context import build_execution_context
            value["effective_execution"] = build_execution_context(self.store, observations)
        return value

    def editable_source_paths(self):
        paths = getattr(self.adapter, "editable_paths", None)
        return paths() if callable(paths) else self.adapter.context().get("editable_files")

    def parent_input(self, trial):
        proposal = Candidate.model_validate(trial["candidate"])
        materialize = getattr(self.adapter, "materialize", None)
        tree = candidate_snapshot(self.store, materialize(proposal) if materialize else proposal)
        ref = self.store.put_json(tree, "implementation-parent")
        executed = trial.get("result", {}).get("source_tree_ref")
        if executed:
            prior = self.store.json(executed)
            if prior["bundle_ref"] != tree.bundle_ref or prior["command"] != tree.command:
                raise IntegrityError("Implementation parent differs from executed source")
        options = {"materialize": materialize, "editable_paths": self.editable_source_paths()}
        try:
            context = parent_context(self.store, proposal, ref, **options)
        except ParentEditError as error:
            raise ContextProtocolError(str(error)) from error
        context["trial_id"] = trial["id"]
        return proposal, ref, options, context

    def critic_evidence(self, result, reference, implementation_parent=None):
        observations = [reference, result] if reference is not None else [result]
        extra = {}
        if self.research_enabled and implementation_parent is not None:
            from .parent_comparison import resolve_parent_comparison

            _, source_ref, _, _ = self.parent_input(implementation_parent)
            context, parent_result = resolve_parent_comparison(
                self.store, implementation_parent, source_ref, result, self.comparison
            )
            extra["parent_comparison"] = context
            if parent_result is not None and parent_result.id not in {item.id for item in observations}:
                observations.append(parent_result)
        return {"evidence_package": self.evidence_package(observations, trials=self.trials), **extra}

    def critic_stage_contract(self, result, reference, *, purpose="candidate_search", reference_role="baseline"):
        """Describe the current decision without treating future evidence as measured.

        Protocol seeds come from the frozen observation, alongside the task's
        expected stage seeds. A hypothesis is not converted to a mechanism claim
        by numerical promotion. Actual methodological objections remain valid.
        """
        if result.phase not in {"subset", "full"} or (reference is not None and reference.phase != result.phase):
            raise IntegrityError("Scientific critic requires a matched subset or full-development phase")

        def protocol(observation):
            if observation.protocol_ref is None:
                return {"status": "unverified", "ref": None, "hash": observation.protocol_hash,
                        "phase": observation.phase, "seeds": []}
            record = self.store.json(observation.protocol_ref)
            seeds = record.get("seeds")
            if (digest(canonical(record)) != observation.protocol_hash or record.get("phase") != observation.phase
                    or not isinstance(seeds, list) or not seeds
                    or any(type(seed) is not int or seed < 0 for seed in seeds)
                    or len(set(seeds)) != len(seeds)
                    or observation.status == "success" and len(seeds) != len(observation.values)):
                raise IntegrityError("Critic stage contract differs from the frozen observation protocol")
            return {"status": "recorded", "ref": observation.protocol_ref, "hash": observation.protocol_hash,
                    "phase": observation.phase, "seeds": list(seeds)}

        subset = result.phase == "subset"
        guardrail = {}
        if (self.paper_mode and self.config.workflow.version == 2 and not subset
                and purpose == "candidate_search" and reference is not None):
            # Table 1 compares with the publication. A paired full execution
            # only checks relative constraints and has a separate protocol.
            guardrail["guardrail_reference"] = {
                "observation_id": reference.id, "protocol": protocol(reference),
            }
            reference = None
        if reference is None:
            if not self.paper_mode or subset:
                raise IntegrityError("Missing local critic reference")
            reference_role = "published_full_set"
        deferred = ([{"kind": "full_development", "stage": "full", "seeds": list(self.config.development.seeds)}]
                    if subset else [])
        deferred.extend([
            {"kind": "component_removal_or_matched_control", "stage": "ablation"},
            {"kind": "mechanism_attribution", "stage": "ablation_and_scientific_review"},
        ])
        if not self.paper_mode:
            deferred.append({"kind": "final_test_generalization", "stage": "after_candidate_freeze"})
        grid = getattr(self.config.development, "benchmark_grid", None)
        if self.paper_mode and grid:
            guardrail["benchmark_grid_sha256"] = self.config.workflow.paper.benchmark_grid_sha256
            if subset:
                deferred[0]["kind"] = "full_benchmark"
        return {
            "schema_version": "scientisttwo-critic-stage-v1", "current_phase": result.phase,
            "evaluation_purpose": purpose, "reference_role": reference_role,
            **guardrail,
            "candidate_observation_id": result.id, "reference_observation_id": reference.id if reference else None,
            "candidate_protocol": protocol(result), "reference_protocol": protocol(reference) if reference else {
                "status": "published_only", "source": self.config.workflow.paper.url,
                "table": self.config.workflow.paper.table, "paired": False,
            },
            "declared_stage_seeds": (list(self.adapter.grid.phase_seeds("subset" if subset else "full"))
                                     if self.paper_mode and grid else
                                     list(self.config.development.seeds[:1] if subset else self.config.development.seeds)),
            "promotion": {"when_decision_is": "Good", "authorizes": ("full_benchmark" if self.paper_mode and grid else "full_development") if subset else "incumbent_comparison",
                "meaning": "Promising valid screening result. Execute the complete declared protocol next."
                    if subset else "Valid full-set improvement eligible for incumbent comparison",
                "certifies_mechanism": False, "certifies_final_test_performance": False},
            "required_current_evidence": ["valid_execution_and_trusted_metrics",
                "matched_current_phase_protocol" if reference else "comparability_to_published_task_and_metric",
                *(["matched_guardrail_protocol"] if "guardrail_reference" in guardrail else []),
                "declared_current_stage_seeds", "hard_constraints_and_guardrails", "numerical_improvement",
                "no_unsupported_assertions_presented_as_established_findings"],
            "deferred_evidence": deferred, "missing_deferred_evidence_alone_requires_rejection": False,
            "claim_boundary": "Ideas and proposed causal explanations are hypotheses. Missing later-stage evidence limits claims, not current-stage promotion. Reject a claim presented as established when current evidence contradicts it or cannot support it; do not require a future ablation merely to investigate a hypothesis.",
            "methodology_boundary": "Current execution failures, incomplete current-stage evidence, protocol mismatches, leakage, unsupported reported facts, hard-constraint failures and non-improvement remain grounds for rejection. A comparison against the declared baseline is not automatically a causal control.",
        }

    @staticmethod
    def validate_change_plan(change, parent):
        if isinstance(change, PaperMethodChange) and (
            not proposal_identity(change.idea.hypothesis) or not proposal_identity(change.idea.title)
        ):
            raise AgentOutputError("Supply a nonempty title and hypothesis for the proposed change")
        if not set(change.change_plan.changed_files) <= set(parent["editable_paths"]):
            raise AgentOutputError("Method change plan exceeds the supplied parent's editable files")

    def implement_change(self, key, role, idea, parent_trial, change_plan, **feedback):
        parent, ref, options, context = self.parent_input(parent_trial)
        full_set = self.paper_mode and role == "full_set_engineer" and idea is None
        paper_repair = self.paper_mode and role in SEARCH_ENGINEERS.values() and not full_set
        repair = paper_repair or role == "engineer"
        # A seed has no evolution plan. Its full repair is still an anchored
        # edit of the just-evaluated source, bounded by the task's edit mask.
        seed_repair = paper_repair and change_plan is None

        def apply(response):
            if full_set:
                self.validate_change_plan(response, context)
                if not response.revises(parent_trial["idea"]):
                    raise AgentOutputError("State the revised hypothesis alongside the full-set patch")
                plan, patch = response.change_plan, response.patch
            else:
                plan = change_plan
                patch = response.patch() if paper_repair else response
            try:
                if repair:
                    paths = sorted({edit.path for edit in patch.edits})
                    if seed_repair:
                        if not set(paths) <= set(context["editable_paths"]):
                            raise ParentEditError("Seed repair exceeds the task's editable files")
                        # Record the actual edit set. The independent authority is
                        # parent.editable_paths, not a fabricated evolution plan.
                        plan = ParentChangePlan(
                            changed_files=paths, reason="Full-set seed repair within task scope."
                        )
                    elif not set(paths) <= set(plan.changed_files):
                        raise ParentEditError("Repair exceeds the prior declared file scope")
                else:
                    paths = plan.changed_files
                candidate, proof = apply_parent_patch(self.store, parent, ref, patch,
                                                     declared_paths=paths, **options)
                if full_set or paper_repair or role in {"implement", "ablation_coder", "rebuttal_coder"}:
                    proof["executable_change_check"] = validate_executable_parent_change(
                        self.store, ref, proof["candidate_source_ref"]
                    )
                if seed_repair:
                    self.validate_seed_implementation(candidate)
                return candidate, proof, plan, patch
            except ParentEditError as error:
                raise AgentOutputError(str(error)) from error

        inputs = {"contract": self.adapter.context(), "parent": context, **feedback}
        if full_set:
            schema = FullSetEngineering
        else:
            schema = EngineeredPatch if paper_repair else ParentPatch
            inputs.update(
                idea=idea.model_dump(), change_plan=change_plan.model_dump() if change_plan else None,
                scope_rule=("Repair only files in parent.editable_paths. Preserve the command and frozen base."
                            if seed_repair else "Repair may edit a subset of the planned files"
                            if repair else "Edit exactly the planned files"),
            )
        response = self.ask(key, role, inputs, schema, validator=apply)
        candidate, proof, plan, patch = apply(response)
        accepted = self.store.json(self.store.get("accepted-agent-output/" + key))
        proof.update(parent_trial_id=parent_trial["id"], change_plan=plan.model_dump(),
                     parent_observation_id=parent_trial.get("result", {}).get("id"),
                     response_key=accepted["response_key"], request_ref=accepted["request_ref"],
                     response_ref=accepted["response_ref"],
                     parent_candidate_ref=self.store.put_json(parent, "implementation-parent-candidate"),
                     candidate_ref=self.store.put_json(candidate, "parent-edited-candidate"))
        self.store.cache("parent-edit/" + key, {"parent_ref": ref, "patch": patch.model_dump()}, proof)
        if full_set:
            return candidate, response
        if paper_repair:
            return candidate, engineered_idea(idea, response.revised_hypothesis)
        return candidate

    def validate_seed_implementation(self, candidate, *, repair_of=None):
        """Apply the same materialized change check as evolved paper methods."""
        try:
            before = self.baselines["subset"].source_tree_ref
            after = self.store.put_json(candidate_snapshot(self.store, self.validated_source(candidate)))
            validate_executable_parent_change(self.store, before, after)
            if repair_of and repair_of.source_tree_ref:
                validate_executable_parent_change(self.store, repair_of.source_tree_ref, after)
        except ValueError as error:
            raise AgentOutputError("Implement the seed against the reproduced baseline. " + str(error)) from error

    def evaluate(self, key, idea, parents=(), *, implementation_parent=None, change_plan=None):
        if self.research_enabled:
            # Implement and adapt, plus one rules check and critic per successful phase.
            self.admit_block(key, model_calls=6 if self.paper_mode else 5, experiments=2, optional=True)
        if implementation_parent is not None:
            candidate = self.implement_change(key + "/implement", "implement", idea,
                                               implementation_parent, change_plan)
        else:
            inputs = {"idea": idea.model_dump(), "contract": self.adapter.context()}
            if self.research_enabled and hasattr(self, "baseline_candidate"):
                inputs["baseline"] = self.baseline_candidate.model_dump()
            if self.paper_mode:
                inputs["implementation_goal"] = (
                    "Modify the reproduced baseline to test this hypothesis on the subset. "
                    "Make an executable change and preserve the scoring and data protocol."
                )
            candidate = self.ask(key + "/implement", "implement", inputs, Candidate,
                                 validator=self.validate_seed_implementation if self.paper_mode else None)
        trial = None
        for phase in ("subset", "full"):
            if phase == "full" and self.research_enabled:
                if trial is None:
                    raise IntegrityError("Full-stage handoff requires a committed screened trial")
                if self.paper_mode:
                    # Subset repairs may have consumed the original estimate.
                    self.admit_block(key + "/full-handoff/admission", model_calls=3, experiments=1)
                candidate, revised_idea, handoff_plan = self.research_handoff(key + "/full-handoff", trial)
                if self.paper_mode:
                    # Preserve the source-edit lineage and also record the
                    # accepted subset trial, including any prior engineering.
                    parents = (*parents, trial["id"])
                if self.paper_mode and implementation_parent is not None and handoff_plan is not None:
                    # Both patches were applied to this lineage. The full-set
                    # engineer may repair either, never unrelated editable files.
                    change_plan = ParentChangePlan(
                        changed_files=list(dict.fromkeys(
                            change_plan.changed_files + handoff_plan.changed_files
                        )),
                        reason="Repair the evolved implementation or its approved full-set adaptation.",
                    )
                if revised_idea is not None:
                    if self.paper_mode:
                        raise IntegrityError("Full-set coding must preserve the screened hypothesis")
                    # Only general pilots allow a separate scientific proposal here.
                    idea, _ = self.research_novelty(key + "/full-handoff/novelty", revised_idea)
                    self.admit_block(key + "/full-handoff/rescreen", model_calls=2, experiments=2)
                    recheck = self.execute_candidate(key + "/full-handoff/rescreen", candidate, "subset")
                    comparison = self.comparison(recheck, self.baselines["subset"])
                    critique = self.ask(key + "/full-handoff/rescreen/critic", "critic", {
                        "idea": idea.model_dump(), "candidate": candidate.model_dump(),
                        "comparison": comparison, "evidence": self.feedback(recheck),
                        "evidence_package": self.evidence_package([self.baselines["subset"], recheck], trials=self.trials),
                        "stage_contract": self.critic_stage_contract(recheck, self.baselines["subset"],
                            purpose="full_handoff_rescreen"),
                        "can_engineer": False,
                    }, CriticDecision)
                    if not comparison["improved"]:
                        critique = CriticDecision(decision="Bad", reason="Scientific full-stage change failed renewed screening")
                    trial = self.record(recheck.id, idea, candidate, recheck, critique, (trial["id"],))
                    if critique.decision != "Good":
                        return None
                    parents = (trial["id"],)
            for attempt in range(self.config.engineering_retries + 1):
                step = f"{key}/{phase}/{attempt}"
                if self.research_enabled:
                    self.admit_block(step + "/execution", model_calls=2 if self.paper_mode else 1,
                                     experiments=1)
                origin = (f"{key}/{phase}/{attempt-1}/repair" if attempt else
                          key + ("/implement" if phase == "subset" else "/full-handoff"))
                result = self.execute_candidate(step, candidate, phase, origin_key=origin)
                reference = self.baselines.get(phase)
                comparison = self.comparison(result, reference) if reference is not None else None
                if self.paper_mode:
                    comparison = published_comparison(self.config, result, comparison, synthetic=self.backend.synthetic)
                    if result.status == "success" and not self.paper_screen(step, candidate, result, "search"):
                        rejected = CriticDecision(decision="Bad", reason="Specification violation")
                        self.record(step, idea, candidate, result, rejected, parents)
                        return None
                decision = self.ask(
                    step + "/critic",
                    SEARCH_CRITICS[phase] if self.paper_mode else "critic",
                    {
                        "idea": idea.model_dump(),
                        "candidate": candidate.model_dump(),
                        "evidence": self.feedback(result),
                        **self.critic_evidence(result, reference, implementation_parent),
                        "stage_contract": self.critic_stage_contract(result, reference),
                        **({"reference_policy": "Full-set promotion compares against the published value in comparison. Do not treat a published number as a paired local execution."} if self.paper_mode and phase == "full" else {}),
                        "comparison": comparison,
                        "can_engineer": attempt < self.config.engineering_retries,
                    },
                    CriticDecision,
                )
                if decision.decision == "Good" and not comparison["improved"]:
                    decision = CriticDecision(
                        decision="Bad", reason="Controller veto: invalid or non-improving evidence"
                    )
                elif (self.paper_mode and decision.decision == "Engineer"
                      and attempt == self.config.engineering_retries):
                    decision = CriticDecision(
                        decision="Bad", reason="Engineering budget exhausted. " + decision.reason
                    )
                trial = self.record(step, idea, candidate, result, decision, parents)
                if decision.decision == "Good":
                    break
                if decision.decision != "Engineer" or attempt == self.config.engineering_retries:
                    return None
                if self.paper_mode:
                    # Charge no new repair without room for its execution, rules and critic.
                    self.admit_block(step + "/repair-admission", model_calls=3, experiments=1)
                repair_inputs = {
                    "feedback": self.feedback(result), "critique": decision.model_dump(),
                }
                engineer = SEARCH_ENGINEERS[phase] if self.paper_mode else "engineer"
                if implementation_parent is not None or (self.paper_mode and phase == "full"):
                    repair = self.implement_change(
                        step + "/repair", engineer, idea, trial, change_plan, **repair_inputs
                    )
                    if self.paper_mode:
                        candidate, idea = repair
                    else:
                        candidate = repair
                else:
                    repair = self.ask(step + "/repair", engineer, {
                        "idea": idea.model_dump(), "candidate": candidate.model_dump(),
                        **repair_inputs,
                        "contract": self.adapter.context(),
                    }, EngineeredCandidate if self.paper_mode else Candidate,
                        validator=(lambda reply: self.validate_seed_implementation(
                            reply.candidate(), repair_of=result
                        )) if self.paper_mode else None)
                    if self.paper_mode:
                        candidate = repair.candidate()
                        idea = engineered_idea(idea, repair.revised_hypothesis)
                    else:
                        candidate = repair
                parents = (trial["id"],)
        return trial

    def set_best(self, trial):
        self.best = trial
        self.store.set("live_best", trial)

    def refine(self, key, best, feedback):
        if self.paper_mode:
            # One hypothesis-and-patch submission, a rules check and a result comparison.
            self.admit_block(key + "/planning", model_calls=3, experiments=1)
        if self.research_enabled and not self.paper_mode:
            try:
                if not self.research_method_disposition(key, best, feedback):
                    return best, False
            except ResearchAdmissionDeferred:
                return best, False
        inputs = {
            "incumbent": best,
            "feedback": feedback,
            "sources": self.sources,
            "evidence_package": self.evidence_package(
                [best["result"], *feedback.get("evidence", [])], trials=self.trials
            ),
        }
        if self.paper_mode:
            candidate, revision = self.implement_change(
                key + "/full_set_engineer", "full_set_engineer", idea=None,
                parent_trial=best, change_plan=None, **inputs,
            )
        else:
            _, _, _, parent = self.parent_input(best)
            revision = self.ask(
                key + "/revision", "refine",
                {**inputs, "contract": self.adapter.context(), "parent": parent},
                MethodChange, validator=lambda change: self.validate_change_plan(change, parent),
            )
            if self.research_enabled:
                revised_idea, _ = self.research_novelty(key + "/novelty", revision.idea)
                revision = revision.model_copy(update={"idea": revised_idea})
            candidate = self.implement_change(key + "/implement", "implement", revision.idea,
                                              best, revision.change_plan)
        if self.research_enabled:
            self.admit_block(key + "/execution", model_calls=2 if self.paper_mode else 1,
                             experiments=1)
        result = self.execute_candidate(key, candidate, "full", origin_key=key + "/full_set_engineer")
        from ..live.models import Observation

        incumbent = Observation.model_validate(best["result"])
        comparison = self.comparison(result, incumbent)
        if self.paper_mode:
            if not self.paper_screen(key, candidate, result, "method refinement"):
                self.record(key, revision.idea, candidate, result,
                            CriticDecision(decision="Bad", reason="Invalid or noncompliant refinement"), (best["id"],))
                return best, False
            # Each revision must also satisfy the original full-set guardrails.
            # Otherwise small successive degradations can exceed the total allowance.
            reference = self.baselines.get("full")
            frozen_comparison = published_comparison(
                self.config, result, self.comparison(result, reference) if reference else None,
                synthetic=self.backend.synthetic,
            )
            comparison["baseline_guardrails"] = frozen_comparison
            comparison["improved"] = (comparison["valid"] and frozen_comparison["improved"]
                                      and comparison.get("delta", 0) > 0)
        role = "result_comparison" if self.paper_mode else "critic"
        contract = self.critic_stage_contract(result, incumbent,
            purpose="method_revision", reference_role="incumbent")
        if self.paper_mode:
            contract["promotion"].update(
                authorizes="adopt_revision_and_repeat_ablation",
                meaning="Adopt a strictly superior full-set revision and rerun component ablations",
            )
        decision = self.ask(
            key + "/" + role,
            role,
            {
                "idea": revision.idea.model_dump(),
                "candidate": candidate.model_dump(),
                "evidence": self.feedback(result),
                "evidence_package": self.evidence_package([best["result"], result], trials=self.trials),
                "stage_contract": contract,
                **({"incumbent_idea": best["idea"], "incumbent_result": best["result"],
                    "feedback": {k: v for k, v in feedback.items() if k != "evidence"},
                    "change_plan": revision.change_plan.model_dump()}
                   if self.paper_mode else {}),
                "comparison": comparison,
                "can_engineer": False,
            },
            ResultComparison if self.paper_mode else CriticDecision,
        )
        if decision.decision != "Good" or not comparison["improved"]:
            decision = CriticDecision(
                decision="Bad",
                reason="Revision did not pass comparison and methodology review; incumbent preserved"
                       + (". " + decision.reason if self.paper_mode else ""),
            )
        trial = self.record(key, revision.idea, candidate, result, decision, (best["id"],))
        if decision.decision == "Good":
            self.set_best(trial)
            return trial, True
        return best, False

    def validate_control(self, original, plan, *, allow_repeat):
        transform = getattr(self.adapter, "materialize", lambda candidate: candidate)
        before_tree = candidate_snapshot(self.store, transform(original))
        after_tree = candidate_snapshot(self.store, transform(plan.candidate))
        before = load_bundle(self.store, before_tree.bundle_ref).files
        after = load_bundle(self.store, after_tree.bundle_ref).files
        changes = set(compare_source_trees(self.store, self.store.put_json(before_tree),
                                           self.store.put_json(after_tree)))
        multiple = getattr(plan, "changed_files", None)
        if multiple and not (allow_repeat and self.paper_mode):
            raise AgentOutputError("Multi-file controls require a paper rebuttal")
        declared = set(multiple) if multiple else ({plan.changed_file} if plan.changed_file else set())
        reviewer_task = getattr(plan, "execution_kind", None) == "reviewer_experiment"
        if reviewer_task:
            if not allow_repeat or not self.paper_mode or self.config.workflow.version != 2:
                raise AgentOutputError("Independent reviewer experiments require the current paper profile")
            scope = self.parent_input({"id": "reviewer-parent", "candidate": original.model_dump()})[3]
            if not declared or not declared <= set(scope["editable_paths"]):
                raise AgentOutputError("Reviewer experiment exceeds the permitted development edit scope")
        if ((before.keys() != after.keys() and not (reviewer_task and before.keys() <= after.keys()))
                or changes != declared
                or plan.candidate.command != original.command):
            raise AgentOutputError("Control must change exactly its declared existing files and preserve argv")
        if plan.changed_file is None and not allow_repeat:
            raise AgentOutputError("Component-removal ablations require a declared changed file")
        return {"before_source_ref": self.store.put_json(before_tree),
                "after_source_ref": self.store.put_json(after_tree),
                **({"changed_files": multiple} if multiple else {"changed_file": plan.changed_file}),
                "method_isolation": "unverified",
                "file_isolation": "pass"}

    def fresh_supplementary_seeds(self, key):
        metadata_key = "supplementary-seeds/" + key
        saved = self.store.get(metadata_key)
        if saved is not None:
            return saved
        import json
        previous = [json.loads(row[0]) for row in self.store.db.execute(
            "SELECT value FROM metadata WHERE key LIKE 'supplementary-seeds/%'")]
        highest = max([*self.config.development.seeds, *[seed for row in previous for seed in row]])
        seeds = list(range(highest + 1, highest + 1 + self.config.supplementary_seed_count))
        self.store.set(metadata_key, seeds)
        return seeds

    def supplementary_contract(self, seeds=None):
        kinds = ["repeat", "paired_control"]
        if self.paper_mode and self.config.workflow.version == 2:
            kinds.append("reviewer_experiment")
        return {"version": 1, "max_seed_count": self.config.supplementary_seed_count,
                "fresh_seeds": seeds, "metrics": list(metric_specs(self.config.development)),
                "supported_diagnostics": ["metric"], "evaluation_split": "development",
                "execution_kinds": kinds,
                "purpose_is_executable": False,
                "unsupported_behavior": "Record the exact request as unfulfilled; never run a smaller substitute",
                "repeat_semantics": "One fresh training execution per selected seed. Same incumbent/seed set is shared across plans in this batch, with explicit provenance; it does not add independent replications.",
                **({"supported_diagnostics": self.research_diagnostic_capabilities()} if self.research_enabled else {}),
                "scientific_resolution": "Execution coverage is verified; adequacy for the concern remains a review judgment"}

    def supplementary_coverage(self):
        rows = [item for record in self.supplementary_records.values() for item in record["coverage"]]
        return cumulative_coverage(rows) if self.paper_mode else rows

    def restore_review_state(self):
        """Keep the active method's reviews together. Other methods remain archived."""
        import json
        method = current_review_method(self.store) if self.paper_mode else None
        if self.paper_mode:
            from .reviews import ScholarPeerReview, ScientificReview
            self.scientific_reviews = []
            if method:
                for row in self.store.db.execute(
                    "SELECT value FROM metadata WHERE key GLOB ? ORDER BY key",
                    ("research_review/" + method + "/review/*",),
                ):
                    data = self.store.json(json.loads(row[0]))
                    schema = ScholarPeerReview if "strengths" in data else ScientificReview
                    self.scientific_reviews.append(schema.model_validate(data))
        pattern = "supplementary/*" if not self.paper_mode else f"supplementary/{method}/rebuttal/*"
        self.supplementary_records = {
            row[0].removeprefix("supplementary/"): self.store.json(json.loads(row[1]))
            for row in self.store.db.execute(
                "SELECT key,value FROM metadata WHERE key GLOB ? ORDER BY key", (pattern,)
            )
        }
        if self.research_enabled:
            self.restore_research_diagnostics()

    def supplementary_context(self):
        return [{"key": key, "concerns": record["negotiation"]["concerns"],
                 "decisions": [{**decision, "plan": {k: v for k, v in decision["plan"].items()
                                                      if k != "candidate"}}
                               for decision in record["negotiation"]["decisions"]],
                 "unaddressed_concerns": record["negotiation"]["unaddressed_concerns"],
                 "executions": record["executions"], "coverage": record["coverage"]}
                for key, record in self.supplementary_records.items()]

    def paper_peer_feedback(self, key, draft, review, *, purpose):
        """Bind the complete structured ScholarPeer verdict to its reviewed draft."""
        from .scholarpeer.workflow import _convert, bind_peer_concerns, recorded_review

        peer_ref = self.store.get("paper/peer/" + key)
        if not peer_ref or self.store.get("paper/current_peer") != peer_ref:
            raise IntegrityError(f"Missing current ScholarPeer report for {purpose}")
        report = self.store.json(peer_ref)
        original = recorded_review(report.get("original_review", report["review"]))
        full = bind_peer_concerns(original, self.scientific_reviews[:-1])
        if (report["key"] != key
                or report["bundle_ref"] != self.store.get("research_manuscript_bundle")
                or self.store.json(report["bundle_ref"])["manuscript_ref"] != draft.manuscript_ref
                or not report["calls"] or report["calls"][-1]["output_sha256"] != digest(canonical(original))
                or report["review"] != full.model_dump()
                or self.store.get("research_review/" + key) != review.review_ref
                or _convert(full).model_dump() != self.store.json(review.review_ref)
                or full.score != review.score):
            raise IntegrityError(f"ScholarPeer {purpose} feedback differs from the reviewed draft")
        return {"scholarpeer_ref": peer_ref, "scientific_review": full.model_dump()}

    def supplementary_controls(self, key, best, feedback):
        original = Candidate.model_validate(best["candidate"])
        if self.paper_mode:
            from .scholarpeer.workflow import recorded_review
            concerns = rebuttal_concerns(key, recorded_review(feedback["scientific_review"]))
        elif self.research_enabled and feedback.get("review_ref"):
            from ..live.supplementary import Concern
            review = self.store.json(feedback["review_ref"])
            concerns = [Concern(id=c["id"], review_key=key, text=c["text"])
                        for c in review["concerns"] if c["resolution"] != "resolved"]
        else:
            concerns = normalize_concerns(key, feedback["concerns"])
        seeds = self.fresh_supplementary_seeds(key)
        metrics = list(metric_specs(self.config.development))
        negotiation_options = ({"supported_diagnostics": self.research_diagnostic_capabilities()}
                               if self.research_enabled else {})

        def validate_request(request):
            proposed = negotiate(request, concerns, seeds, metrics, **negotiation_options)
            if not proposed.contract_valid:
                raise AgentOutputError("; ".join(proposed.contract_errors))
            for decision in proposed.decisions:
                if decision.status == "accepted":
                    self.validate_control(original, decision.plan, allow_repeat=True)

        if self.paper_mode and self.config.workflow.version == 2:
            from ..live.benchmark_grid import BenchmarkGrid
            if isinstance(getattr(self.adapter, "grid", None), BenchmarkGrid):
                negotiation_options["review_sets"] = self.adapter.grid.review_catalog()

        inputs = {
            "incumbent": best, "feedback": feedback,
            "concerns": [item.model_dump() for item in concerns],
            "action_contract": self.supplementary_contract(seeds),
            "contract": self.adapter.context(),
            "evidence_package": self.evidence_package([best["result"]], trials=self.trials),
        }
        if self.research_enabled:
            if negotiation_options.get("review_sets"):
                inputs["action_contract"]["review_sets"] = negotiation_options["review_sets"]
            plans = self.research_supplementary_plans(key, best, inputs, seeds, metrics)
            if "downloads" in inputs["action_contract"]:
                negotiation_options["review_sets"] = inputs["action_contract"]["review_sets"]
            negotiation_options["supported_diagnostics"] = inputs["action_contract"]["supported_diagnostics"]
            validate_request(plans)
        else:
            plans = self.ask(key + "/plans", "rebuttal", inputs, SupplementaryPlans, validator=validate_request)
        negotiation = negotiate(plans, concerns, seeds, metrics, **negotiation_options)
        executions, evidence, rejected = [], {}, {}

        def checkpoint():
            coverage = (rebuttal_coverage(self.store, negotiation, executions, rejected)
                        if self.paper_mode else summarize_coverage(
                            negotiation, executions, store=self.store if self.research_enabled else None))
            record = {"negotiation": negotiation.model_dump(mode="json"),
                      "executions": [row.model_dump(mode="json") for row in executions],
                      "coverage": [row.model_dump(mode="json") for row in coverage]}
            if rejected:
                record["screen_rejections"] = dict(rejected)
            self.supplementary_records[key] = record
            self.store.set("supplementary/" + key, self.store.put_json(record, "supplementary-coverage"))

        checkpoint()
        accepted = [(i, d) for i, d in enumerate(negotiation.decisions) if d.status == "accepted"]
        if not accepted:
            # An empty or wholly unsupported request carries no executable work.
            # Preserve concern coverage without reserving resources for fictional
            # experiments or an assumed later six-call rebuttal sequence.
            self.store.set("supplementary-routing/" + key, self.store.put_json({
                "route": "no_accepted_actions", "coverage_ref": self.store.get("supplementary/" + key),
                "new_experiments": False, "execution_admission_required": False,
            }, "supplementary-no-execution"))
            return []
        # Admit the whole block against the count budget before starting any new
        # experiment; normal per-operation time/shared-budget enforcement remains.
        from ..live.review_sets import arm_keys
        operation_keys = {arm for i, d in accepted for arm in arm_keys(key, i, d.plan)}
        pending = sum(not self.store.db.execute("SELECT 1 FROM live_operations WHERE key=?",
                                               ("experiment/" + item,)).fetchone() for item in operation_keys)
        used = self.store.db.execute("SELECT count(*) FROM live_operations WHERE kind='experiment'").fetchone()[0]
        if self.research_enabled:
            scoring_operations = sum(
                (2 if decision.plan.execution_kind == "paired_control" else 1)
                * sum(item.kind in {"classification", "regression_residuals"} for item in decision.plan.diagnostics)
                for _, decision in accepted
            )
            # The paper planner and coders have already run. At most one
            # specification check remains per distinct arm, including shared
            # matched runs. The next manuscript pass has its own admission.
            calls = 6
            if self.paper_mode:
                calls = len(operation_keys) + (6 if self.config.workflow.version == 1 else 0)
            self.admit_block(key + "/execution", model_calls=calls,
                             experiments=pending + scoring_operations, closing=True,
                             scoring_operations=scoring_operations)
        if used + pending > self.config.max_experiments:
            raise LiveBudgetExhausted("Insufficient experiment operations for the exact supplementary block; no substitute dispatched")

        def screen(result, candidate):
            # The same matched run may serve several plans. Check it only once
            # before recording any paired evidence or dispatching diagnostics.
            if (self.paper_mode and result.status == "success"
                    and result.id not in evidence and result.id not in rejected
                    and not self.paper_screen(result.id, candidate, result, "rebuttal")):
                rejected[result.id] = self.store.get("paper/rules/" + result.id)

        try:
            for i, decision in accepted:
                plan = decision.plan
                isolation = self.validate_control(original, plan, allow_repeat=True)
                independent = plan.execution_kind == "reviewer_experiment"
                first_id, *controls = arm_keys(key, i, plan)
                proposal = plan.candidate if independent else original
                first = self.execute_candidate(first_id, proposal, "rebuttal",
                    seeds=decision.accepted_seeds, origin_key=f"{key}/{i}/code")
                screen(first, proposal)
                observed = [first]
                if plan.execution_kind == "paired_control" and first.id not in rejected:
                    result = self.execute_candidate(controls[0], plan.candidate,
                                                 "rebuttal", seeds=decision.accepted_seeds, origin_key=f"{key}/{i}/code")
                    screen(result, plan.candidate)
                    observed.append(result)
                    self.store.cache(f"control/{key}/{i}", {"plan": plan.model_dump()}, {
                        "matched": first.model_dump(), "control": result.model_dump(), **isolation,
                    })
                for result in observed:
                    if result.id not in rejected:
                        evidence[result.id] = result
                complete = all(result.status == "success" and result.id not in rejected
                               for result in observed)
                diagnostics = [diagnostic for diagnostic in plan.diagnostics
                               if complete and all(diagnostic.metric in observation_metrics(self.config.development, result)
                                                   for result in observed)]
                diagnostic_refs = []
                if self.research_enabled and complete:
                    diagnostics, diagnostic_refs = self.research_supplementary_diagnostics(
                        key, plan, first, observed[1] if len(observed) > 1 else None)
                executions.append(SupplementaryExecution(
                    plan_id=plan.id, status="success" if complete else "failed",
                    seeds=decision.accepted_seeds,
                    evaluation_count=sum(len(result.values) for result in observed),
                    completed_diagnostics=diagnostics, observation_ids=[result.id for result in observed],
                    diagnostic_refs=diagnostic_refs,
                ))
                checkpoint()
        finally:
            checkpoint()
        return list(evidence.values())

    def controls(self, key, best, role, feedback=None):
        if role == "rebuttal":
            return self.supplementary_controls(key, best, feedback)
        if self.research_enabled:
            return self.research_ablations(key, best)
        original = Candidate.model_validate(best["candidate"])
        def validate_plans(plans):
            for plan in plans.plans:
                self.validate_control(original, plan, allow_repeat=False)
        plans = self.ask(key + "/plans", role, {
            "incumbent": best, "feedback": feedback, "contract": self.adapter.context(),
            "evidence_package": self.evidence_package([best["result"]], trials=self.trials),
        }, ControlPlans, validator=validate_plans)
        evidence = []
        for i, plan in enumerate(plans.plans):
            isolation = self.validate_control(original, plan, allow_repeat=False)
            matched = self.execute_candidate(f"{key}/{i}/matched", original, "full")
            result = self.execute_candidate(f"{key}/{i}/control", plan.candidate, "full")
            evidence += [matched, result]
            self.store.cache(f"control/{key}/{i}", {"plan": plan.model_dump()}, {
                "matched": matched.model_dump(), "control": result.model_dump(), **isolation,
            })
        return evidence

    def validate_concern_responses(self, draft):
        coverage = {row["concern_id"]: row for row in self.supplementary_coverage()}
        responses = {row.concern_id: row for row in draft.concern_responses}
        if len(responses) != len(draft.concern_responses) or set(responses) != set(coverage):
            raise AgentOutputError("Draft must address exactly every supplied supplementary concern once")
        for identifier, response in responses.items():
            actual = coverage[identifier]
            if not set(response.experiment_ids) <= set(actual["observation_ids"]):
                raise AgentOutputError("Concern response cites an experiment not linked to that concern")
            if response.status == "executed" and (actual["status"] != "executed"
                    or set(response.experiment_ids) != set(actual["observation_ids"])):
                raise AgentOutputError("Unsupported, failed or unexecuted supplementary requests cannot be marked executed")
            if response.status == "limited" and (not response.experiment_ids or actual["status"] == "unfulfilled"):
                raise AgentOutputError("A limited empirical response requires linked measured evidence")

    def draft(self, key, best, evidence, *, manuscript_revision=None):
        if self.research_enabled:
            return self.research_draft(key, best, evidence, manuscript_revision=manuscript_revision)
        inputs = {
            "incumbent": best,
            "evidence": [e.model_dump() for e in evidence],
            "sources": self.sources,
            "evidence_package": self.evidence_package(evidence, trials=self.trials),
            "supplementary_actions": self.supplementary_context(),
            "supplementary_coverage": self.supplementary_coverage(),
        }
        if manuscript_revision is not None:
            inputs["manuscript_revision"] = manuscript_revision

        def validate_draft(value):
            self.validate_concern_responses(value)
            if (manuscript_revision is not None
                    and canonical(value.model_dump()) == canonical(manuscript_revision["previous_draft"])):
                raise AgentOutputError("Requested manuscript revision returned an unchanged draft")

        draft = self.ask(
            key,
            "draft",
            inputs,
            Draft,
            validator=validate_draft,
        )
        known = {e.id: e for e in evidence if e.status == "success"}
        for claim in draft.claims:
            e = known.get(claim.experiment_id)
            metrics = observation_metrics(self.config.development, e) if e is not None else {}
            if (
                e is None
                or claim.metric not in metrics
                or not math.isclose(
                    claim.value, metrics[claim.metric], rel_tol=1e-10, abs_tol=1e-10
                )
            ):
                raise IntegrityError("Unsupported manuscript claim")
        self.store.set("live_draft", self.store.put_json(draft, "structured-manuscript"))
        return draft

    def review_draft(self, key, draft, evidence, *, manuscript_revision=None):
        if self.research_enabled:
            return self.research_review(key, draft, evidence, manuscript_revision=manuscript_revision)
        inputs = {
            "draft": draft.model_dump(), "evidence": [e.model_dump() for e in evidence],
            "evidence_package": self.evidence_package(evidence, trials=self.trials),
            "action_contract": self.supplementary_contract(),
            "supplementary_actions": self.supplementary_context(),
            "supplementary_coverage": self.supplementary_coverage(),
        }
        if manuscript_revision is not None:
            inputs["manuscript_revision"] = manuscript_revision
        review = self.ask(key, "review", inputs, LiveReview)
        self.store.set("live_review", self.store.put_json(review, "live-review"))
        return review

    def meta_review(self, key, draft, review, evidence, *, peer_key=None):
        self.transition(key, "meta", "Meta-review the method and manuscript")
        if self.paper_mode:
            peer = self.paper_peer_feedback(peer_key, draft, review, purpose="meta-review")
            submission = self.store.get("paper/current_submission")
            if not submission or self.store.json(submission)["evidence_ids"] != [o.id for o in evidence]:
                raise IntegrityError("Meta-review must use the same submission and experiment history")
            self.store.set("paper/meta_submission/" + key, submission)
            verdict = self.ask(key, "paper_meta", {
                "manuscript": self.store.json(draft.manuscript_ref),
                "review": peer["scientific_review"],
                "scholarpeer_ref": peer["scholarpeer_ref"],
                **self.authoritative_writer_context(self.store.json(self.store.get("research_manuscript_bundle"))),
            }, MetaVerdict)
            meta = LiveMetaReview(decision="Accept" if verdict.decision == "Accept" else "ReviseMethod",
                                  reason=verdict.reason)
            self.store.set("live_meta", self.store.put_json(meta, "live-meta-review"))
            return meta
        meta = self.ask(key, "meta", {
            "draft": draft.model_dump(), "review": review.model_dump(),
            **({"manuscript": self.store.json(draft.manuscript_ref),
                "scientific_review": self.store.json(review.review_ref)}
               if self.research_enabled and draft.manuscript_ref and review.review_ref else {}),
            **(self.authoritative_writer_context(self.store.json(self.store.get("research_manuscript_bundle")))
               if self.research_enabled and self.store.get("research_manuscript_bundle") else {}),
            "evidence": [e.model_dump() for e in evidence],
            "evidence_package": self.evidence_package(evidence, trials=self.trials),
            "supplementary_actions": self.supplementary_context(),
            "supplementary_coverage": self.supplementary_coverage(),
            "revision_contract": {
                "manuscript_revisions_remaining": self.config.manuscript_revisions - self.manuscript_revisions_used,
                "manuscript_actions": "Revise the current draft, re-review, then meta-review; no implementation or experiments, including when review score is below 8",
                "method_action": "ReviseMethod is separately bounded by meta_refinements and requires executable changes and measured comparison",
            },
        }, LiveMetaReview)
        if self.research_enabled:
            gate = self.store.get("research_review_gate", {})
            if meta.decision == "Accept" and not gate.get("accepted", False):
                meta = LiveMetaReview(decision="ReviseManuscript",
                    reason="Controller veto: scientific review or manuscript checks remain unresolved; "
                           + "; ".join(gate.get("reasons", [])))
        self.store.set("live_meta", self.store.put_json(meta, "live-meta-review"))
        return meta

    def revise_manuscript(self, key, best, evidence, draft, review, meta):
        """Editorial-only route, replayed from chronological local role outputs."""
        revision = {
            "previous_draft": draft.model_dump(),
            "feedback": {"meta": meta.model_dump(), "review": review.model_dump()},
            "instruction": "Revise this manuscript using only the supplied committed evidence; preserve the incumbent and protocol. No new experiment or method change is authorized by this action.",
        }
        selected = canonical(best)
        experiments = self.store.db.execute(
            "SELECT key FROM live_operations WHERE kind='experiment' ORDER BY key"
        ).fetchall()
        record = {
            "status": "pending", "action": "ReviseManuscript",
            "previous_draft_ref": self.store.put_json(draft, "structured-manuscript"),
            "feedback_ref": self.store.put_json(revision["feedback"], "manuscript-feedback"),
            "selected_candidate_ref": self.store.put_json(best["candidate"], "manuscript-incumbent"),
            "selected_source_ref": best["result"].get("source_tree_ref"),
            "scope": "Draft/review routing and source preservation; scientific adequacy is reviewed, not mechanically certified",
        }

        def checkpoint(status, **updates):
            if canonical(best) != selected or experiments != self.store.db.execute(
                "SELECT key FROM live_operations WHERE kind='experiment' ORDER BY key"
            ).fetchall():
                raise IntegrityError("Manuscript revision changed the incumbent or admitted an experiment")
            record.update(status=status, no_new_experiments=True, **updates)
            self.store.set("manuscript-revision/" + key,
                           self.store.put_json(record, "manuscript-revision"))

        checkpoint("pending")
        self.transition(key + "/draft", "draft", "Revise manuscript using existing evidence; preserve the method")
        draft = self.draft(key + "/draft", best, evidence, manuscript_revision=revision)
        checkpoint("revised", revised_draft_ref=self.store.put_json(draft, "structured-manuscript"))
        self.transition(key + "/review", "review", "Review manuscript revision without new experiments")
        review = self.review_draft(key + "/review", draft, evidence, manuscript_revision=revision)
        checkpoint("reviewed", review_ref=self.store.put_json(review, "live-review"))
        meta = self.meta_review(key + "/meta", draft, review, evidence)
        checkpoint("reviewed", meta_ref=self.store.put_json(meta, "live-meta-review"),
                   meta_decision=meta.decision)
        return draft, review, meta

    def downstream(self, prefix, best):
        from ..live.models import Observation

        self.transition(
            prefix + "/ablation",
            "ablation",
            "Evaluate declared controls against matched incumbent runs",
        )
        evidence = []
        for cycle in range(self.config.ablation_refinements + 1):
            try:
                controls = self.controls(f"{prefix}/ablation/{cycle}", best, "ablations")
            except ResearchAdmissionDeferred:
                # No judgment or success is manufactured for unexecuted work.
                # Retain already measured controls when a later cycle defers.
                if not evidence:
                    evidence = [*self.baselines.values(), Observation.model_validate(best["result"])]
                break
            evidence = [
                *([self.baselines["full"]] if "full" in self.baselines else []),
                Observation.model_validate(best["result"]),
                *controls,
            ]
            if self.paper_mode:
                critique = self.paper_ablation(f"{prefix}/ablation/{cycle}", best, controls)
                if critique.decision == "Good":
                    break
                # Figure 7: a failed comparison retains the selected method and
                # goes to drafting. Only a promoted revision starts a new cycle.
                stage = f"{prefix}/ablation/{cycle}"
                reason = "refinement_limit"
                if cycle < self.config.ablation_refinements:
                    best, improved = self.refine(stage + "/revision", best,
                        {"critique": critique.model_dump(), "evidence": [e.model_dump() for e in controls]})
                    if improved:
                        continue
                    reason = "revision_not_promoted"
                    # Older studies may already have a committed isolation batch.
                    # Preserve every observation on replay without starting one.
                    if self.store.get("request/" + stage + "/isolation/plans"):
                        from .isolation import recover
                        extra = recover(self, stage, best, controls)
                        evidence.extend(extra)
                        controls = [*controls, *extra]
                current = self.store.json(self.store.get("paper/current_attribution"))
                if not current["judgment"]["supporting_control_ids"]:
                    if self.config.workflow.version != 2:
                        raise UnsupportedContribution("Ablation review did not establish attribution")
                    from .draft_handoff import record
                    record(self.store, prefix, best, reason, controls)
                break
            critique = self.ask(
                f"{prefix}/ablation/{cycle}/critique",
                "ablation_critic",
                {"incumbent": best, "evidence": [e.model_dump() for e in controls],
                 "evidence_package": self.evidence_package(controls, trials=self.trials)},
                Refinement,
            )
            if critique.decision == "Good" or cycle == self.config.ablation_refinements:
                break
            best, improved = self.refine(
                f"{prefix}/ablation/{cycle}/revision", best,
                {"critique": critique.model_dump(), "evidence": [e.model_dump() for e in controls]}
            )
            if not improved:
                break
        return self.write_review_pipeline(prefix, best, evidence)

    def resume_paper_from_evidence(self, prefix, best, evidence):
        """Resume a locked, restored ScientistTwo controller at the post-ablation boundary.

        The caller restores the original trials, baselines, source state and budget.
        Only the first ablation is skipped. Meta refinement, rollback and the
        retained manuscript audit follow the very same path as run().
        """
        if (not self.paper_mode or not self.research_enabled or self.config.mode != "research"
                or self.store.get("live_frozen") or self.store.get("live_final") or self.store.get("paper/result")
                or not evidence or not self.best or canonical(self.best) != canonical(best)):
            raise IntegrityError("Expected an active paper and the restored selected method")
        cycles = {f"method/{i}": i for i in range(self.config.meta_refinements + 1)}
        if prefix not in cycles:
            raise IntegrityError("Invalid review cycle at paper handoff")
        ref = self.store.get("live_spec_ref")
        if (not ref or canonical(self.store.json(ref)) != canonical(self.config)
                or self.config.implementation != implementation_identity()):
            raise IntegrityError("Changed implementation or configuration at paper handoff")
        attribution = self.store.get("paper/current_attribution")
        if not attribution or self.store.json(attribution)["candidate_id"] != best["id"]:
            raise IntegrityError("Missing attribution for the restored method")
        handoff = {"cycle": cycles[prefix], "candidate": digest(canonical(best)), "attribution": attribution,
                   "observations": [digest(canonical(item)) for item in evidence], "spec": ref}
        checkpoint = self.store.put_json(handoff, "paper-review-handoff")
        if self.store.get("paper/review_handoff") not in (None, checkpoint):
            raise IntegrityError("Changed paper review handoff")
        self.store.set("paper/review_handoff", checkpoint)
        retained, stopped = self._review_methods(best, start=cycles[prefix], evidence=evidence)
        return stopped if stopped is not None else self._finish_reviewed_paper(retained)

    def _review_methods(self, best, *, start=0, evidence=None):
        previous = None
        for cycle in range(start, self.config.meta_refinements + 1):
            try:
                prefix = f"method/{cycle}"
                if cycle == start and evidence is not None:
                    best, meta = self.write_review_pipeline(prefix, best, list(evidence))
                else:
                    best, meta = self.downstream(prefix, best)
            except UnsupportedContribution as error:
                if not self.paper_mode or previous is None:
                    raise
                # A new numerical winner failed attribution. Keep the last
                # already reviewed code/manuscript pair, never mix versions.
                best, attribution = previous
                self.set_best(best)
                self.store.set("paper/current_attribution", attribution)
                self.store.set("paper/meta_rollback", {"cycle": cycle, "reason": str(error)})
                self.restore_review_state()
                break
            if meta.decision == "ReviseManuscript":
                return best, self.finish(
                    "manuscript_revision_limit",
                    "Manuscript revision allowance exhausted; unresolved feedback, latest draft and incumbent preserved",
                    status="blocked",
                )
            if meta.decision == "Accept" or cycle == self.config.meta_refinements:
                break
            if meta.decision != "ReviseMethod":
                raise IntegrityError("Unknown meta-review action")
            if self.paper_mode:
                previous = (best, self.store.get("paper/current_attribution"))
            best, improved = self.refine(f"meta/{cycle}", best, {
                "meta": meta.model_dump(),
                "evidence": [e.model_dump() for e in self.downstream_evidence],
            })
            if not improved:
                break
            if self.paper_mode:
                # Reviews and supplemental requests refer to the old method.
                # Their artifacts and search traces remain in the store.
                self.scientific_reviews = []
                self.supplementary_records = {}
                self.research_diagnostics = []
        return best, None

    def _finish_reviewed_paper(self, best):
        # §§3.5–3.6 return the selected method and manuscript. Review
        # the retained version even after a rejected meta refinement.
        reviewed = self.store.json(self.store.get("paper/current_submission"))["bundle_ref"]
        self.paper_final_review(best, self.downstream_evidence, self.downstream_draft)
        final = self.store.get("research_manuscript_bundle")
        self.store.set("research_final_bundle", final)
        self.store.set("paper/result", {
            "best": best, "reviewed_bundle_ref": reviewed, "bundle_ref": final,
            "integrity_ref": self.store.get("paper/current_integrity"),
        })
        return self.finish("development_improvement", "Completed full benchmark and manuscript")

    def write_review_pipeline(self, prefix, best, evidence):
        previous_draft = previous_feedback = None
        meta = None
        for cycle in range(self.config.review_rounds + 1):
            self.transition(
                f"{prefix}/draft/{cycle}", "draft", "Draft structured claims from executed evidence"
            )
            revision = None
            if self.research_enabled and previous_draft is not None:
                revision = {"previous_draft": previous_draft.model_dump(),
                    "feedback": previous_feedback,
                    "kind": "peer_rebuttal",
                    "instruction": "Enhance the reviewed manuscript using the actual supplementary results and unresolved concern coverage; preserve unaffected content."}
                if self.paper_mode:
                    revision["instruction"] += (
                        " Use only completed measurements. Report failed or unsupported requests "
                        "as limitations. Address the review text even when no experiments were run."
                    )
            if self.paper_mode:
                draft = self.paper_draft(f"{prefix}/draft/{cycle}", best, evidence, revision)
            else:
                draft = self.draft(f"{prefix}/draft/{cycle}", best, evidence, manuscript_revision=revision)
            self.transition(
                f"{prefix}/review/{cycle}",
                "review",
                "Review claims and plan supplementary experiments",
            )
            review = self.review_draft(f"{prefix}/review/{cycle}", draft, evidence)
            if self.research_enabled and review.review_ref:
                typed_review = self.store.json(review.review_ref)
                unresolved = [c for c in typed_review["concerns"] if c["resolution"] != "resolved"]
                if (not self.paper_mode and typed_review["decision"] == "ReviseManuscript" and unresolved
                        and all(c["requested_action"] in {"revise_manuscript", "clarify", "none"}
                                for c in unresolved)):
                    # This is controller routing of the explicit scientific
                    # review, not a fabricated meta-review agent judgment. The
                    # existing editorial loop enforces the campaign-wide limit,
                    # then performs scientific review and actual meta-review.
                    meta = LiveMetaReview(decision="ReviseManuscript",
                        reason="Controller editorial route from scientific review: " + typed_review["summary"])
                    self.store.set("review-routing/" + prefix + "/" + str(cycle), self.store.put_json({
                        "review_ref": review.review_ref, "score": review.score,
                        "route": "manuscript_revision", "decision_origin": "scientific_review",
                        "concern_ids": [c["id"] for c in unresolved],
                        "manuscript_revisions_remaining": self.config.manuscript_revisions - self.manuscript_revisions_used,
                        "new_experiments": False, "method_change": False,
                    }, "editorial-scientific-review-routing"))
                    break
            if review.score >= 8 or cycle == self.config.review_rounds:
                break
            if self.research_enabled and review.review_ref and not self.paper_mode:
                typed_review = self.store.json(review.review_ref)
                if not any(c["resolution"] != "resolved" for c in typed_review["concerns"]):
                    self.store.set("review-routing/" + prefix + "/" + str(cycle), self.store.put_json({
                        "review_ref": review.review_ref, "score": review.score,
                        "route": "meta_review", "reason": "No unresolved typed concerns authorize supplementary experiments; score-only feedback remains a review judgment.",
                        "new_experiments": False,
                    }, "score-only-review-routing"))
                    break
            previous_draft = draft
            feedback = review.model_dump()
            previous_feedback = {"review": feedback}
            if self.paper_mode:
                peer = self.paper_peer_feedback(f"{prefix}/review/{cycle}", draft, review, purpose="rebuttal")
                feedback = {**feedback, **peer}
                previous_feedback.update(peer)
            rebuttal_key = f"{prefix}/rebuttal/{cycle}"
            supplemental = self.controls(rebuttal_key, best, "rebuttal", feedback)
            if self.paper_mode:
                if any(o.status == "interrupted" or not o.source_tree_ref for o in supplemental):
                    raise EvidenceUnavailable("Incomplete rebuttal execution provenance")
                coverage = self.supplementary_records[rebuttal_key]["coverage"]
                previous_feedback["supplementary_coverage"] = coverage
                if cycle:
                    previous_feedback["cumulative_supplementary_coverage"] = self.supplementary_coverage()
                previous_feedback["supplementary_failures"] = [
                    {"id": o.id, "status": o.status, "reason": o.reason}
                    for o in supplemental if o.status != "success"
                ] + [
                    {"id": decision["plan"]["id"], "status": "coding_failed",
                     "reason": ("The repeat handoff did not match the parent, command and seeds."
                                if decision["plan"]["execution_kind"] == "repeat"
                                else "The submitted edit failed the parent patch contract.")}
                    for decision in self.supplementary_records[rebuttal_key]["negotiation"]["decisions"]
                    if decision["plan"].get("coding_failure_ref")
                ] + [
                    {"id": oid, "status": "specification_rejected",
                     "reason": "The task specification check rejected this execution."}
                    for oid in self.supplementary_records[rebuttal_key].get("screen_rejections", {})
                ]
                # A failed pair has no interpretable comparison. A matched arm
                # can still support a different, completed plan in this batch.
                measured = {oid for row in coverage for oid in row["observation_ids"]}
                supplemental = [o for o in supplemental if o.status == "success" and o.id in measured]
            evidence += supplemental
        if meta is None:
            meta = self.meta_review(prefix + "/meta", draft, review, evidence,
                                    peer_key=f"{prefix}/review/{cycle}")
        revision_index = 0
        while (meta.decision == "ReviseManuscript"
               and self.manuscript_revisions_used < self.config.manuscript_revisions):
            self.manuscript_revisions_used += 1
            self.store.set("live_manuscript_revisions_used", self.manuscript_revisions_used)
            draft, review, meta = self.revise_manuscript(
                f"{prefix}/manuscript/{revision_index}", best, evidence, draft, review, meta
            )
            revision_index += 1
        self.downstream_draft = draft
        self.downstream_evidence = evidence
        return best, meta

    def finish(self, outcome, reason, *, status="complete"):
        state = self.store.get("live_state", {"stage": "created"})
        deferred = [row[0] for row in self.store.db.execute(
            "SELECT value FROM metadata WHERE key LIKE 'research-deferred/%' ORDER BY key")]
        if deferred:
            import json
            state["deferred_research_refs"] = [json.loads(value) for value in deferred]
            state["workflow_coverage"] = "partial_budget_deferred"
            marker = "Optional research blocks were deferred to preserve closing work"
            if marker not in reason:
                reason += ". " + marker + "; recorded deferrals are not completed scientific evidence."
        if status == "complete" and state["stage"] != "complete":
            # Terminal resource/errors can occur from every running stage.
            self.store.event("live/complete", "complete", reason)
            state["stage"] = "complete"
        state.update(status=status, outcome=outcome, reason=reason)
        self.store.set("live_state", state)
        from ..live.reporting import write_report

        write_report(self.store, self.config, self.backend.synthetic)
        return state

    def run(self):
        self.interruption_code = None
        existing_spec = self.store.get("live_spec_ref")
        if existing_spec and canonical(self.store.json(existing_spec)) != canonical(self.config):
            raise IntegrityError("Frozen campaign schema differs; resume with its original pinned implementation, never rewrite its manifest")
        if self.config.implementation != implementation_identity():
            raise IntegrityError("Implementation changed; use the original pinned runtime for resume or create a fresh campaign")
        engine = self.store.get("engine_version")
        if engine is not None and engine != self.config.engine_version:
            raise IntegrityError("Campaign engine version cannot be migrated in place")
        self.store.set("engine_version", self.config.engine_version)
        ref = self.store.put_json(self.config, "live-specification")
        if self.store.get("live_spec_ref") not in (None, ref):
            raise IntegrityError("Run directory belongs to a different live specification")
        self.store.set("live_spec_ref", ref)
        provenance = {
            "backend": self.backend.name,
            "synthetic": self.backend.synthetic,
            "model": self.config.model,
        }
        if self.store.get("live_backend") not in (None, provenance):
            raise IntegrityError("Agent backend/provenance changed during campaign")
        self.store.set("live_backend", provenance)
        if not self.store.get("live_sources_ref"):
            from .. import backends, process, store, models
            from ..benchmarks import runner as native_runner

            paths = [
                *Path(__file__).parent.glob("*.py"),
                *(Path(__file__).parent / "scholarpeer").glob("*.py"),
                Path(__file__).parent / "scholarpeer" / "templates.json",
                *(Path(__file__).parents[1] / "live").glob("*.py"),
                *(Path(__file__).parents[1] / "integrations").rglob("*.py"),
                *(Path(__file__).parents[1] / "studies").rglob("*.py"),
                *(Path(__file__).parents[1] / "providers").rglob("*.py"),
                *Path(native_runner.__file__).parent.glob("*.py"),
                *[Path(m.__file__) for m in (backends, process, store, models)],
            ]
            snapshots = {
                str(p.relative_to(Path(__file__).parents[1])): self.store.put_file(
                    p, "live-implementation-source"
                )
                for p in paths
            }
            self.store.set(
                "live_sources_ref", self.store.put_json(snapshots, "live-implementation-index")
            )
        if not self.store.get("adapter_sources_ref"):
            sources = getattr(self.adapter, "source_files", lambda: {})()
            refs = {name: self.store.put_file(path, "trusted-adapter-source") for name, path in sources.items()}
            self.store.set("adapter_sources_ref", self.store.put_json(refs, "trusted-adapter-source-index"))
        if self.store.verify():
            raise IntegrityError("Stored evidence was modified")
        if self.config.implementation != implementation_identity():
            raise IntegrityError("Live implementation changed; create a new manifest")
        identity = self.adapter.identity()
        if self.store.get("live_adapter_identity") not in (None, identity):
            raise IntegrityError("Development adapter changed")
        self.store.set("live_adapter_identity", identity)
        if self.research_enabled and self.config.workflow.writer_backend == "paperorchestra":
            from ..integrations.paperorchestra.runtime import verify_upstream, UPSTREAM_REVISION
            writer_identity = {"writer": "paperorchestra", "revision": UPSTREAM_REVISION,
                "files": verify_upstream(Path(self.config.workflow.paperorchestra_root)),
                "compiler_image": self.config.workflow.compiler_image}
            if self.store.get("research_writer_identity") not in (None, writer_identity):
                raise IntegrityError("PaperOrchestra writer changed on resume")
            self.store.set("research_writer_identity", writer_identity)
        saved = self.store.get("live_state", {})
        if saved.get("status") == "complete":
            self.restore_review_state()
            return self.finish(saved["outcome"], saved["reason"])
        if saved.get("status") == "blocked" and saved.get("outcome") in TERMINAL_BLOCKS:
            # Exhaustion is terminal for this frozen configuration. Inspecting
            # or resuming it cannot grant another paid correction allowance.
            self.restore_review_state()
            return saved
        # Rebuild chronological role context from committed calls. Loading all
        # later coverage into an earlier resumed prompt would alter its inputs.
        self.trials, self.baselines, self.best = [], {}, None
        self.supplementary_records = {}
        self.manuscript_revisions_used = 0
        self.scientific_reviews = []
        self.research_diagnostics = []
        self.research_deferrals = []
        try:
            if self.paper_mode:
                from .literature import require_search_credentials
                if not self.allow_network_literature:
                    raise EvidenceUnavailable("ScientistTwo requires --allow-literature-network")
                if not self.literature_transport:
                    try:
                        require_search_credentials(self.config.workflow.paper.search_provider)
                    except ValueError as error:
                        raise EvidenceUnavailable(str(error)) from error
                if not self.backend.synthetic:
                    from ..live.benchmark_grid import require_paper_grid
                    require_paper_grid(self.config)
                self.store.set("paper/protocol", self.store.put_json({
                    "integrity_stage": "after_meta",
                    "evaluation": "original_benchmark_grid" if not self.backend.synthetic else "synthetic",
                    "execution": "agent_tool" if not self.backend.synthetic else "synthetic",
                    "posthoc_score_verification": "separate",
                    "submission": "reviewed_manuscript",
                    "editable_source_paths": self.editable_source_paths(),
                    "paper": "arXiv:2609.19644v1", "mode": self.config.workflow.profile,
                    "coding_harness": "synthetic" if self.backend.synthetic else paper_tools.VERSION,
                    "model": self.config.model, "effort": self.config.provider.reasoning_effort,
                    "problem": self.config.workflow.paper.model_dump(), "synthetic": self.backend.synthetic,
                    "scholarpeer": {"source": "arXiv:2601.22638v2", "templates_sha256": BUNDLE_SHA256,
                                    "review_cutoff": self.config.workflow.paper.review_cutoff},
                    "initial_candidates": self.config.workflow.paper.initial_count,
                    "evolution_rounds": self.config.search_rounds,
                    "idea_pool": "distinct_hypotheses",
                    "success_unit": "evaluated_candidate",
                    "novelty_stage": "seed_only",
                    "seed_query": "proposal",
                    "reference_review": "retrieved_bibliography",
                    "control_review": ("ablation_critic" if self.config.workflow.version == 2
                                       else "planner_and_executed_source"),
                    "rebuttal_coverage": "cumulative_by_concern",
                    "ablation_reference": "selected_full_observation",
                    "engineering": "hypothesis_and_code",
                    "search_roles": "phase_specific",
                    "full_set_handoff": "scaling_only",
                    **({"promotion_reference": "subset_local_full_published"}
                       if self.config.workflow.version == 2 else {}),
                    "search_repair_scope": "implementation_and_full_handoff",
                    "full_set_refinement": "single_engineer_result_comparison",
                    "assumptions": ["Initial count is configurable", "k=0 precedes four evolution rounds",
                                    "Published ScholarPeer v2 listings with independent Codex orchestration and integrity audits"],
                }, "paper-protocol"))
            self.runner.preflight()
            if self.research_enabled and self.config.workflow.require_pdf:
                from .compiler import IsolatedCompiler
                compiler = IsolatedCompiler(self.runner, self.config.workflow.compiler_image)
                if compiler._image(self.config.workflow.compiler_image) != self.config.workflow.compiler_image:
                    raise ValueError("Required compiler image identity differs from its frozen digest")
            # A source-tree adapter can bind its store-local immutable base during preflight.
            # Re-enter retrieved papers only when their stage is replayed.
            self.sources = deepcopy(self._initial_sources)
            self.sources[0]["text"] = self._task_source_text()
            if self.paper_mode and self.store.get("paper/result"):
                return self.finish("development_improvement", "Completed full benchmark and manuscript")
            frozen = self.store.get("live_frozen")
            if frozen:
                return self.finalize(frozen)
            self.transition(
                "limitations", "limitations", "Extract and independently verify limitations"
            )
            limitations = None
            previous_findings = []
            limitation_schema = (PaperLimitationAssessment
                                 if self.paper_mode and self.config.workflow.novelty_attempts is None
                                 else LimitationAssessment)
            for i in range(self.config.limitation_rounds):
                history = {"prior_findings": list(previous_findings)} if self.paper_mode else {}
                limitations = self.ask(
                    f"limitations/{i}",
                    "limitations",
                    {
                        "task": self.adapter.context(),
                        "sources": self.sources,
                        "previous": limitations.model_dump() if limitations else None,
                        **history,
                        **({"instruction": "Extract actionable limitations of the original method. "
                                           "Leave hypothesis generation to the subsequent seed stage.",
                            "objective": "Expand the cumulative set with missing actionable weaknesses "
                            "of the original method. Retain supported prior findings and resolve verifier feedback."}
                            if self.paper_mode else {}),
                    },
                    limitation_schema,
                )
                extracted = limitations.model_dump()
                verification = {"task": self.adapter.context(), "assessment": extracted}
                if self.paper_mode:
                    verification.update(history, sources=self.sources, objective=(
                        "Verify all current and prior findings against the original paper and task. "
                        "Return the cumulative supported limitations, merging duplicates and rejecting "
                        "unsupported claims. Set relevant=true only when this set is sufficiently complete "
                        "to guide novel improvements. Otherwise describe the missing limitations in reason."
                    ))
                limitations = self.ask(
                    f"verify/{i}", "verify_limitations", verification, limitation_schema,
                )
                if self.paper_mode:
                    previous_findings.append({"extraction": extracted, "verification": limitations.model_dump()})
                if limitations.relevant:
                    break
            if not limitations.relevant:
                return self.finish(
                    "insufficient_limitations", "No actionable limitations verified within budget"
                )
            count = 1 if self.config.mode == "smoke" else (
                self.config.workflow.seed_ideas if self.research_enabled else self.config.search_rounds + 1)
            if self.research_enabled:
                self.admit_block("seed-generation", model_calls=count * 2)
                ideas = self.research_seeds(limitations, count)
            else:
                seeds = self.ask("seeds", "seeds", {
                    "count": count, "limitations": limitations.model_dump(),
                    "sources": self.sources, "contract": self.adapter.context(),
                }, Seeds)
                ideas = sorted(seeds.ideas, key=lambda x: -x.novelty_score)
            need_full = not self.paper_mode or any(
                rule.max_degradation is not None for rule in metric_specs(self.config).values()
            )
            self.transition(
                "baseline", "baseline",
                "Reproduce the reference on subset and full data" if need_full
                else "Reproduce the reference on the subset. Use the publication for full-set promotion.",
            )
            phases = ("subset", "full") if need_full else ("subset",)
            if self.paper_mode:
                # One coding assignment, then one execution and rules check per reference.
                self.admit_block("baseline/reproduction", model_calls=1 + len(phases),
                                 experiments=len(phases))
            base = self.research_baseline() if self.research_enabled else self.adapter.baseline()
            for phase in phases:
                if self.research_enabled:
                    base, self.baselines[phase] = self.research_baseline_result(base, phase)
                else:
                    self.baselines[phase] = self.execute_candidate("baseline/" + phase, base, phase)
                if self.baselines[phase].status != "success":
                    return self.finish(
                        "baseline_failed", "Baseline did not produce valid benchmark evidence"
                    )
            if need_full and self.research_enabled and not self.research_align_baseline(base):
                return self.finish(
                    "baseline_alignment_failed",
                    "The final reconstructed reference failed subset alignment; original evidence and full reference preserved, search not started",
                    status="blocked",
                )
            self.baseline_candidate = base
            if self.paper_mode:
                self.paper_baselines()
                self.store.set("paper/baseline", self.store.put_json({
                    "published": self.config.workflow.paper.model_dump(),
                    "reproduced": {k: v.model_dump() for k, v in self.baselines.items()},
                }, "paper-baseline"))
            self.transition(
                "search", "search", "Screen, scale and evolve hypotheses using measured evidence"
            )
            successful = []
            # §3.3 sums the terminal Good indicator once per ACoder input.
            # Proposal deduplication belongs before execution, never after repair.
            search_deferred = False
            rounds = (
                min(2, self.config.search_rounds)
                if self.config.mode == "smoke"
                else self.config.search_rounds
            )
            initial = self.config.workflow.paper.initial_count if self.paper_mode else 2
            if self.paper_mode:
                rounds += 1
            for i in range(rounds):
                if i == 0:
                    candidates = [(idea, [], None, None) for idea in ideas[:initial]]
                else:
                    if self.research_enabled:
                        try:
                            # One evolution proposal and the six-call evaluation path.
                            self.admit_block(f"evolve/{i}/planning", model_calls=7,
                                             experiments=2, optional=True)
                        except ResearchAdmissionDeferred:
                            break
                    # Equation (3) applies the same subset coder to seed and evolved ideas.
                    # Earlier successful methods remain accessible in the diagnostic history.
                    implementation_parent = deepcopy(self.best) if self.best is not None and not self.paper_mode else {
                        "id": "baseline", "candidate": base.model_dump(),
                        "result": self.baselines["subset" if self.paper_mode else "full"].model_dump(),
                    }
                    _, _, _, parent = self.parent_input(implementation_parent)
                    history = self.paper_history() if self.paper_mode else self.trials
                    evolution = {
                        "attempts": history,
                        **(self.paper_evolution_context(history) if self.paper_mode else {}),
                        "sources": self.sources,
                        "contract": self.adapter.context(),
                        "parent": parent,
                        "evidence_package": self.evidence_package([t["result"] for t in history], trials=history),
                    }
                    # Never implement an evolved copy of a seed, including a
                    # reserved seed. Replacements are bounded by the same budget.
                    known = ({proposal_identity(idea.hypothesis) for idea in ideas}
                             | {proposal_identity(t["idea"]["hypothesis"]) for t in self.trials}
                             if self.paper_mode else set())
                    replacements = 0
                    while True:
                        name = f"evolve/{i}"
                        if replacements:
                            name += f"/replacement/{replacements}"
                            self.admit_block(name + "/planning", model_calls=7, experiments=2)
                        evolved = self.ask(
                            name, "evolve", evolution,
                            PaperMethodChange if self.paper_mode else MethodChange,
                            validator=lambda change: self.validate_change_plan(change, parent),
                        )
                        if not self.paper_mode or proposal_identity(evolved.idea.hypothesis) not in known:
                            break
                        replacements += 1
                        evolution = {**evolution,
                            "duplicate_hypothesis": evolved.idea.hypothesis,
                            "feedback": "That hypothesis duplicates a seed or an earlier trial. "
                                        "Use the traces to propose a different mechanism."}
                    if self.research_enabled and not self.paper_mode:
                        novelty_idea, _ = self.research_novelty(f"evolve/{i}/novelty", evolved.idea)
                        evolved = evolved.model_copy(update={"idea": novelty_idea})
                    index = initial + i - 1
                    candidates = [(idea, [], None, None) for idea in ideas[index : index + 1]] + [
                        (evolved.idea, list(dict.fromkeys([*[t["id"] for t in history], implementation_parent["id"]])), implementation_parent, evolved.change_plan)
                    ]
                if self.paper_mode:
                    self.store.set(f"paper/round/{i}", self.store.put_json({
                        "k": i, **({"evolution_replacements": replacements} if i else {}),
                        "proposals": [{"title": item[0].title, "kind": "evolved" if item[2] else "seed"}
                                               for item in candidates],
                        "previous_trials": [t["id"] for t in self.trials],
                    }, "paper-round-plan"))
                for j, (idea, parents, implementation_parent, change_plan) in enumerate(candidates):
                    try:
                        trial = self.evaluate(f"search/{i}/{j}", idea, parents,
                                              implementation_parent=implementation_parent, change_plan=change_plan)
                    except ResearchAdmissionDeferred:
                        search_deferred = True
                        break
                    if trial:
                        successful.append(trial)
                        from ..live.models import Observation

                        if (
                            self.best is None
                            or self.comparison(
                                Observation.model_validate(trial["result"]),
                                Observation.model_validate(self.best["result"]),
                            )["improved"]
                        ):
                            self.set_best(trial)
                    if len(successful) >= self.config.success_target:
                        break
                if search_deferred or len(successful) >= self.config.success_target:
                    break
            if self.paper_mode:
                self.store.set("paper/successes", [t["id"] for t in successful])
                if not successful:
                    return self.finish("no_successful_idea",
                        "No successful full-set idea after the initial batch and four refinements")
            if self.best is None:
                best = {
                    "id": "baseline",
                    "candidate": base.model_dump(),
                    "result": self.baselines["full"].model_dump(),
                    "idea": {"title": "Baseline", "hypothesis": "Evaluate the declared reference; no successful research candidate was found", "novelty_score": 0, "novelty_scope": "Reference, no novelty claim", "source_ids": ["task"]},
                }
            else:
                best = self.best
                if self.research_enabled:
                    best = self.research_selection(successful, best)
            if self.research_enabled and self.config.mode == "research" and self.best is None:
                from ..live.models import Observation
                observations = {e.id: e for e in self.baselines.values()}
                observations.update({t["result"]["id"]: Observation.model_validate(t["result"]) for t in self.trials})
                best, meta = self.write_review_pipeline("negative", best, list(observations.values()))
                self.store.set("negative_research_outcome", {"reason": "No candidate passed scientific and numerical selection", "meta": meta.model_dump(), "method_revision_not_started": True})
                if meta.decision == "ReviseManuscript":
                    return self.finish("manuscript_revision_limit", "Negative-outcome manuscript remains unresolved within editorial allowance", status="blocked")
            if self.config.mode == "research" and self.best:
                best, stopped = self._review_methods(best)
                if stopped is not None:
                    return stopped
            if self.paper_mode:
                return self._finish_reviewed_paper(best)
            self.transition(
                "freeze", "freeze", "Freeze selected method before protected final grading"
            )
            frozen = {
                "best": best,
                "baseline": base.model_dump(),
                "improved": self.best is not None,
            }
            self.store.set("live_frozen", frozen)
            return self.finalize(frozen)
        except UnsupportedContribution as error:
            return self.finish("unsupported_contribution", str(error))
        except BrowserPending as error:
            return self.finish("awaiting_browser_links", str(error), status="interrupted")
        except EvidenceUnavailable as error:
            return self.finish("paper_evidence_incomplete", str(error), status="blocked")
        except AgentOutputError as error:
            self.store.event("live/invalid-agent-output",
                             self.store.get("live_state", {"stage": "created"})["stage"], str(error))
            return self.finish("invalid_agent_output", str(error), status="blocked")
        except ContextProtocolError as error:
            return self.finish("context_protocol_failed", str(error), status="blocked")
        except LiveBudgetExhausted as error:
            return self.finish("budget_exhausted", str(error))
        except (BackendError, AmbiguousCall, ValueError, OSError, PrerequisiteError) as error:
            if self.paper_attempts and isinstance(error, OSError):
                from .controller_resume import interruption_code
                self.interruption_code = interruption_code(error)
            return self.finish("blocked", str(error), status="blocked")
        except KeyboardInterrupt:
            self.finish(
                "interrupted",
                "Interrupted; committed operations remain reusable",
                status="interrupted",
            )
            raise

    def finalize(self, frozen):
        if self.paper_mode:
            raise IntegrityError("Protected grading is outside the ScientistTwo research workflow")
        self.transition(
            "final",
            "final",
            "Grade frozen baseline and selected candidate once; no further agent calls",
        )
        results = {
            "baseline": self.runner.final("baseline", Candidate.model_validate(frozen["baseline"]))
        }
        if frozen["best"]["id"] != "baseline":
            results["selected"] = self.runner.final(
                "selected", Candidate.model_validate(frozen["best"]["candidate"])
            )
        self.store.set("live_final", results)
        if self.research_enabled:
            self.research_final_appendix(results)
        if any(r["status"] != "completed" for r in results.values()):
            return self.finish(
                "final_incomplete",
                "Frozen method preserved; final execution/grading needs attention",
                status="blocked",
            )
        return self.finish(
            "development_improvement" if frozen["improved"] else "no_improvement",
            "Completed protected final grading; development and final scores reported separately",
        )
