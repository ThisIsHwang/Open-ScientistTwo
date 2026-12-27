"""Offline reconciliation of ScientistTwo campaign artifacts and held-out results."""

from __future__ import annotations

from contextlib import closing
import math
from pathlib import Path
from statistics import fmean, median
from typing import Literal

from pydantic import Field, StrictBool

from ..live.evaluation import compare_observations, metric_specs, observation_metrics
from ..live.models import Candidate, LiveSpec
from ..models import CriticDecision, Record
from ..store import IntegrityError, Store, canonical, digest
from . import diagram, paper_tools
from .manuscript import PUBLISHED_TARGET, verify_evidence_ledger
from .paper import (
    TableReading, ablation_reference, approved_screen, executed_proposal, finding_cleared,
    published_comparison, reference_packet,
)
from .policy import PAPER_PROFILE, benchmark_titles
from .scholarpeer.prompts import BUNDLE_SHA256
from .scholarpeer.workflow import verify_reviews


class HeldOutReview(Record):
    benchmark_id: str
    reviewer: Literal["Stanford Agentic Reviewer"]
    pdf_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    score: float = Field(ge=1, le=10, allow_inf_nan=False, strict=True)
    accepted: StrictBool


def require(condition, message):
    if not condition:
        raise IntegrityError("Paper evidence: " + message)


def _verify_tool_calls(store, config):
    """Check every live specialist response, including rejected and corrected attempts."""
    from ..integrations.paperorchestra.controller_writer import verify_writer_tool_routes
    from .codex_retry import successful_operation
    from .live_pilot import paper_dispatches

    bindings = paper_dispatches(store, config, completed=True)
    writer_calls = verify_writer_tool_routes(store)
    executions = set()
    count = 0
    for row in store.db.execute("SELECT * FROM calls WHERE key LIKE 'live-agent/%'"):
        key = row["key"].removeprefix("live-agent/")
        ref = store.get("request/" + key)
        require(ref, "missing specialist request")
        request = store.json(ref)
        require(row["input_hash"] == digest(canonical(request)), "request hash mismatch")
        if request["role"] == "paperorchestra_model":
            require(key in writer_calls, "unbound PaperOrchestra model call")
        is_execution = request["role"] == "experiment_executor"
        is_image = diagram.enabled(request["role"], request["inputs"])
        if not is_image and not paper_tools.enabled(request["role"], request["inputs"]):
            continue
        operation = successful_operation(store, key, request, row["output_ref"])
        ref = store.get("events/" + operation)
        require(ref, "missing tool events")
        events = store.json(ref)
        response = store.json(row["output_ref"])
        require(
            response.get("synthetic") is False
            and isinstance(events, list)
            and events
            and all(isinstance(e, dict) and isinstance(e.get("item", {}), dict) for e in events)
            and (is_image or (paper_tools.completed(events, execution=True) if is_execution else paper_tools.completed(events)))
            and events[-1].get("type") == "scientisttwo.structured_output_codec"
            and events[-1].get("origin") == "local_backend"
            and events[-1].get("validated_payload_sha256")
            == digest(canonical(response["payload"])),
            "invalid tool evidence or response binding",
        )
        if is_execution:
            from .agent_execution import verify_execution
            verify_execution(store, key, request, response["payload"])
            require(key.startswith("execution/"), "wrong experiment role key")
            executions.add(key.removeprefix("execution/"))
        codec = events[-1]
        if is_image:
            require(codec["wire_output_sha256"] == digest(canonical(response["payload"])),
                    "diagram output differs from its verified image receipt")
        binding = (
            request["role"],
            digest(canonical(request["inputs"])),
            codec.get("prompt_sha256"),
            codec.get("wire_output_sha256"),
            (diagram.MODEL_TOOL,) if is_image else tuple(paper_tools.successful_tools(events)[:64]),
        )
        require(bindings[binding] > 0, "missing matching dispatch receipt")
        bindings[binding] -= 1
        count += 1
    if store.get("paper/protocol") and store.json(store.get("paper/protocol")).get("execution") == "agent_tool":
        expected = {row[0].removeprefix("experiment/") for row in store.db.execute(
            "SELECT key FROM live_operations WHERE kind='experiment' AND key LIKE 'experiment/%'"
        ) if not row[0].startswith("experiment/paper-recheck/")}
        require(executions == expected, "missing or unexpected experiment execution tool calls")
    require(count, "missing specialist calls")
    return count


def _verified_limitations(store, config):
    """Check all extraction rounds and the verifier's complete handoff."""
    from ..live.models import PaperLimitationAssessment
    from .audit import _agent

    schema = PaperLimitationAssessment.model_json_schema()
    prior = []
    for i in range(config.limitation_rounds):
        extractor, extracted = _agent(store, f"limitations/{i}")
        verifier, verified = _agent(store, f"verify/{i}")
        extracted = PaperLimitationAssessment.model_validate(extracted).model_dump()
        verified = PaperLimitationAssessment.model_validate(verified).model_dump()
        require(
            extractor["role"] == "limitations" and verifier["role"] == "verify_limitations"
            and extractor["schema"] == verifier["schema"] == schema
            and extractor["inputs"]["prior_findings"] == verifier["inputs"]["prior_findings"] == prior
            and extractor["inputs"]["previous"] == (prior[-1]["verification"] if prior else None)
            and verifier["inputs"]["assessment"] == extracted,
            f"incorrect limitation handoff in round {i}",
        )
        if verified["relevant"]:
            calls = store.db.execute(
                "SELECT count(*) FROM calls WHERE key LIKE 'live-agent/limitations/%' OR key LIKE 'live-agent/verify/%'"
            ).fetchone()[0]
            require(calls == 2 * (i + 1), "unexpected limitation rounds")
            return verified
        prior.append({"extraction": extracted, "verification": verified})
    raise IntegrityError("Seed pool lacks verified limitations")


def _verified_sparse_search(store, config, proposal, recorded):
    """Bind an unassessed proposal to its exact successfully completed lookup."""
    from .literature import LiteratureConfig
    from .paper import dated_query
    from .stages import _sparse_seed_feedback

    require(config.workflow.version == 2 and recorded, "missing seed assessment")
    key = store.json(recorded).get("sparse_search", {}).get("operation_key", "")
    require(key.startswith("research/literature/bundle/"), "missing sparse seed lookup")
    row = store.db.execute("SELECT output_ref FROM calls WHERE key=?", (key,)).fetchone()
    require(row, "missing sparse seed bundle")
    bundle = store.json(row[0])
    expected = LiteratureConfig.model_validate({**config.workflow.literature, "max_sources": 2})
    feedback = _sparse_seed_feedback(bundle)
    require(
        feedback and bundle["query"] == dated_query(proposal.public_query, config.workflow.paper.review_cutoff)
        and bundle["provenance"]["operation_key"] == key
        and bundle["provenance"]["config"] == expected.model_dump(mode="json"),
        "invalid sparse seed lookup",
    )
    return feedback


def _verify_seed_collection(store, config, assessments):
    """Replay the §3.1 pool, including duplicate proposals with no paid assessment."""
    from .audit import _agent, _metadata
    from .contracts import SeedProposal
    from .stages import _scored_idea, _seed_collision, legacy_proposal_identity, proposal_identity

    identity = (proposal_identity if store.json(store.get("paper/protocol")).get("success_unit")
                else legacy_proposal_identity)

    limitations = _verified_limitations(store, config)
    def seed_keys(step):
        return {row[0].split("/", 1)[1].removesuffix("/" + step) for row in store.db.execute(
            "SELECT key FROM calls WHERE key GLOB ? OR key GLOB ?",
            ("live-agent/seed/*/" + step, "validation-rejection/seed/*/" + step))}
    pending, checked = seed_keys("generate"), seed_keys("novelty")
    rejected = dict(_metadata(store, "paper/rejected/seed/"))
    require(checked == set(assessments), "unrecorded seed assessment")
    accepted, history = [], []
    previous, attempt = None, 0
    while len(accepted) < config.workflow.seed_ideas:
        index = len(accepted)
        key = f"seed/{index}/{attempt}"
        require(key in pending, "missing seed generation: " + key)
        pending.remove(key)
        request, output = _agent(store, key + "/generate")
        inputs = request["inputs"]
        proposal = SeedProposal.model_validate(output)
        idea = proposal.idea()
        require(
            request["role"] == ("initial_idea" if not index and not attempt else "additional_idea")
            and request["schema"] == SeedProposal.model_json_schema()
            and inputs["index"] == index and inputs["attempt"] == attempt
            and inputs["count"] == config.workflow.seed_ideas
            and inputs["limitations"] == limitations
            and inputs["existing_ideas"] == [seed.model_dump() for seed in accepted]
            and inputs["previous_assessment"] == previous
            and inputs.get("rejection_history") == history,
            "seed generation or feedback differs: " + key,
        )
        reason = _seed_collision(idea, accepted, history, normalize=identity)
        assessment = {}
        recorded = rejected.pop(f"{index}/{attempt}", None)
        if reason is None and key not in checked:
            assessment = _verified_sparse_search(store, config, proposal, recorded)
            reason = assessment["feedback"]
        elif reason is None:
            checked.remove(key)
            assessment, other_seeds = assessments[key]
            require(other_seeds == [{"title": s.title, "hypothesis": s.hypothesis} for s in accepted],
                    "wrong seed comparison pool: " + key)
            verdict = assessment["assessment"]
            if verdict["seed_decision"] == "Accept" and verdict["score"] > 0:
                require(not recorded, "unexpected rejection of accepted seed")
                accepted.append(_scored_idea(idea, assessment))
                previous, attempt = None, 0
                continue
            reason = ("No novelty (0/10). " if verdict["score"] == 0 else "") + verdict["feedback"]
        history.append({"feedback": reason, "rejected_idea": {"title": idea.title, "hypothesis": idea.hypothesis},
                        **({"sparse_search": assessment["sparse_search"]} if "sparse_search" in assessment else {})})
        previous = {**assessment, **history[-1]}
        require(recorded and store.json(recorded) == previous, "wrong seed rejection: " + key)
        attempt += 1
    require(not pending and not rejected and not checked, "unexpected seed generation or judgment")


def _verified_seed_order(store, config):
    """Derive seed order from the independent assessments, including regeneration."""
    from .audit import _agent, _metadata
    from .contracts import SeedProposal, UnscoredHypothesis
    from .literature import validate_novelty
    from .paper import dated_query

    integrated = store.json(store.get("paper/protocol")).get("seed_query") == "proposal"
    if integrated:
        require(not store.db.execute(
            "SELECT 1 FROM calls WHERE key LIKE 'live-agent/seed/%/novelty/query%'"
        ).fetchone(), "unexpected standalone seed query")
    accepted, assessments = {}, {}
    limit = config.workflow.novelty_attempts
    for key, ref in _metadata(store, "novelty/"):
        path = key.split("/")
        require(
            len(path) == 4 and path[0] == "seed" and path[3] == "novelty"
            and path[1].isdigit() and path[2].isdigit()
            and (limit is None or int(path[2]) < limit),
            "unexpected novelty assessment: " + key,
        )
        index = int(path[1])
        generation, proposal = _agent(store, key.removesuffix("novelty") + "generate")
        if integrated:
            seed = SeedProposal.model_validate(proposal)
            require(generation["schema"] == SeedProposal.model_json_schema(), "wrong seed schema")
            idea, terms = seed.idea(), seed.public_query
        else:
            # Older campaigns recorded a separate keyword generator.
            idea = UnscoredHypothesis.model_validate(proposal)
            query, answer = _agent(store, key + "/query")
            require(query["role"] == "paper_query", "wrong legacy search role")
            terms = answer["query"]
        request, answer = _agent(store, key)
        inputs = request["inputs"]
        bundle = inputs["literature"]
        frozen = store.db.execute("SELECT output_ref FROM calls WHERE key=?",
                                  (bundle["provenance"]["operation_key"],)).fetchone()
        require(
            bundle["query"] == dated_query(terms, config.workflow.paper.review_cutoff)
            and len(bundle["sources"]) == 2 and frozen and store.json(frozen[0]) == bundle,
            "seed query or retrieved literature changed: " + key,
        )
        result = validate_novelty(answer, bundle)
        require(
            generation["role"] in {"initial_idea", "additional_idea"}
            and generation["inputs"]["index"] == index
            and generation["inputs"]["attempt"] == int(path[2])
            and request["role"] == "novelty_checker"
            and inputs["idea"] == idea.model_dump(exclude={"novelty_score", "novelty_scope"})
            and result.effective_status == "verified_scope"
            and result.usable_reference_count == 2
            and canonical(result) == canonical(store.json(ref)),
            "invalid seed assessment: " + key,
        )
        if limit is None:
            require("seed_decision" in answer, "missing novelty decision: " + key)
            assessments[key.removesuffix("/novelty")] = (result.model_dump(mode="json"), inputs["other_seeds"])
        if answer.get("seed_decision") == "Accept" and answer["score"] > 0:
            require(index not in accepted, "repeated seed acceptance")
            accepted[index] = (idea.title, answer["score"], idea.hypothesis)
    if limit is None:
        _verify_seed_collection(store, config, assessments)
    require(set(accepted) == set(range(config.workflow.seed_ideas)), "incomplete accepted seeds")
    return sorted(accepted.values(), key=lambda item: (-item[1], item[0]))


def _verify_repair(store, previous, current, *, repair_paths=None, phase_specific=False):
    """Bind the critic strategy, revised hypothesis and executable to the same repair."""
    from .audit import _agent
    from .contracts import EngineeredCandidate, EngineeredPatch, engineered_idea, recorded_hypothesis

    key = previous["id"] + "/repair"
    request, response = _agent(store, key)
    inputs = request["inputs"]
    phase = previous["result"]["phase"]
    expected_role = "engineer"
    if phase_specific:
        expected_role = "subset_engineer" if phase == "subset" else "full_set_engineer"
        patched = phase == "full" or repair_paths is not None
        schema = EngineeredPatch if patched else EngineeredCandidate
        require(
            request["schema"] == schema.model_json_schema() and ("parent" in inputs) == patched
            and current["result"]["phase"] == phase
            and paper_tools.revises_hypothesis(inputs, response.get("revised_hypothesis")),
            "engineering repair phase, schema or revised hypothesis changed: " + key,
        )
    if repair_paths is not None:
        require("parent" in inputs and inputs["change_plan"]["changed_files"] == repair_paths,
                "engineering repair scope changed: " + key)
    if "parent" in inputs:
        repair = EngineeredPatch.model_validate(response)
        proof = store.cached("parent-edit/" + key, {
            "parent_ref": repair.parent_source_ref, "patch": repair.patch().model_dump(),
        })
        require(proof and proof["parent_trial_id"] == previous["id"]
                and inputs["parent"]["trial_id"] == previous["id"]
                and store.json(proof["parent_candidate_ref"]) == previous["candidate"],
                "wrong repair parent")
        paths = {edit.path for edit in repair.edits}
        if phase_specific and repair_paths is None:
            require(
                inputs["change_plan"] is None and paths <= set(inputs["parent"]["editable_paths"])
                and proof["change_plan"]["changed_files"] == sorted(paths),
                "full-set seed repair exceeds the approved file scope: " + key,
            )
        else:
            require(
                proof["change_plan"] == inputs["change_plan"]
                and paths <= set(inputs["change_plan"]["changed_files"]),
                "engineering repair exceeds the approved file scope: " + key,
            )
        candidate = store.json(proof["candidate_ref"])
    else:
        repair = EngineeredCandidate.model_validate(response)
        require(inputs["candidate"] == previous["candidate"], "wrong repair candidate")
        candidate = repair.candidate().model_dump()
    expected = engineered_idea(recorded_hypothesis(previous["idea"]), repair.revised_hypothesis)
    require(
        request["role"] == expected_role
        and inputs["idea"] == previous["idea"]
        and inputs["feedback"]["observation"] == previous["result"]
        and inputs["critique"] == previous["decision"]
        and current["parents"] == [previous["id"]]
        and current["candidate"] == candidate
        and current["idea"] == expected.model_dump(),
        "engineering handoff changed: " + key,
    )


def _verify_scaling_handoff(store, prefix, screened, request, change):
    """The first full-set attempt must implement the screened hypothesis."""
    from .contracts import PaperScalingHandoff

    key = prefix + "/full-handoff"
    first = prefix + "/full/0"
    inputs = request["inputs"]
    try:
        adaptation = PaperScalingHandoff.model_validate(change)
    except ValueError as exc:
        raise IntegrityError("Invalid scaling-only handoff: " + key) from exc
    saved = store.json(store.get("full-handoff/" + key))
    trial = store.cached("live-trial/" + first, {"key": first})
    require(
        request["schema"] == PaperScalingHandoff.model_json_schema()
        and inputs["idea"] == screened["idea"]
        and inputs["subset_result"] == screened["result"]
        and inputs["scaling_paths"] == inputs["full_contract"].get("scaling_paths", [])
        and saved.get("handoff", saved) == adaptation.model_dump()
        and not saved.get("subset_recheck_required")
        and trial and trial["idea"] == screened["idea"]
        and trial["parents"] == [*screened["parents"], screened["id"]],
        "scaling handoff changed the screened idea or execution: " + key,
    )
    if adaptation.action == "ReuseSnapshot":
        require(trial["candidate"] == screened["candidate"], "full-set snapshot changed")
    else:
        paths = set(adaptation.change_plan.changed_files)
        proof = saved["source_proof"]
        require(
            paths <= set(inputs["scaling_paths"])
            and paths == {edit.path for edit in adaptation.patch.edits}
            and sorted(paths) == proof["changed_paths"]
            and proof["parent_source_ref"] == inputs["parent"]["parent_source_ref"]
            and proof["candidate_proposal_sha256"] == digest(canonical(trial["candidate"])),
            "full-set patch differs from the declared scaling scope",
        )


def _search_screen(store, observation, candidate, purpose):
    """Bind both approved and rejected executions to the actual rule checker."""
    from .audit import _agent

    key = observation.id
    request, answer = _agent(store, key + "/rules")
    inputs = request["inputs"]
    record = store.get("paper/rules/" + key)
    require(record and request["role"] == "paper_rules" and inputs["purpose"] == purpose
            and canonical(inputs["candidate"]) == canonical(candidate)
            and canonical(candidate) == canonical(executed_proposal(store, observation))
            and canonical(inputs["result"]) == canonical(observation)
            and store.json(record)["decision"] == answer,
            "specification check differs from the executed " + purpose + ": " + key)
    return approved_screen(store, observation)


def _search_references(store, config, grid):
    """Reconcile the same baseline even when no candidate reaches selection."""
    from .audit import _agent, _observation

    reference = store.get("paper/baseline")
    require(reference, "missing baseline")
    record = store.json(reference)
    require(record["published"] == config.workflow.paper.model_dump(), "altered published reference")
    measured = record["reproduced"]
    relative = any(rule.max_degradation is not None for rule in metric_specs(config).values())
    require(set(measured) == ({"subset", "full"} if relative else {"subset"}),
            "wrong set of measured baseline phases")
    request, response = _agent(store, "baseline/reconstruct")
    require(request["role"] == "baseline_coder"
            and request["inputs"]["plan"]["mode"] == config.workflow.baseline_mode,
            "wrong baseline coding assignment")
    candidate = Candidate.model_validate(response)
    references = {}
    for phase, raw in measured.items():
        key = "baseline/" + phase
        obs = _observation(store, key)
        require(obs.id == key and obs.phase == phase and obs.status == "success"
                and canonical(obs) == canonical(raw), "altered measured reference: " + key)
        require(_search_screen(store, obs, candidate, "reproduction"),
                "unapproved measured reference: " + key)
        try:
            observation_metrics(config, obs)
            if grid is not None:
                from ..live.benchmark_grid import verify_observation
                verify_observation(config, obs, grid)
        except ValueError as error:
            raise IntegrityError("Invalid measured reference: " + key) from error
        references[phase] = obs
    return references


def _verify_search(store, config):
    """Replay the phase transitions and derive search successes from committed trials."""
    from .audit import _agent, _observation

    problem = config.workflow.paper
    sign = 1 if problem.direction == "maximize" else -1
    from .stages import legacy_proposal_identity, proposal_identity
    history, successes = [], []
    expected_repairs = set()
    expected_calls = set()
    winners = set()
    protocol = store.json(store.get("paper/protocol"))
    distinct = protocol.get("idea_pool") == "distinct_hypotheses"
    by_candidate = protocol.get("success_unit") == "evaluated_candidate"
    if protocol.get("submission") == "reviewed_manuscript" or "success_unit" in protocol:
        require(by_candidate, "unknown search stopping rule")
    identity = proposal_identity if by_candidate else legacy_proposal_identity
    reference_policy = protocol.get("promotion_reference")
    require(reference_policy in (None, "subset_local_full_published"), "unknown promotion reference")
    if config.workflow.version == 2:
        require(distinct, "missing idea set policy")
        require(reference_policy, "missing promotion reference")
    grid = None
    if reference_policy:
        if protocol.get("evaluation") == "original_benchmark_grid":
            from ..live.benchmark_grid import require_paper_grid, verify_observation
            grid = require_paper_grid(config, verify_files=False)
        references = _search_references(store, config, grid)
    engineered = protocol.get("engineering") == "hypothesis_and_code"
    phase_specific = protocol.get("search_roles") == "phase_specific"
    require("search_roles" not in protocol or (phase_specific and engineered),
            "unknown phase-specific search contract")
    if config.workflow.novelty_attempts is None:
        require(protocol.get("novelty_stage") == "seed_only" and protocol.get("seed_query") == "proposal",
                "missing seed collection protocol")
    ranked = _verified_seed_order(store, config) if protocol.get("novelty_stage") == "seed_only" else []
    queue = iter(ranked)
    known = {identity(entry[2]) for entry in ranked}
    offered = []

    def trial(key, phase, *, title=None, can_engineer=False, repair_paths=None):
        saved = store.cached("live-trial/" + key, {"key": key})
        require(saved and saved["id"] == key, "missing search trial " + key)
        if engineered and history:
            previous = store.cached("live-trial/" + history[-1], {"key": history[-1]})
            if previous["decision"]["decision"] == "Engineer":
                _verify_repair(store, previous, saved, repair_paths=repair_paths,
                               phase_specific=phase_specific)
        result = _observation(store, key)
        require(
            result.id == key
            and result.phase == phase
            and canonical(saved["result"]) == canonical(result)
            and (title is None or saved["idea"]["title"] == title),
            "search trial differs from its proposal or execution: " + key,
        )
        history.append(key)
        known.add(identity(saved["idea"]["hypothesis"]))
        decision = saved["decision"]["decision"]
        if result.status == "success":
            expected_calls.add(key + "/rules")
            screen = (_search_screen(store, result, saved["candidate"], "search")
                      if reference_policy else approved_screen(store, result))
            if not screen:
                require(store.get("paper/rules/" + key) and decision == "Bad",
                        "unscreened trial " + key)
                return decision
        offered.append(key)
        expected_calls.add(key + "/critic")
        request, critique = _agent(store, key + "/critic")
        inputs = request["inputs"]
        if reference_policy:
            stage = inputs["stage_contract"]
            if grid is not None:
                require(stage.get("benchmark_grid_sha256") == problem.benchmark_grid_sha256
                        and stage["declared_stage_seeds"] == list(grid.phase_seeds(phase)),
                        "benchmark protocol was not supplied to the critic")
                if result.status == "success":
                    verify_observation(config, result, grid)
            local = references.get(phase)
            comparison = compare_observations(config, result, local) if local is not None else None
            comparison = published_comparison(
                config, result, comparison, synthetic=protocol.get("synthetic") is True
            )
            require(canonical(inputs.get("comparison")) == canonical(comparison),
                    "critic comparison differs from the measured evidence: " + key)
            guard = stage.get("guardrail_reference")
            if phase == "subset":
                require(local and stage["reference_role"] == "baseline"
                        and stage["reference_observation_id"] == local.id
                        and stage["reference_protocol"]["hash"] == local.protocol_hash
                        and guard is None, "wrong subset reference: " + key)
            else:
                require(stage["reference_role"] == "published_full_set"
                        and stage["reference_observation_id"] is None
                        and stage["reference_protocol"] == {
                            "status": "published_only", "source": problem.url,
                            "table": problem.table, "paired": False,
                        }, "wrong publication reference: " + key)
                require((guard is None and local is None) or (
                    guard and local and guard["observation_id"] == local.id
                    and guard["protocol"]["hash"] == local.protocol_hash
                    and "matched_guardrail_protocol" in stage["required_current_evidence"]
                ), "wrong relative guardrail reference: " + key)
        expected = critique["decision"]
        if expected == "Good" and not inputs["comparison"]["improved"]:
            expected = "Bad"
        if expected == "Engineer" and not can_engineer:
            expected = "Bad"
        expected_role = "critic"
        if phase_specific:
            expected_role = "subset_critic" if phase == "subset" else "full_set_critic"
            require(request["schema"] == CriticDecision.model_json_schema()
                    and inputs["stage_contract"]["current_phase"] == phase
                    and inputs["candidate"] == saved["candidate"],
                    "critic differs from its phase, implementation or decision contract: " + key)
            if expected == "Engineer":
                require(critique == saved["decision"], "engineering strategy changed: " + key)
                expected_repairs.add("live-agent/" + key + "/repair")
                expected_calls.add(key + "/repair")
            elif expected == critique["decision"]:
                require(critique == saved["decision"], "critic feedback changed: " + key)
        require(
            request["role"] == expected_role
            and decision == expected
            and (not engineered or inputs["idea"] == saved["idea"])
            and inputs["can_engineer"] is can_engineer
            and canonical(inputs["evidence"]["observation"]) == canonical(result),
            "search decision differs from the reviewed execution: " + key,
        )
        if decision == "Good":
            require(result.status == "success", "promotion after execution failure")
            if phase == "full":
                require(sign * (result.value - problem.reported_value) > 0, "invalid full-set gain")
                successes.append(key)
                winners.add(identity(saved["idea"]["hypothesis"]) if distinct and not by_candidate else key)
        return decision

    def evaluate(prefix, phase, title=None, *, repair_paths=None):
        for attempt in range(config.engineering_retries + 1):
            key = f"{prefix}/{phase}/{attempt}"
            decision = trial(
                key, phase, title=title, can_engineer=attempt < config.engineering_retries,
                repair_paths=repair_paths,
            )
            if decision != "Engineer":
                return decision == "Good"

    plans = {
        row[0]
        for row in store.db.execute("SELECT key FROM metadata WHERE key LIKE 'paper/round/%'")
    }
    for k in range(config.search_rounds + 1):
        key = f"paper/round/{k}"
        require(key in plans, "missing search round " + key)
        plans.remove(key)
        plan = store.json(store.get(key))
        kinds = ["seed"] * problem.initial_count if k == 0 else ["seed", "evolved"]
        require(
            plan["k"] == k
            and plan["previous_trials"] == history
            and [p["kind"] for p in plan["proposals"]] == kinds,
            "round schedule changed: " + key,
        )
        if ranked and k:
            previous = None
            count = plan.get("evolution_replacements", 0)
            require(type(count) is int and count >= 0, "invalid evolution replacement count")
            for attempt in range(count + 1):
                name = f"evolve/{k}" + (f"/replacement/{attempt}" if attempt else "")
                expected_calls.add(name)
                evolution, evolved = _agent(store, name)
                inputs = evolution["inputs"]
                require(
                    evolution["role"] == "evolve"
                    and [t["id"] for t in inputs["attempts"]] == offered
                    and [d["trial_id"] for d in inputs["diagnostics"]] == offered,
                    "evolution history changed",
                )
                if phase_specific:
                    for trace in inputs["attempts"]:
                        key = trace["id"]
                        saved = store.cached("live-trial/" + key, {"key": key})
                        summary = trace["candidate"]
                        require(
                            {**trace, "candidate": saved["candidate"]} == saved
                            and summary.get("proposal_sha256") == digest(canonical(saved["candidate"]))
                            and store.json(summary["proposal_artifact_ref"]) == saved["candidate"],
                            "evolution trace changed: " + key,
                        )
                if distinct:
                    hypothesis = evolved["idea"]["hypothesis"]
                    require(
                        identity(hypothesis) and identity(evolved["idea"]["title"])
                        and inputs.get("duplicate_hypothesis") == previous
                        and (identity(hypothesis) in known) == (attempt < count),
                        "invalid evolution duplicate or replacement",
                    )
                    previous = hypothesis
            if distinct:
                require(plan["proposals"][1]["title"] == evolved["idea"]["title"],
                        "round proposal differs from evolution")
        for j, proposal in enumerate(plan["proposals"]):
            prefix = f"search/{k}/{j}"
            repair_paths = None
            if ranked:
                expected_calls.add(prefix + "/implement")
                request, _ = _agent(store, prefix + "/implement")
                require(request["role"] == "implement", "wrong subset coder: " + prefix)
                idea = request["inputs"]["idea"]
                if proposal["kind"] == "seed":
                    require(
                        (proposal["title"], idea["novelty_score"], idea["hypothesis"]) == next(queue, None)
                        and proposal["title"] == idea["title"],
                        "seed novelty order changed",
                    )
                else:
                    require(
                        idea["novelty_score"] is None and idea["novelty_scope"] == "not_assessed",
                        "unverified evolved novelty score",
                    )
                    if distinct:
                        require(idea["hypothesis"] == evolved["idea"]["hypothesis"],
                                "evolved hypothesis changed before implementation")
                    if protocol.get("search_repair_scope") == "implementation_and_full_handoff":
                        require(request["inputs"]["change_plan"] == evolved["change_plan"],
                                "evolved implementation changed the declared edit plan")
                        repair_paths = evolved["change_plan"]["changed_files"]
            if distinct:
                first = store.cached("live-trial/" + prefix + "/subset/0", {"key": prefix + "/subset/0"})
                require(first and first["idea"] == idea, "screened proposal changed before execution")
            if not evaluate(prefix, "subset", proposal["title"], repair_paths=repair_paths):
                continue
            handoff = prefix + "/full-handoff"
            expected_calls.add(handoff)
            request, change = _agent(store, handoff)
            require(
                request["role"] == "full_set_coder"
                and request["inputs"]["subset_result"]["id"] == history[-1],
                "full-set handoff differs from the screened trial",
            )
            scaling_only = protocol.get("full_set_handoff") == "scaling_only"
            require(
                scaling_only == (request["schema"].get("title") == "PaperScalingHandoff"),
                "full-set handoff protocol differs from the recorded schema",
            )
            if engineered or scaling_only:
                screened = store.cached("live-trial/" + history[-1], {"key": history[-1]})
                require(request["inputs"]["idea"] == screened["idea"], "screened hypothesis changed")
            if scaling_only:
                _verify_scaling_handoff(store, prefix, screened, request, change)
            elif (
                change["action"] == "ScientificChange"
                and trial(handoff + "/rescreen", "subset") != "Good"
            ):
                continue
            if repair_paths is not None and change["action"] != "ReuseSnapshot":
                extra = change["change_plan"]["changed_files"]
                record = store.json(store.get("full-handoff/" + handoff))
                require(
                    record["handoff"]["change_plan"] == change["change_plan"]
                    and set(extra) == {edit["path"] for edit in change["patch"]["edits"]}
                    and sorted(extra) == record["source_proof"]["changed_paths"],
                    "full-set adaptation changed the declared edit plan",
                )
                repair_paths = list(dict.fromkeys(repair_paths + extra))
            evaluate(prefix, "full", repair_paths=repair_paths)
            # A planned evolved proposal need not run if the seed just met the target.
            if len(winners) == config.success_target:
                break
        if len(winners) == config.success_target:
            break
    require(not plans, "unexpected search round after termination")
    if phase_specific:
        # Successful agent responses are distinct from transport retries of the
        # same request. Reject orphaned repairs and extra output-correction turns.
        repairs = store.db.execute("SELECT key FROM calls WHERE key GLOB 'live-agent/search/*/repair*'")
        require({row[0] for row in repairs} == expected_repairs,
                "expected one repair per Engineer decision")
    for prefix in ("live-trial/", "development/"):
        keys = store.db.execute("SELECT key FROM calls WHERE key LIKE ?", (prefix + "search/%",))
        require(
            {row[0].removeprefix(prefix) for row in keys} == set(history),
            "unexpected search execution",
        )
    require(store.get("paper/successes") == successes, "invalid full-set successes")
    if successes:
        expected_calls.add("selection/review")
        request, selection = _agent(store, "selection/review")
        require(
            request["role"] == "selection_review"
            and request["inputs"]["eligible_ids"] == successes
            and [t["id"] for t in request["inputs"]["candidates"]] == successes
            and selection["selected_id"] in successes,
            "selector did not receive all full-set successes",
        )
        if phase_specific:
            from .contracts import SelectionReview
            require(request["inputs"]["candidates"] == [
                store.cached("live-trial/" + key, {"key": key}) for key in successes
            ] and store.get("selection_review")
                and SelectionReview.model_validate(selection).model_dump()
                == store.json(store.get("selection_review")),
                "selector candidates or decision changed")
    if phase_specific:
        # A planned second idea is skipped as soon as a seed meets S. Never
        # accept a stray coder or critic call just because no trial was saved.
        calls = store.db.execute(
            "SELECT key FROM calls WHERE key GLOB 'live-agent/search/*' "
            "OR key GLOB 'live-agent/evolve/*' OR key GLOB 'live-agent/selection/*'"
        )
        actual = {row[0].removeprefix("live-agent/") for row in calls}
        actual.update(row[0].split("/", 1)[1] for row in store.db.execute(
            "SELECT key FROM calls WHERE key GLOB 'validation-rejection/search/*' "
            "OR key GLOB 'validation-rejection/evolve/*' OR key GLOB 'validation-rejection/selection/*'"))
        for name in list(expected_calls):
            accepted = store.get("accepted-agent-output/" + name)
            if accepted:
                correction = store.json(accepted)["correction"]
                require(0 <= correction <= config.agent_output_retries, "unexpected output correction")
                expected_calls.update(f"{name}/output-correction/{i}" for i in range(1, correction + 1))
        require(actual == expected_calls, "unexpected or missing search agent invocation")
    return successes, len(winners)


def _verify_control_review(store, config, control, context):
    """A viable plan and an independent check of executed changes must both pass."""
    from .audit import _agent
    from .contracts import PaperAblationBatch, paper_ablation_schema
    from .paper import AblationFinding

    group, index, _ = control.id.rsplit("/", 2)
    request, plans = _agent(store, group + "/plans")
    require(request["role"] == "ablation_planner", "missing ablation plan")
    schema = PaperAblationBatch if config.workflow.version == 2 else paper_ablation_schema(config.workflow)
    parsed = schema.model_validate(plans)
    require(index.isdigit() and int(index) < len(parsed.plans), "invalid control plan")
    plan = parsed.plans[int(index)]
    request, answer = _agent(store, control.id + "/rules")
    finding = AblationFinding.model_validate(answer)
    record = store.json(context["control_record_ref"])
    require(
        request["role"] == "paper_rules"
        and request["inputs"]["result"] == control.model_dump()
        and request["inputs"]["ablation"]["plan"] == plan.model_dump(exclude={"design_review"})
        and request["inputs"]["ablation"]["source_changes"] == context["changed_paths"]
        and record["plan"] == plan.model_dump()
        and record["execution_review_ref"] == approved_screen(store, control)
        and store.json(record["execution_review_ref"])["decision"] == finding.model_dump()
        and plan.design_review.decision == finding.control_review.decision == "Accept"
        and not (plan.known_confounds or plan.design_review.confounds or finding.control_review.confounds)
        and finding_cleared(answer),
        "ablation design or execution review changed",
    )


def _verify_alignment_inputs(store, config, reviewed, sent, protocol):
    """Independently reconstruct the submitted code and evidence for each review."""
    from ..live.parent_edits import executed_parent_context
    from .audit import _agent, _observation

    selected = _observation(store, reviewed["candidate_id"])
    proposal = executed_proposal(store, selected)
    rules, _ = _agent(store, selected.id + "/rules")
    task = rules["inputs"]["task"]
    paths = protocol.get("editable_source_paths", task.get("editable_files"))
    implementation = executed_parent_context(store, proposal, selected.source_tree_ref, paths)
    implementation["trial_id"] = selected.id
    ledger = store.json(reviewed["ledger_ref"])
    from .alignment_evidence import verify_alignment_evidence
    verify_alignment_evidence(store, ledger, sent,
                              required="research/alignment_evidence.py" in config.implementation)
    history = ledger["research_history"]["entries"].values()
    metrics = {row["observation_id"]: observation_metrics(config, _observation(store, row["observation_id"]))
               for row in history if row["execution_status"] == "success"}
    material = sent["evidence"]
    baseline = store.json(store.get("paper/baseline"))["reproduced"]
    prefix = material[:len(baseline)]
    require(len(prefix) == len(baseline) and {row["phase"]: row for row in prefix} == baseline
            and selected.id in {row["id"] for row in material}
            and all(row["id"] in ledger["observations"]
                    and row == store.json(ledger["observations"][row["id"]]["observation_ref"])
                    for row in material)
            and {row["id"] for row in material if row["status"] == "success"} | metrics.keys()
            == reviewed["observed"].keys(),
            "alignment evidence differs from the committed observations")
    manuscript = sent["authoritative_manuscript"]
    if "research/score_claims.py" in config.implementation:
        from .score_claims import review_error, review_index
        require(reviewed.get("score_review_error") is None and not review_error(store, reviewed),
                "alignment lost its reported measurements")
        require(sent.get("score_numbers") == review_index(manuscript["latex"]), "alignment score index changed")
    require(sent["implementation"] == implementation
            and sent.get("public_sources", {}) == paper_tools.public_source_documents(task)
            and sent["historical_measurements"] == metrics
            and sent["attribution"] == store.json(reviewed["attribution"])
            and sent["manuscript"] == store.json(reviewed["manuscript_ref"])
            and manuscript["latex_ref"] == reviewed["latex_ref"]
            and manuscript["latex"] == store.read(reviewed["latex_ref"]).decode()
            and manuscript["pdf_ref"] == reviewed["pdf_ref"]
            and manuscript["binding"] == store.json(manuscript["manifest_ref"])["writer"]
            and sent["problem"] == config.workflow.paper.model_dump(
                include={"title", "url", "problem", "table", "metric", "direction", "reported_value"}),
            "alignment input differs from the executed source or reviewed evidence")
    return material[len(baseline):]


def _verify_full_set_change(store, config, key, incumbent, feedback):
    """Follow one ablation/meta critique through its single patch and strict comparison."""
    from ..live.evaluation import compare_observations
    from ..live.output_contracts import invocation_scope
    from .audit import _agent, _observation
    from .contracts import FullSetEngineering, ResultComparison
    from .paper import published_comparison

    engineer = key + "/full_set_engineer"
    request, payload = _agent(store, engineer)
    inputs = request["inputs"]
    revision = FullSetEngineering.model_validate(payload)
    scope = invocation_scope(store, "full_set_engineer", inputs, inputs["sources"])
    parent = store.cached("live-trial/" + incumbent, {"key": incumbent})
    proof = store.cached("parent-edit/" + engineer, {
        "parent_ref": revision.patch.parent_source_ref, "patch": revision.patch.model_dump(),
    })
    trial = store.cached("live-trial/" + key, {"key": key})
    result = _observation(store, key)
    require(
        request["role"] == "full_set_engineer"
        and request["schema"] == FullSetEngineering.model_json_schema()
        and parent and inputs["incumbent"] == parent and inputs["feedback"] == feedback
        and revision.revises(parent["idea"])
        and inputs["reference_contract"] == scope.prompt()
        and set(revision.idea.evidence_ids) <= set(scope.evidence_ids)
        and set(revision.idea.source_ids) <= set(scope.source_ids)
        and proof and proof["parent_trial_id"] == inputs["parent"]["trial_id"] == incumbent
        and proof["change_plan"] == revision.change_plan.model_dump()
        and trial and trial["id"] == result.id == key and result.phase == "full"
        and trial["parents"] == [incumbent] and trial["idea"] == revision.idea.model_dump()
        and trial["candidate"] == store.json(proof["candidate_ref"])
        and trial["result"] == result.model_dump()
        and not any(store.get("request/" + key + "/" + part) for part in ("revision", "implement", "critic")),
        "full-set engineering handoff changed: " + key,
    )
    if result.status == "success":
        require(
            executed_proposal(store, result).model_dump() == trial["candidate"]
            and proof["candidate_source_ref"] == result.source_tree_ref,
            "executed full-set patch changed: " + key,
        )
        rules, answer = _agent(store, key + "/rules")
        require(
            rules["role"] == "paper_rules" and rules["inputs"]["result"] == trial["result"]
            and store.json(store.get("paper/rules/" + key))["decision"] == answer,
            "full-set rule check changed: " + key,
        )
    comparison_key = key + "/result_comparison"
    if result.status != "success" or not approved_screen(store, result):
        require(trial["decision"]["decision"] == "Bad" and not store.get("request/" + comparison_key),
                "invalid revision reached result comparison")
        return incumbent
    request, payload = _agent(store, comparison_key)
    inputs = request["inputs"]
    verdict = ResultComparison.model_validate(payload)
    measured = store.json(store.get("paper/baseline"))["reproduced"].get("full")
    reference = compare_observations(config, result, _observation(store, measured["id"])) if measured else None
    gain = compare_observations(config, result, _observation(store, incumbent))
    frozen = published_comparison(
        config, result, reference, synthetic=store.get("live_backend", {}).get("synthetic") is True
    )
    improved = gain["valid"] and frozen["improved"] and gain.get("delta", 0) > 0
    if config.workflow.version == 2:
        expected = {**gain, "baseline_guardrails": frozen, "improved": improved}
        require(canonical(inputs.get("comparison")) == canonical(expected),
                "full-set comparison differs from measured results: " + key)
    promote = verdict.decision == "Good" and inputs["comparison"]["improved"]
    require(
        request["role"] == "result_comparison" and request["schema"] == ResultComparison.model_json_schema()
        and inputs["can_engineer"] is False and inputs["incumbent_result"] == parent["result"]
        and inputs["incumbent_idea"] == parent["idea"] and inputs["idea"] == trial["idea"]
        and inputs["candidate"] == trial["candidate"] and inputs["change_plan"] == proof["change_plan"]
        and inputs["feedback"] == {k: v for k, v in feedback.items() if k != "evidence"}
        and inputs["evidence"]["observation"] == trial["result"]
        and trial["decision"]["decision"] == ("Good" if promote else "Bad"),
        "full-set result comparison changed: " + key,
    )
    require(not promote or improved, "full-set promotion without strict improvement: " + key)
    return key if promote else incumbent


def _check_selected_control(store, key, plan, matched, control, record):
    """Reconcile each planned edit, executed arm and §4.2 specification decision."""
    from .audit import _agent
    from .paper import AblationCompliance

    code, _ = _agent(store, key + "/code")
    edit = store.db.execute("SELECT output_ref FROM calls WHERE key=?",
                            ("parent-edit/" + key + "/code",)).fetchone()
    proof = store.json(edit[0]) if edit else {}
    design = store.json(store.get("ablation-design/" + key))
    require(
        code["role"] == "ablation_coder" and code["inputs"]["ablation_plan"] == plan.model_dump()
        and proof.get("parent_trial_id") == matched.id
        and proof["parent_source_ref"] == matched.source_tree_ref
        and proof["candidate_source_ref"] == control.source_tree_ref
        and proof["changed_paths"] == sorted(plan.changed_files) == design["source_changes"]
        and design["plan"] == plan.model_dump()
        and design["critic_key"] == key.rsplit("/", 1)[0] + "/critique"
        and record == {**design, "matched": matched.model_dump(), "control": control.model_dump(),
                       "shared_matched_execution": matched.id},
        "selected ablation differs from its executed edit",
    )
    ref = store.get("paper/rules/" + control.id)
    require(ref == design["execution_review_ref"], "ablation specification reference changed")
    if control.status != "success":
        require(not ref and design["specification_passed"] is False, "unmeasured ablation passed screening")
        return True, None
    request, answer = _agent(store, control.id + "/rules")
    passed = approved_screen(store, control) is not None
    inputs = request["inputs"]
    require(
        ref and request["role"] == "paper_rules" and inputs["purpose"] == "ablation"
        and request["schema"] == AblationCompliance.model_json_schema()
        and inputs["candidate"] == executed_proposal(store, control).model_dump()
        and inputs["result"] == control.model_dump()
        and inputs["ablation"]["plan"] == plan.model_dump(exclude={"design_review"})
        and inputs["ablation"]["source_changes"] == design["source_changes"]
        and inputs["ablation"]["reference_source_ref"] == matched.source_tree_ref
        and store.json(ref)["decision"] == answer
        and design["specification_passed"] is passed,
        "ablation task specification check changed",
    )
    diagnostic = ({"design": design, "confounds": plan.known_confounds}
                  if passed and plan.known_confounds else None)
    return passed, diagnostic


def _verify_ablation_reference(store, config, stage, incumbent, *, prior=None):
    """Check all controls against this cycle's selected execution, even before a revision."""
    from .audit import _agent, _observation
    from .contracts import PaperAblationBatch, paper_ablation_schema

    request, output = _agent(store, stage + "/plans")
    best = request["inputs"]["incumbent"]
    require(
        request["role"] == "ablation_planner" and best["id"] == incumbent,
        "ablation plan used a different incumbent",
    )
    matched = ablation_reference(store, config, best)
    require(
        not store.db.execute("SELECT 1 FROM live_operations WHERE key=?",
                             ("experiment/" + stage + "/matched",)).fetchone()
        and not store.get("request/" + stage + "/matched/rules"),
        "duplicate full-set ablation reference",
    )
    protocol = store.json(store.get("paper/protocol"))
    aggregate = config.workflow.version == 2 and protocol.get("control_review") == "ablation_critic"
    schema = (PaperAblationBatch if config.workflow.version == 2 and not aggregate
              else paper_ablation_schema(config.workflow))
    if prior is not None:
        from .isolation import IsolationBatch, repair_inputs, validate_batch
        from ..live.output_contracts import AgentOutputError
        schema = IsolationBatch
        problem = config.workflow.paper.model_dump(
            include={"title", "url", "problem", "table", "metric", "direction", "reported_value"})
        expected = repair_inputs(store, best, prior[1], problem)
        require(aggregate and canonical(best) == canonical(
            store.cached("live-trial/" + incumbent, {"key": incumbent}))
            and all(request["inputs"].get(k) == v for k, v in expected.items())
            and set(request["inputs"]) <= set(expected) | {"instruction", "reference_contract", "output_correction"},
            "isolation planning changed")
        try:
            validate_batch(schema.model_validate(output), expected["diagnostic_plans"])
        except (ValueError, AgentOutputError) as error:
            raise IntegrityError("Invalid isolation batch") from error
    require(request["schema"] == schema.model_json_schema() or config.workflow.version != 2,
            "ablation plan recommendation or schema changed")
    plans = schema.model_validate(output).plans
    if config.workflow.version == 2:
        count = len(plans) if aggregate else sum(plan.design_review.decision != "Reject" for plan in plans)
        require(
            "max_plans" not in request["inputs"]
            and (prior is not None or request["inputs"].get("recommended_plans") == config.workflow.max_ablation_plans),
            "ablation plan recommendation or schema changed",
        )
        per_control = 3 if protocol.get("execution") == "agent_tool" else 2
        for part, calls, runs in (("planning", 1, 0), ("execution", per_control * count + 1, count)):
            key = f"{stage}/{part}"
            ref = store.get("research-admission/" + key)
            if part == "execution" and not count:
                require(not ref, "unexpected ablation admission for rejected plans")
                continue
            block = store.json(ref) if ref else {}
            require(
                block.get("key") == key and block.get("status") == "admitted"
                and block.get("required_model_calls") == calls and block.get("required_experiments") == runs,
                "ablation admission differs from the executable plans",
            )
    controls, diagnostics = [], {}
    for index, plan in enumerate(plans):
        if not aggregate and plan.design_review.decision == "Reject":
            continue
        key = f"{stage}/{index}"
        control = _observation(store, key + "/control")
        record = store.cached("control/" + key, {"plan": plan.model_dump()})
        require(
            record and record["shared_matched_execution"] == incumbent
            and record["matched"] == matched.model_dump()
            and record["control"] == control.model_dump()
            and control.id == key + "/control" and control.phase == "full"
            and control.protocol_ref == matched.protocol_ref
            and control.protocol_hash == matched.protocol_hash,
            "ablation control differs from the selected full-set execution",
        )
        if aggregate:
            include, diagnostic = _check_selected_control(store, key, plan, matched, control, record)
            if prior is not None and include and control.status == "success":
                from .isolation import duplicate_confounds
                repeated = duplicate_confounds(store, control, [*prior[0], *controls])
                if repeated:
                    design = store.json(store.get("ablation-design/" + key))
                    diagnostic = {"design": design, "confounds": plan.known_confounds + repeated}
            if include:
                controls.append(record["control"])
            if diagnostic:
                diagnostics[control.id] = diagnostic
            continue
        if record["review"]["decision"] != "Reject":
            controls.append(record["control"])
        if (config.workflow.version == 2 and control.status == "success"
                and record["review"]["decision"] == "DiagnosticOnly"):
            screen = approved_screen(store, control)
            check, finding = _agent(store, control.id + "/rules")
            require(
                screen and screen == record["execution_review_ref"]
                and check["role"] == "paper_rules" and check["inputs"]["result"] == record["control"]
                and store.json(screen)["decision"] == finding
                and finding["control_review"]["decision"] != "Reject"
                and store.json(store.get("ablation-design/" + key))["review"] == record["review"],
                "diagnostic ablation lacks an approved execution",
            )
            diagnostics[control.id] = record["review"]
    return controls, diagnostics


def _verify_removal_losses(store, config, incumbent, controls, diagnostics, inputs):
    """Recover each signed difference from the selected run and the executed removal."""
    from .audit import _observation

    spec = config.development
    reference = observation_metrics(spec, _observation(store, incumbent))
    expected = {}
    for row in controls:
        key = row["id"]
        if row["status"] != "success" or key in diagnostics:
            continue
        removed = observation_metrics(spec, _observation(store, key))
        differences = {}
        for name, rule in metric_specs(spec).items():
            delta = reference[name] - removed[name]
            require(math.isfinite(delta), "non-finite ablation difference")
            differences[name] = -delta if rule.direction == "minimize" else delta
        expected[key] = {
            "design": store.json(store.get("ablation-design/" + key.removesuffix("/control"))),
            "removal_loss": differences[spec.metric],
            "removal_loss_by_metric": differences,
        }
    eligible = {k: v for k, v in expected.items() if v["removal_loss"] > 0}
    require(canonical(inputs.get("measured_controls")) == canonical(expected)
            and canonical(inputs.get("eligible_controls")) == canonical(eligible),
            "ablation critique differs from measured removal losses")


def _verify_critique(store, config, stage, incumbent, controls, diagnostics, protocol, reuse):
    from .audit import _agent

    ref = store.get("paper/attribution/" + stage)
    require(ref, "missing ablation critique")
    request, critique = _agent(store, stage + "/critique")
    record = store.json(ref)
    require(
        request["role"] == "paper_attribution" and record["judgment"] == critique
        and record["candidate_id"] == request["inputs"]["candidate"]["id"] == incumbent
        and (not reuse or request["inputs"]["observations"] == controls),
        "ablation critique used a different incumbent",
    )
    if config.workflow.version == 2:
        inputs = request["inputs"]
        if protocol.get("control_review") == "ablation_critic":
            require(reuse and canonical(inputs["candidate"]) == canonical(
                store.cached("live-trial/" + incumbent, {"key": incumbent})
            ), "ablation critique used a different incumbent trial")
            _verify_removal_losses(store, config, incumbent, controls, diagnostics, inputs)
        require(
            inputs.get("diagnostic_controls", {}) == record.get("diagnostic_controls", {}) == diagnostics
            and canonical(inputs["measured_controls"]) == canonical(record["measured_controls"])
            and canonical(inputs["eligible_controls"]) == canonical(record["eligible_controls"])
            and not diagnostics.keys() & (inputs["measured_controls"].keys()
                                          | inputs["eligible_controls"].keys())
            and set(critique["supporting_control_ids"]) <= inputs["eligible_controls"].keys(),
            "diagnostic controls changed or were used for attribution",
        )
    if stage.endswith("/isolation"):
        from .isolation import review_context
        require(all(request["inputs"].get(k) == v for k, v in review_context(store, controls).items()),
                "isolation review differs from the executed edits")
    require(record["critic_key"] == stage + "/critique", "wrong attribution critic")
    return request, critique


def _verify_full_set_refinements(store, config, outcome):
    """Replay only the changes authorized by the recorded ablation and meta decisions."""
    from .audit import _agent

    _, selection = _agent(store, "selection/review")
    incumbent = selection["selected_id"]
    previous = None
    changes = set()
    repairs = set()
    descriptive = set()
    protocol = store.json(store.get("paper/protocol"))
    reuse = protocol.get("ablation_reference") == "selected_full_observation"
    for method in range(config.meta_refinements + 1):
        prefix = f"method/{method}"
        reason = "refinement_limit"
        for cycle in range(config.ablation_refinements + 1):
            stage = f"{prefix}/ablation/{cycle}"
            controls, diagnostics = [], {}
            if reuse:
                controls, diagnostics = _verify_ablation_reference(store, config, stage, incumbent)
            ref = store.get("paper/attribution/" + stage)
            if not ref:
                require(not diagnostics, "missing review of diagnostic ablations")
                if protocol.get("control_review") == "ablation_critic":
                    require(not any(c["status"] == "success" for c in controls),
                            "missing critique of compliant ablation results")
                supported = False
                break
            request, critique = _verify_critique(
                store, config, stage, incumbent, controls, diagnostics, protocol, reuse)
            supported = critique["decision"] != "Reject" and bool(critique["supporting_control_ids"])
            if critique["decision"] != "Refine" or cycle == config.ablation_refinements:
                break
            key = stage + "/revision"
            changes.add(key)
            incumbent = _verify_full_set_change(store, config, key, incumbent, {
                "critique": critique, "evidence": request["inputs"]["observations"],
            })
            if incumbent != key:
                reason = "revision_not_promoted"
                repair = stage + "/isolation"
                if (not supported and diagnostics and not request["inputs"]["measured_controls"]
                        and protocol.get("control_review") == "ablation_critic"
                        and store.get("request/" + repair + "/plans")):
                    repairs.add(repair)
                    extra, findings = _verify_ablation_reference(
                        store, config, repair, incumbent, prior=(controls, diagnostics))
                    if extra:
                        controls = [*controls, *extra]
                        ref = store.get("paper/attribution/" + repair)
                        request, critique = _verify_critique(store, config, repair, incumbent,
                            controls, {**diagnostics, **findings}, protocol, reuse)
                        supported = critique["decision"] != "Reject" and bool(critique["supporting_control_ids"])
                    else:
                        require(not store.get("paper/attribution/" + repair), "empty isolation review")
                break
        route_key = "paper/descriptive/" + prefix
        route = store.get(route_key)
        if route is not None:
            from .draft_handoff import handoff
            require(ref and config.workflow.version == 2 and reuse
                    and protocol.get("control_review") == "ablation_critic"
                    and critique["decision"] == "Refine" and not critique["supporting_control_ids"]
                    and (request["inputs"]["measured_controls"] or request["inputs"].get("diagnostic_controls"))
                    and route == handoff(incumbent, ref, reason, (c["id"] for c in controls)),
                    "invalid descriptive draft handoff")
            descriptive.add(route_key)
        if not supported and route is None:
            require(outcome == "unsupported_contribution" or (
                previous and store.get("paper/meta_rollback", {}).get("cycle") == method
            ), "missing full-set attribution or rollback")
            incumbent = previous
            break
        request, verdict = _agent(store, prefix + "/meta")
        require(request["role"] == "paper_meta", "missing meta decision")
        if protocol.get("submission") == "reviewed_manuscript":
            sent = request["inputs"]
            require(set(sent) == {"instruction", "manuscript", "authoritative_manuscript",
                                  "review", "scholarpeer_ref"}, "unexpected meta-review input")
            post_meta = protocol.get("integrity_stage") == "after_meta"
            record = "paper/meta_submission/" if post_meta else "paper/meta_integrity/"
            reviewed = store.json(store.get(record + prefix + "/meta"))
            require(reviewed["candidate_id"] == incumbent
                    and store.json(reviewed["manuscript_ref"]) == sent["manuscript"]
                    and reviewed["latex_ref"] == sent["authoritative_manuscript"]["latex_ref"]
                    and reviewed["pdf_ref"] == sent["authoritative_manuscript"]["pdf_ref"],
                    "meta-review does not identify the reviewed implementation")
            if route is not None:
                require(reviewed.get("attribution") == ref
                        and set(route["control_ids"]) <= set(reviewed["evidence_ids"]),
                        "descriptive review lost the critique or controls")
            if post_meta:
                from .audit import _observation
                ledger = store.json(reviewed["ledger_ref"])
                ids = reviewed["evidence_ids"]
                evidence = [_observation(store, name).model_dump(mode="json") for name in ids]
                require(incumbent in ids and all(
                    row["id"] in ledger["observations"] and canonical(row) == canonical(
                        store.json(ledger["observations"][row["id"]]["observation_ref"]))
                    for row in evidence), "meta-review evidence differs from the original observations")
            else:
                aligned, _ = _agent(store, reviewed["alignment_key"])
                require(aligned["role"] == "paper_alignment", "missing code alignment")
                evidence = _verify_alignment_inputs(store, config, reviewed, aligned["inputs"], protocol)
        else:
            evidence = request["inputs"]["evidence"]
        if verdict["decision"] == "Accept" or method == config.meta_refinements:
            break
        key = f"meta/{method}"
        changes.add(key)
        previous = incumbent
        incumbent = _verify_full_set_change(store, config, key, incumbent, {
            "meta": {"decision": "ReviseMethod", "reason": verdict["reason"]},
            "evidence": evidence,
        })
        if incumbent != key:
            break
    actual = {row[0].removeprefix("live-trial/") for row in store.db.execute(
        "SELECT key FROM calls WHERE key LIKE 'live-trial/method/%' OR key LIKE 'live-trial/meta/%'"
    )}
    require(actual == changes, "unexpected full-set engineering trial")
    recorded = {row[0].removeprefix("request/").removesuffix("/plans") for row in store.db.execute(
        "SELECT key FROM metadata WHERE key GLOB 'request/method/*/isolation/plans'"
    )}
    require(recorded == repairs, "unexpected isolation repair")
    require({row[0] for row in store.db.execute(
        "SELECT key FROM metadata WHERE key GLOB 'paper/descriptive/*'"
    )} == descriptive, "unexpected descriptive handoff")
    if outcome == "development_improvement":
        require((store.get("paper/result") or store.get("live_frozen"))["best"]["id"] == incumbent, "wrong full-set incumbent")
    return len(changes)


def verify_paper(store, config):
    """Reconcile committed calls, data, comparisons and review evidence without networking."""
    from .audit import _agent, _observation

    if config.workflow.profile != PAPER_PROFILE:
        return []
    state = store.get("live_state", {})
    outcome = state.get("outcome")
    if state.get("status") != "complete" or outcome not in {
        "development_improvement",
        "unsupported_contribution",
        "no_successful_idea",
    }:
        return []
    protocol = store.json(store.get("paper/protocol"))
    problem = config.workflow.paper
    synthetic = store.get("live_backend", {}).get("synthetic") is True
    require(
        protocol.get("synthetic") is synthetic
        and protocol.get("coding_harness") == ("synthetic" if synthetic else paper_tools.VERSION),
        "wrong coding harness",
    )
    require(
        protocol["problem"] == problem.model_dump()
        and protocol["model"] == config.model
        and protocol["effort"] == "max"
        and protocol["scholarpeer"]["templates_sha256"] == BUNDLE_SHA256
        and protocol["scholarpeer"]["review_cutoff"] == problem.review_cutoff,
        "protocol or model changed",
    )
    if "research/agent_execution.py" in config.implementation:
        require(protocol.get("execution") == ("synthetic" if synthetic else "agent_tool")
                and protocol.get("integrity_stage") == "after_meta"
                and protocol.get("posthoc_score_verification") == "separate"
                and protocol.get("evaluation") == ("synthetic" if synthetic else "original_benchmark_grid"),
                "altered ScientistTwo benchmark or audit protocol")
        if not synthetic:
            from ..live.benchmark_grid import require_paper_grid
            require_paper_grid(config)
    successes, success_count = _verify_search(store, config)
    if synthetic:
        # The synthetic transport has no paid tool receipts, but its sealed
        # drafts and any pre-binding citation edits still need reconciliation.
        from ..integrations.paperorchestra.controller_writer import verify_writer_tool_routes
        verify_writer_tool_routes(store)
    report = {
        "outcome": outcome,
        "full_good": success_count,
        "full_good_trials": len(successes),
        "coding_harness": protocol["coding_harness"],
        "verified_tool_calls": 0 if synthetic else _verify_tool_calls(store, config),
        "input_id": problem.benchmark_id,
        "search_provider": problem.search_provider,
    }
    if outcome == "no_successful_idea":
        require(
            not successes
            and not store.get("live_frozen")
            and not store.get("research_manuscript")
            and not store.get("selection_review"),
            "invalid negative path",
        )
        return [report]
    require(successes, "missing successful search")
    if protocol.get("full_set_refinement") == "single_engineer_result_comparison":
        report["full_set_refinements"] = _verify_full_set_refinements(store, config, outcome)
    if outcome == "unsupported_contribution":
        return [report]

    if protocol.get("integrity_stage") == "after_meta":
        completion = store.get("paper/result")
        require(completion and not store.get("live_frozen") and not store.get("live_final")
                and completion["bundle_ref"] == store.get("research_final_bundle")
                and completion["reviewed_bundle_ref"] == store.json(
                    store.get("paper/current_integrity"))["reviewed_bundle_ref"],
                "full benchmark result does not identify both manuscript versions")
        frozen = completion["best"]
    else:
        frozen = store.get("live_frozen")["best"]
    selected_id = frozen["id"]
    selected = _observation(store, selected_id)
    record = store.json(store.get("paper/baseline"))
    require(record["published"] == problem.model_dump(), "altered published reference")
    measured = record["reproduced"]
    baseline = _observation(store, (measured.get("full") or measured["subset"])["id"])
    for phase, row in measured.items():
        obs = _observation(store, row["id"])
        require(phase == obs.phase and canonical(obs) == canonical(row), "altered measured reference")
    sign = 1 if problem.direction == "maximize" else -1
    require(
        selected.phase == "full"
        and sign * (selected.value - problem.reported_value) > 0
        and canonical(selected) == canonical(frozen["result"]),
        "full-set comparison changed",
    )
    if protocol.get("evaluation") == "original_benchmark_grid":
        from ..live.benchmark_grid import require_paper_grid, verify_observation
        verify_observation(config, selected, require_paper_grid(config, verify_files=False))
    integrity = store.json(store.get("paper/current_integrity"))
    bundle = store.json(store.get("research_manuscript_bundle"))
    if protocol.get("submission") == "reviewed_manuscript":
        summary = store.json(store.get("live_summary_ref"))
        require(store.get("research_final_bundle") == store.get("research_manuscript_bundle")
                and summary.get("research_manuscript") == {
                    "bundle_ref": store.get("research_manuscript_bundle"), **bundle
                }, "reported submission differs from the reviewed manuscript")
    require(
        bundle["ledger_ref"] == integrity.get("ledger_ref")
        and store.json(bundle["manifest_ref"])["ledger_ref"] == bundle["ledger_ref"],
        "paper evidence ledger changed",
    )
    ledger = store.json(bundle["ledger_ref"])
    verify_evidence_ledger(store, ledger)
    entries = ledger["entries"]
    if config.workflow.version == 2:
        require(("full" in measured) == any(rule.max_degradation is not None
                                            for rule in metric_specs(config).values()),
                "relative guardrail reference differs from the declared metrics")
    if ("full" not in measured or config.workflow.version == 2
            or PUBLISHED_TARGET in entries):
        target = entries.get(PUBLISHED_TARGET, {})
        require(
            target.get("value") == problem.reported_value
            and entries.get(target.get("selected_full_id"), {}).get("observation_id") == selected_id
            and entries.get(target.get("reproduced_subset_id"), {}).get("observation_id") == measured["subset"]["id"]
            and ("full" not in measured or
                 entries.get(target.get("reproduced_full_id"), {}).get("observation_id") == measured["full"]["id"]),
            "manuscript and selected method comparison differ",
        )
    measured = {k for k, v in ledger["observations"].items() if v["status"] == "success"}
    legacy = "observed" not in integrity and "reexecuted" in integrity
    observed = integrity["reexecuted"] if legacy else integrity.get("observed", {})
    require(
        measured == observed.keys() == integrity.get("screens", {}).keys(),
        "incomplete measurement screening or replay",
    )
    attribution = store.json(integrity["attribution"])
    require(
        integrity["candidate_id"] == attribution["candidate_id"] == selected_id,
        "attribution bound to a different candidate",
    )
    if protocol.get("reference_review") == "retrieved_bibliography":
        judgment_request, judgment = _agent(store, attribution["critic_key"])
        inputs = judgment_request["inputs"]
        require(
            judgment_request["role"] == "paper_attribution"
            and judgment == attribution["judgment"]
            and inputs["candidate"]["id"] == selected_id
            and inputs["eligible_controls"] == attribution["eligible_controls"]
            and inputs["measured_controls"] == attribution["measured_controls"],
            "attribution differs from the committed reviewer",
        )
    controls = attribution["judgment"]["supporting_control_ids"]
    if not controls:
        stage = attribution["critic_key"].removesuffix("/critique")
        prefix = stage.partition("/ablation/")[0]
        route = store.get("paper/descriptive/" + prefix) or {}
        require(protocol.get("full_set_refinement") == "single_engineer_result_comparison"
                and route.get("attribution_ref") == integrity["attribution"]
                and route.get("candidate_id") == selected_id
                and attribution["judgment"]["decision"] == "Refine"
                and set(route["control_ids"]) <= ledger["observations"].keys()
                and not any(c["attribution_restriction"]["isolated_component"] == "eligible_for_review"
                            for c in ledger["control_context"] if c["control_id"] in route["control_ids"]),
                "missing verified descriptive handoff or unsupported mechanism")
        report["attribution_scope"] = "descriptive_only"
    require(set(controls) <= attribution["eligible_controls"].keys(), "no supported mechanism")
    for identifier in controls:
        group, _, _ = identifier.rsplit("/", 2)
        matched = (selected if protocol.get("ablation_reference") == "selected_full_observation"
                   else _observation(store, group + "/matched"))
        control = _observation(store, identifier)
        context = next(
            (
                c
                for c in ledger["control_context"]
                if c["control_id"] == identifier and c["matched_id"] == matched.id
            ),
            None,
        )
        require(
            context is not None
            and context["attribution_restriction"]["isolated_component"] == "eligible_for_review"
            and matched.id in measured
            and identifier in measured
            and matched.code_ref == selected.code_ref
            and matched.protocol_hash == selected.protocol_hash
            and control.protocol_hash == matched.protocol_hash
            and sign * (matched.value - control.value) > 0,
            "control comparison changed",
        )
        if protocol.get("control_review") == "planner_and_executed_source":
            _verify_control_review(store, config, control, context)
        elif protocol.get("control_review") == "ablation_critic":
            require(context.get("critic_key") == attribution["critic_key"]
                    and context["review"]["decision"] == "Accept"
                    and context["review"]["reason"] == attribution["judgment"]["reason"]
                    and not context["known_confounds"], "control differs from the ablation critic")
    compliance = store.json(integrity["specification"])
    require(
        finding_cleared(compliance["decision"])
        and compliance["code_ref"] == selected.code_ref
        and compliance["observation_id"] == selected_id,
        "rule check changed",
    )
    require(
        finding_cleared(integrity["alignment"]) and integrity["mechanical_status"] == "pass",
        "alignment or mechanical check failed",
    )
    citations = integrity["citations"]
    if protocol.get("reference_review") == "retrieved_bibliography":
        latex = store.read(bundle["latex_ref"]).decode()
        bibliography = store.read(bundle["bibliography_ref"]).decode()
        from ..integrations.paperorchestra.citations import compiled_bibliography
        writer = store.json(bundle["manifest_ref"])["writer"]
        compiled_keys, _ = compiled_bibliography(store.json(writer["runtime_ref"]), ledger)
        packet = reference_packet(latex, bibliography, ledger["sources"], compiled_keys)
        review_request, review = _agent(store, citations["review_key"])
        alignment_request, alignment = _agent(store, integrity["alignment_key"])
        review_input = review_request["inputs"]
        alignment_input = alignment_request["inputs"]
        if protocol.get("submission") == "reviewed_manuscript":
            _verify_alignment_inputs(store, config, integrity, alignment_input, protocol)
        require(
            review_request["role"] == "paper_references"
            and review == citations["review"] and finding_cleared(review)
            and sorted(review["checked_keys"]) == packet["cited_keys"]
            and review_input["latex"] == latex
            and all(review_input[k] == v for k, v in packet.items())
            and review_input["lookup"] == {k: citations[k] for k in ("verified", "corrections", "cited_count")}
            and sorted(row["key"] for row in citations["verified"]) == packet["cited_keys"]
            and alignment_request["role"] == "paper_alignment"
            and alignment == integrity["alignment"]
            and alignment_input["citations"] == citations
            and alignment_input["authoritative_manuscript"]["latex"] == latex
            and alignment_input["published_target"] == ledger["entries"].get(PUBLISHED_TARGET)
            and alignment_input["problem"]["reported_value"] == problem.reported_value,
            "reference review or method-code alignment differs from the committed manuscript",
        )
    require(
        not citations["corrections"]
        and citations["cited_count"]
        and citations["cited_count"] == len(citations["verified"]),
        "incomplete citation checks",
    )
    require(
        {selected_id, baseline.id, *controls} <= observed.keys(),
        "missing experiment observation",
    )
    for obs_id, ref in observed.items():
        check = store.json(ref)
        original = _observation(store, obs_id)
        screen = approved_screen(store, original)
        require(
            bool(screen)
            and screen == integrity["screens"][obs_id]
            and (obs_id != selected_id or screen == integrity["specification"]),
            "missing approved specification check for " + obs_id,
        )
        request, decision = _agent(store, obs_id + "/rules")
        require(
            request["role"] == "paper_rules"
            and decision == store.json(screen)["decision"]
            and canonical(request["inputs"]["result"]) == canonical(original)
            and canonical(request["inputs"]["candidate"])
            == canonical(executed_proposal(store, original)),
            "specification check differs from the reviewed execution",
        )
        if not legacy:
            require(original.phase != "final" and original.status == "success"
                    and canonical(check) == canonical(original), "execution identity mismatch")
            continue
        rerun = _observation(store, store.json(check["repeat"])["id"])
        require(
            rerun.id == "paper-recheck/" + digest(canonical(original))
            and original.status == rerun.status == "success"
            and original.phase == rerun.phase != "final"
            and original.protocol_hash == rerun.protocol_hash
            and original.code_ref == rerun.code_ref
            and original.source_tree_ref == rerun.source_tree_ref
            and check["passed"]
            and canonical(store.json(check["original"])) == canonical(original)
            and canonical(store.json(check["repeat"])) == canonical(rerun),
            "re-execution identity mismatch",
        )
        a, b = (observation_metrics(config, v) for v in (original, rerun))
        require(
            all(abs(a[k] - b[k]) <= m.tolerance for k, m in metric_specs(config).items()),
            "re-execution metrics changed",
        )
    require(
        integrity["latex_ref"] == bundle["latex_ref"]
        and integrity["pdf_ref"] == bundle["pdf_ref"]
        and integrity["manuscript_ref"] == store.get("research_manuscript"),
        "submission changed",
    )
    from . import score_replay
    if protocol.get("posthoc_score_verification") == "separate":
        receipt = store.get("paper/score_replay")
        completion = store.get("paper/posthoc-complete")
        status = store.get("paper/posthoc-status", "not_run")
        if receipt:
            report["verified_score_replays"] = score_replay.verify(store, config, integrity)
            require(status in {"running", "failed", "pass"} and completion in (None, receipt)
                    and (status != "pass" or completion == receipt),
                    "Missing post-hoc completion or changed receipt")
        else:
            require(not completion and status in {"not_run", "running", "failed"},
                    "Missing post-hoc score verification")
            report["verified_score_replays"] = 0
        report["posthoc_score_verification"] = status
        from .coe import assess
        report.update(assess(store, report["verified_score_replays"]))
    elif protocol.get("score_replay") == score_replay.POLICY:
        report["verified_score_replays"] = score_replay.verify(store, config, integrity)
    elif store.get("paper/score_replay") or "score_replay" in protocol:
        raise IntegrityError("Unknown score verification policy")
    else:
        report["verified_score_replays"] = len(observed) if legacy else 0
    target = problem.reported_value
    gain = None if target == 0 else sign * 100 * (selected.value - target) / abs(target)
    if legacy:
        table = store.json(store.get("paper/table_summary"))
        require(
            table["candidate_id"] == selected_id
            and len(table["readings"]) == 10
            and table["latex_ref"] == integrity["latex_ref"] == bundle["latex_ref"]
            and integrity["pdf_ref"] == bundle["pdf_ref"]
            and integrity["manuscript_ref"] == store.get("research_manuscript"),
            "table or submission changed",
        )
        latex = store.read(table["latex_ref"]).decode()
        gains = []
        for i, raw in enumerate(table["readings"]):
            request, response = _agent(store, f"paper/tables/{i}")
            v = TableReading.model_validate(raw)
            require(
                response == raw
                and request["inputs"]["latex"] == latex
                and v.table_evidence in latex
                and v.metric == problem.metric
                and v.baseline != 0
                and math.isclose(v.baseline, baseline.value, rel_tol=1e-3, abs_tol=1e-6)
                and math.isclose(v.proposed, selected.value, rel_tol=1e-3, abs_tol=1e-6),
                "unbound table reading",
            )
            gains.append(100 * sign * (v.proposed - v.baseline) / abs(v.baseline))
        require(math.isclose(fmean(gains), table["gain_percent"]), "changed gain estimate")
        gain = fmean(gains)
    review = store.json(store.get("live_review"))
    require(store.json(review["review_ref"])["score"] == review["score"], "score changed")
    report.update(
        gain_percent=gain,
        gain_source=("legacy_table_readings" if legacy else
                     "benchmark_grid_vs_published" if protocol.get("evaluation") == "original_benchmark_grid"
                     else "synthetic" if synthetic else "measured_development_vs_published"),
        internal_score=review["score"],
        verified_reviews=verify_reviews(store, config),
        pdf_sha256=Path(integrity["pdf_ref"]).stem,
        checked_sources=citations["cited_count"],
    )
    from .stanford.jobs import check_attached

    if status := check_attached(store, report["pdf_sha256"]):
        report["stanford"] = status
    return [report]


def collect(root):
    """Read a finished campaign without dispatching any model, search or container."""
    if not (root / "campaign.sqlite").is_file():
        raise ValueError("Expected campaign.sqlite in every input run")
    with closing(Store(root)) as store:
        config = LiveSpec.model_validate(store.json(store.get("live_spec_ref")))
        if not config.workflow.paper or not config.workflow.paper.benchmark_id:
            raise ValueError("Every campaign must identify a benchmark paper")
        if store.get("live_backend", {}).get("synthetic") is not False:
            raise ValueError("Synthetic experiments cannot be counted in the paper benchmark")
        if store.verify():
            raise IntegrityError("Campaign files failed content verification")
        results = verify_paper(store, config)
        return (
            results[0]
            if results
            else {
                "input_id": config.workflow.paper.benchmark_id,
                "outcome": "incomplete",
                "search_provider": config.workflow.paper.search_provider,
            }
        )


def summarize(rows, reviews=()):
    from .h100 import IDS, VENUES

    rows = list(rows)
    h100 = any(row["input_id"] in IDS for row in rows)
    if h100 and any(row["input_id"] not in IDS for row in rows):
        raise ValueError("Summarize H100 topics separately from Appendix A.1")
    roster = IDS if h100 else benchmark_titles()
    venues = VENUES if h100 else ("neurips25", "iclr26", "icml26")
    prefix = "h100-" if h100 else ""
    runs = {}
    for row in rows:
        identifier = row["input_id"]
        if identifier not in roster or identifier in runs:
            raise ValueError("Duplicate or unknown input paper")
        runs[identifier] = row
    providers = {row.get("search_provider", "unspecified") for row in runs.values()}
    if len(providers) > 1:
        raise ValueError("Summarize different search providers separately")
    successes = {k: v for k, v in runs.items() if v["outcome"] == "development_improvement"}
    external, decisions, estimates = {}, {}, {}
    websites = 0
    for identifier, row in successes.items():
        result = row.get("stanford")
        if not result or result["status"] != "complete":
            continue
        if result["pdf_sha256"] != row["pdf_sha256"] or result.get("synthetic"):
            raise ValueError("Unbound or synthetic Stanford result")
        if result["mode"] == "website":
            websites += 1
            if result["score"] is not None:
                external[identifier] = result["score"]
            if result["accepted"] is not None:
                decisions[identifier] = result["accepted"]
        elif result["mode"] == "codex":
            group = result["fit_sha256"] or result["scoring"]
            estimates.setdefault(group, []).append(result["estimated_score"])
    for item in reviews:
        identifier = item.benchmark_id
        if (
            identifier in external
            or identifier in decisions
            or identifier not in successes
            or item.pdf_sha256 != successes[identifier]["pdf_sha256"]
        ):
            raise ValueError("Duplicate or unbound held-out review")
        external[identifier] = item.score
        decisions[identifier] = item.accepted
    missing = sorted(set(roster) - runs.keys())
    incomplete = [k for k, v in runs.items() if v["outcome"] == "incomplete"]
    complete = not missing and not incomplete
    gains = [v["gain_percent"] for v in successes.values() if v["gain_percent"] is not None]
    return {
        "study": (
            "H100 oral papers 2026 with Codex max"
            if h100
            else "ScientistTwo v1 with Codex max and independently implemented reviews"
        ),
        "search_provider": next(iter(providers), None),
        "n_planned": len(roster),
        "n_supplied": len(runs),
        "missing": missing,
        "incomplete": incomplete,
        "successes": len(successes),
        "failures": len(runs) - len(incomplete) - len(successes),
        "success_percent": 100 * len(successes) / len(roster) if complete else None,
        "by_venue": {
            v: {
                "planned": sum(i.startswith(prefix + v + "-") for i in roster),
                "supplied": sum(i.startswith(prefix + v + "-") for i in runs),
                "successful": sum(i.startswith(prefix + v + "-") for i in successes),
            }
            for v in venues
        },
        "successful_only": {
            "mean_gain_percent": fmean(gains) if gains else None,
            "median_gain_percent": median(gains) if gains else None,
            "mean_internal_score": fmean(r["internal_score"] for r in successes.values())
            if successes
            else None,
        },
        "held_out": {
            "count": len(external),
            "website_responses": websites,
            "average": fmean(external.values()) if external else None,
            "decision_count": len(decisions),
            "acceptance_percent": 100 * fmean(decisions.values()) if decisions else None,
            "scope": "Stanford website and imported results on matching frozen PDFs only",
        },
        "independent_stanford_estimates": {
            method: {"count": len(values), "average": fmean(values)}
            for method, values in estimates.items()
        },
        "results": runs,
    }
