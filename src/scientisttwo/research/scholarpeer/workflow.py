"""ScholarPeer v2 §§3 and D, driven by the accounted research controller.

The search terms are structured side outputs of the preceding role. This keeps
the published 7 fixed calls + 3 expansions + 10 independent answers schedule
without granting the Codex subprocess direct web access.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal

from pydantic import ConfigDict, Field

from ...live.output_contracts import AgentOutputError
from ...models import Record
from ...store import canonical, digest, IntegrityError
from ..reviews import ScholarPeerReview as Review
from ..reviews import ScientificReview
from .prompts import BUNDLE_SHA256, GUIDELINES, INSTRUCTION, LEGACY_GUIDELINES, render, search_scope
from .search import ScholarSearch, normalize, _terms

TEXT = Annotated[str, Field(min_length=1, max_length=5000)]
TERM = Annotated[str, Field(min_length=3, max_length=240)]
N_QUESTIONS = 10
EXPANSIONS = 3
CALLS = 7 + EXPANSIONS + N_QUESTIONS


class Summary(Record):
    summary: TEXT
    conference_venues: list[TERM] = Field(
        default_factory=list,
        description="Names and acronyms of top-tier conferences in the paper's domain.",
    )
    claims: list[TEXT] = Field(
        min_length=1,
        max_length=N_QUESTIONS - 1,
        description="Enumerate distinct primary contributions. Group closely related subclaims.",
    )
    queries: list[TERM] = Field(
        min_length=5,
        max_length=8,
        description="Distinct public searches for foundations, datasets, SOTA, competitors and surveys.",
    )
    baseline_queries: list[TERM] = Field(
        min_length=1,
        max_length=3,
        description="Independent searches for competing methods and datasets on the paper's tasks.",
    )


class Domain(Record):
    broad_domain: TEXT
    specific_subfield: TEXT
    primary_datasets_commonly_used: list[TEXT]
    standard_metrics_used: list[TEXT]


class Reference(Record):
    source_id: TEXT
    title: TEXT
    venue_year: TEXT
    authors: TEXT
    is_foundational: bool
    is_sota_candidate: bool
    is_dataset_paper: bool
    is_survey_paper: bool
    core_method: TEXT
    datasets_and_performance: TEXT
    known_limitations: TEXT


class Literature(Record):
    domain_analysis: Domain
    references: list[Reference] = Field(min_length=30, max_length=50)
    next_queries: list[TERM] = Field(min_length=1, max_length=3)


class Expansion(Record):
    references: list[Reference] = Field(max_length=30)
    next_queries: list[TERM] = Field(max_length=3)


class History(Record):
    narrative: TEXT


class Omission(Record):
    name: TEXT
    reference: TEXT
    reason: TEXT
    source_id: TEXT


class Scout(Record):
    missing_baselines: list[Omission]
    missing_datasets: list[Omission]


class Probe(Record):
    claim: TEXT
    question: TEXT
    query: TERM
    conference_venues: list[TERM] = Field(
        default_factory=list,
        description="Additional top-tier conference names or acronyms relevant to this claim.",
    )


class NoveltyQuestions(Record):
    questions: list[Probe]


class Questions(Record):
    questions: list[TEXT]


class Citation(Record):
    source_id: TEXT
    key_findings: TEXT


class NoveltyAnswer(Record):
    answer: TEXT
    novelty: Literal["high", "medium", "low", "incremental", "none"]
    significance: Literal["high", "medium", "low", "none"]
    no_significant_prior_art: bool
    supporting_papers: list[Citation] = Field(max_length=3)


class Answer(Record):
    answer: TEXT


class LegacyReview(ScientificReview):
    # Keep the exact old title and description for archived request hashes.
    model_config = ConfigDict(title="Review")
    strengths: list[TEXT] = Field(min_length=1)
    weaknesses: list[TEXT]
    questions: list[TEXT]
    limitations_and_ethics: TEXT


def recorded_review(payload):
    schema = LegacyReview if "schema_version" in payload else Review
    return schema.model_validate(payload)


SCHEMAS = {
    "summary": Summary,
    "literature": Literature,
    "expand": Expansion,
    "historian": History,
    "scout": Scout,
    "novelty_questions": NoveltyQuestions,
    "other_questions": Questions,
    "novelty_answer": NoveltyAnswer,
    "other_answer": Answer,
    "review": Review,
}
ROLES = {"peer_" + name: INSTRUCTION for name in SCHEMAS}


def _ensure(condition, message):
    if not condition:
        raise AgentOutputError(message)


def _unique(items):
    keys = {normalize(v) for v in items}
    _ensure("" not in keys and len(keys) == len(items), "Expected unique nonempty items")


def _queries(queries):
    try:
        _unique([_terms(q) for q in queries])
    except ValueError as exc:
        raise AgentOutputError(str(exc)) from exc


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def _abstract(tex, manuscript):
    match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    header = tex.split(r"\begin{document}", 1)[0]
    return _json(
        {
            "title": manuscript.title,
            "authors": next(iter(re.findall(r"\\author\{([^\n]{1,500})\}", header)), "Anonymous"),
            "abstract": match.group(1).strip() if match else getattr(getattr(manuscript, "abstract", None), "text", ""),
        }
    )


def _index(records):
    return {v["id"]: v for v in records}


def _check_refs(result, offered, used):
    ids = [r.source_id for r in result.references]
    _ensure(
        len(set(ids)) == len(ids) and not set(ids).intersection(used),
        "Return each retrieved reference only once",
    )
    for row in result.references:
        source = offered.get(row.source_id)
        _ensure(
            source and normalize(source["title"]) == normalize(row.title),
            "Use the exact retrieved ID and title",
        )
        _ensure(source["published"][:4] in row.venue_year, "Use the dated source year")
    _queries(result.next_queries)


def _convert(result):
    # Carry each G.8 section verbatim. Only old receipts flattened the report
    # into the pilot's bounded summary, with headings added by the controller.
    if isinstance(result, Review):
        return result
    data = result.model_dump(include=set(ScientificReview.model_fields))
    for field in ("strengths", "weaknesses", "questions", "limitations_and_ethics"):
        values = getattr(result, field)
        if values:
            text = values if isinstance(values, str) else "\n".join(values)
            data["summary"] += "\n" + field.replace("_", " ").title() + "\n" + text
    _ensure(len(data["summary"]) <= 10000, "Keep the combined review within 10000 characters")
    return ScientificReview.model_validate(data)


def bind_peer_concerns(review, prior_reviews):
    """Independent G.8 calls can reuse a local ID for a different objection.

    Keep exact repeats linked across rounds. A different objection cannot replace
    an earlier one, claim its experiments or resolve it by reusing its ID.
    """
    prior = {c.id: c for earlier in prior_reviews for c in earlier.concerns}
    current = {c.id for c in review.concerns}
    bound = []
    for item in review.concerns:
        prior_item = prior.get(item.id)
        identity = (item.category, item.text)
        if prior_item and (prior_item.category, prior_item.text) != identity:
            scoped = "peer." + digest(canonical([item.id, *identity]))
            _ensure(scoped not in current, "Ambiguous ScholarPeer concern identifiers")
            item = item.model_copy(update={"id": scoped})
        bound.append(item)
    return review.model_copy(update={"concerns": bound})


def rebuttal_concerns(key, review):
    """Expose all actionable sections without changing the independent G.8 report."""
    from ...live.supplementary import Concern

    items = [
        Concern(id=c.id, review_key=key, text=c.text)
        for c in review.concerns
        if c.resolution != "resolved"
    ]
    # A leading underscore is outside ReviewConcern's ID namespace. Identical
    # text in successive reviews retains its identity even after reordering.
    seen = {c.text.strip() for c in review.concerns}
    for section, texts in (("question", review.questions), ("weakness", review.weaknesses)):
        for text in texts:
            normalized = text.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            identifier = f"_{section}_" + digest(canonical(normalized))[:24]
            items.append(Concern(id=identifier, review_key=key, text=text))
    return items


def rebuttal_coverage(store, negotiation, executions, rejected):
    """Record why a rejected pair supplies no measurements, including shared arms."""
    from ...live.supplementary import summarize_coverage

    rows = summarize_coverage(negotiation, executions, store=store)
    for row in rows:
        failures = dict.fromkeys(
            oid for execution in executions if execution.plan_id in row.plan_ids
            for oid in execution.observation_ids if oid in rejected
        )
        row.reasons.extend(f"Specification check rejected {oid}" for oid in failures)
    return rows


def cumulative_coverage(rows):
    """One manuscript response per concern, with evidence from every review round."""
    merged = {}
    for current in rows:
        identifier = current["concern_id"]
        previous = merged.get(identifier)
        if previous is None:
            merged[identifier] = current
            continue
        combined = dict(current)
        for field in ("observation_ids", "plan_ids", "reasons"):
            combined[field] = list(dict.fromkeys([*previous[field], *current[field]]))
        if previous["status"] != "executed" or current["status"] != "executed":
            combined["status"] = "partial" if combined["observation_ids"] else "unfulfilled"
        merged[identifier] = combined
    return list(merged.values())


def current_review_method(store):
    """The retained peer report identifies the method, including after rollback."""
    ref = store.get("paper/current_peer")
    if not ref:
        return None
    key = store.json(ref)["key"]
    match = re.fullmatch(r"(method/\d+)/review/\d+", key)
    if not match or store.get("paper/peer/" + key) != ref:
        raise IntegrityError("Current peer report is not bound to its method")
    return match[1]


def run_review(
    key, problem, manuscript, tex, search, ask, validate_review, bundle_ref, *,
    prior_reviews=(), legacy_review=False, legacy_novelty=False,
):
    calls = []

    def invoke(name, values, *, suffix="", records=None, contract="", check=None):
        inputs = {
            "instruction": INSTRUCTION,
            "published_prompt": render(name, **values),
            "response_contract": contract,
        }
        if records is not None:
            inputs["search_results"] = records
            inputs["search_scope"] = search_scope(problem.search_provider)
        call_key = f"{key}/peer_{name}{suffix}"
        schema = LegacyReview if legacy_review and name == "review" else SCHEMAS[name]
        reply = ask(call_key, "peer_" + name, inputs, schema, validator=check)
        calls.append(
            {
                "key": call_key,
                "name": name,
                "input_sha256": digest(canonical(inputs)),
                "output_sha256": digest(canonical(reply)),
            }
        )
        return reply

    cutoff = problem.review_cutoff

    def check_summary(result):
        _unique(result.claims)
        _queries(result.queries)
        _queries(result.baseline_queries)

    summary = invoke(
        "summary",
        {"paper_text": tex},
        check=check_summary,
        contract="Extract the primary contribution list and plan public search keywords. "
        "Identify the relevant top-tier conference names and acronyms for this domain. "
        "Use specific venue names, excluding journals, workshops and generic publisher names.",
    )
    initial = search.find(
        summary.queries,
        minimum=30,
        exclude=[manuscript.title],
        review_venues=summary.conference_venues,
    )
    reference_contract = (
        "Only use the supplied top-tier conference or arXiv results. "
        "Copy the exact title, source_id and publication year. "
        "Mark unavailable details as unknown. Plan targeted next_queries for gaps in the list."
    )
    literature = invoke(
        "literature",
        {"paper_abstract": _abstract(tex, manuscript), "cutoff_date": cutoff},
        records=initial,
        contract=reference_contract,
        check=lambda item: _check_refs(item, _index(initial), set()),
    )
    references = {r.source_id: r for r in literature.references}

    def context():
        return _json(
            {
                "domain_analysis": literature.domain_analysis.model_dump(),
                "references": [r.model_dump() for r in references.values()],
            }
        )

    queries = literature.next_queries
    for i in range(EXPANSIONS):
        records = search.find(
            queries,
            minimum=0,
            exclude=[manuscript.title, *(r.title for r in references.values())],
            review_venues=summary.conference_venues,
        )
        records = [r for r in records if r["id"] not in references]

        def check_expansion(value):
            _check_refs(value, _index(records), references)
            _ensure(i == EXPANSIONS - 1 or value.next_queries, "Plan the next expansion")

        expanded = invoke(
            "expand",
            {"current_references_json": context(), "cutoff_date": cutoff},
            suffix="/" + str(i),
            records=records,
            check=check_expansion,
            contract=reference_contract
            + " Use datasets_and_performance for the expansion prompt's datasets_and_metrics field."
            + f" Expansion {i + 1} of {EXPANSIONS}. Empty additions are allowed.",
        )
        references.update((r.source_id, r) for r in expanded.references)
        queries = expanded.next_queries

    history = invoke("historian", {"literature_review_json": context()})
    candidates = search.find(
        summary.baseline_queries, recent=True, minimum=0, exclude=[manuscript.title]
    )

    def check_scout(value):
        _ensure(
            all(
                r.source_id in _index(candidates)
                for r in value.missing_baselines + value.missing_datasets
            ),
            "Every omitted baseline and dataset must have a retrieved source",
        )

    scout = invoke(
        "scout",
        {"paper_text": tex, "cutoff_date": cutoff},
        records=candidates,
        check=check_scout,
        contract="Use the supplied three-year search only. Return empty lists if none qualify.",
    )
    shared = {
        "domain_narrative": history.narrative,
        "literature_review": context(),
        "missing_baselines_datasets": _json(scout.model_dump()),
        "summary": summary.summary,
    }
    question_inputs = {**shared, "paper_text": tex}
    n = len(summary.claims)

    def check_novelty(value):
        _ensure(
            [q.claim for q in value.questions] == summary.claims,
            "Match every contribution claim exactly in order, one question each",
        )
        _unique([v.question for v in value.questions])
        for probe in value.questions:
            _queries([probe.query])

    novelty = invoke(
        "novelty_questions",
        {**question_inputs, "num_questions": n},
        contract="Provide one distinct question and a public search query per claim in this order. "
        "List any additional top-tier conference names and acronyms for each claim's search. "
        "Repeat each claim verbatim. " + _json(summary.claims),
        check=check_novelty,
    )

    def check_other(value):
        _ensure(len(value.questions) == N_QUESTIONS - n, "Incorrect technical question count")
        _unique(value.questions + [q.question for q in novelty.questions])

    soundness = invoke(
        "other_questions",
        {
            **question_inputs,
            "num_questions": N_QUESTIONS - n,
            "aspect": "technical soundness, including clarity of definitions, mathematical consistency, "
            "experimental validity and reproducibility",
        },
        check=check_other,
    )
    qa = []
    for i, probe in enumerate(novelty.questions):
        matches = search.find(
            [probe.query],
            minimum=0,
            exclude=[manuscript.title],
            review_venues=[*summary.conference_venues, *probe.conference_venues],
        )
        by_id = _index(matches)
        limitation = {}
        contract = (
            "Cite source IDs only from this search. If no comparable prior art exists, "
            "explain this and return an empty support list. Never infer novelty from a network failure."
        )
        if len(by_id) == 1 and not legacy_novelty:
            # Keep G.7 intact. The search returned fewer than its two-paper target.
            limitation["search_limitation"] = (
                "Only one eligible publication was retrieved for this question. "
                "Limited coverage is not evidence of novelty."
            )
            contract += " " + limitation["search_limitation"] + (
                " If relevant, cite that publication alone and explain this limitation. "
                "Do not invent a second citation."
            )

        def check_answer(value):
            ids = [v.source_id for v in value.supporting_papers]
            _unique(ids)
            _ensure(set(ids) <= by_id.keys(), "Citations must come from this question's search")
            if value.no_significant_prior_art:
                _ensure(
                    not ids and value.novelty == "high", "Explain the lack of applicable prior art"
                )
            elif limitation:
                _ensure(len(ids) == 1, "Cite the only available relevant publication")
            else:
                _ensure(2 <= len(ids) <= 3, "Cite two or three relevant publications")

        answer = invoke(
            "novelty_answer",
            {**shared, "question": probe.question, "cutoff_date": cutoff},
            suffix=f"/{i}",
            records=matches,
            check=check_answer,
            contract=contract,
        )
        supporting = [
            {**v.model_dump(), **{k: x for k, x in by_id[v.source_id].items() if k != "text"}}
            for v in answer.supporting_papers
        ]
        qa.append(
            {
                "aspect": "novelty",
                "claim": probe.claim,
                "question": probe.question,
                **answer.model_dump(),
                **limitation,
                "supporting_papers": supporting,
            }
        )

    for i, question in enumerate(soundness.questions):
        answer = invoke(
            "other_answer",
            {**question_inputs, "question": question},
            suffix=f"/{i}",
            contract="Answer from the manuscript. No external search.",
        )
        qa.append({"aspect": "soundness", "question": question, "answer": answer.answer})

    def check_final(value):
        validate_review(_convert(bind_peer_concerns(value, prior_reviews)))

    format_instruction = (
        "Use score_scale 10. Supply all report sections within 10000 combined characters. "
        if legacy_review else "Use score_scale 10. Keep report sections separate. "
    )
    final = invoke(
        "review",
        {
            "review_guidelines": problem.review_guidelines or (
                LEGACY_GUIDELINES if legacy_review else GUIDELINES
            ),
            "summary": summary.summary,
            "qa_pairs_text": _json(qa),
            "paper_text": tex,
            "fewshot_examples": problem.review_examples,
        },
        check=check_final,
        contract=(
            format_instruction
            + "Use stable local IDs for genuine concerns. Leave ledger and claim ID lists empty "
            "when those identifiers are unavailable. Do not invent objections or experimental "
            "requests to justify a score. Report a scientific judgment only."
        ),
    )
    if len(calls) != CALLS:
        raise IntegrityError("Incorrect ScholarPeer schedule")
    linked = bind_peer_concerns(final, prior_reviews)
    return _convert(linked), {
        "key": key,
        "bundle_ref": bundle_ref,
        "templates_sha256": BUNDLE_SHA256,
        "cutoff": cutoff,
        "search_provider": problem.search_provider,
        "calls": calls,
        "searches": search.log,
        "qa": qa,
        "initial_references": len(literature.references),
        "expanded_references": len(references),
        "reference_ids": list(references),
        "scout_source_ids": [
            item.source_id for item in scout.missing_baselines + scout.missing_datasets
        ],
        "review": linked.model_dump(),
        **({} if legacy_review else {"review_format": "scholarpeer-g8"}),
        **({"original_review": final.model_dump()} if linked != final else {}),
        "scope": "Independent Codex max execution of ScholarPeer v2",
    }


def rebuttal_rejection(store, code_key, corrections):
    """Only a full chain of completed, rejected coder outputs may skip a task."""
    from ..audit import _agent

    if store.get("accepted-agent-output/" + code_key):
        return None
    original = None
    for index in range(corrections + 1):
        key = code_key + (f"/output-correction/{index}" if index else "")
        ref = store.get("agent-output/" + key)
        if not ref:
            return None
        proof = store.json(ref)
        request, _ = _agent(store, key)
        response = store.db.execute(
            "SELECT output_ref FROM calls WHERE key=?", ("live-agent/" + key,)
        ).fetchone()
        inputs = dict(request["inputs"])
        inputs.pop("output_correction", None)
        if not index:
            original = inputs
        if (proof["status"] != "rejected" or proof["invocation_key"] != code_key
                or proof["response_key"] != key or proof["correction"] != index
                or proof["maximum_corrections"] != corrections
                or proof["request_ref"] != store.get("request/" + key)
                or proof["response_ref"] != response[0]
                or request["role"] != "rebuttal_coder" or inputs != original):
            raise IntegrityError("Rebuttal rejection differs from its completed coder request")
    return ref


def _verify_review_handoff(store, method, index, trace, ref, bundle, *, rebuttal, workflow, history,
                           corrections):
    """Bind each decision to the original report and the manuscript actually reviewed."""
    from ..audit import _agent, _observation
    from ..contracts import (PaperSupplementaryBatch, PaperSupplementaryDesigns, RepeatHandoff,
                             ReviewerTasks, paper_supplementary_schema)
    from ..paper import approved_screen, executed_proposal
    from ...live.supplementary import (
        PaperSupplementaryPlans,
        SupplementaryExecution,
        negotiate,
    )

    if not rebuttal:
        request, _ = _agent(store, f"method/{method}/meta")
        sent = request["inputs"]
        manuscript = sent.get("authoritative_manuscript", {})
        if (
            request["role"] != "paper_meta"
            or sent.get("scholarpeer_ref") != ref
            or sent.get("review") != trace["review"]
            or sent.get("manuscript") != store.json(bundle["manuscript_ref"])
            or manuscript.get("latex_ref") != bundle["latex_ref"]
            or manuscript.get("latex") != store.read(bundle["latex_ref"]).decode()
            or manuscript.get("pdf_ref") != bundle["pdf_ref"]
        ):
            raise IntegrityError("Meta-review differs from the reviewed paper and verdict")
        return

    key = f"method/{method}/rebuttal/{index}"
    request, output = _agent(store, key + "/plans")
    feedback = request["inputs"]["feedback"]
    concerns = rebuttal_concerns(key, recorded_review(trace["review"]))
    if (
        request["role"] != "rebuttal_planner"
        or feedback.get("scholarpeer_ref") != ref
        or feedback.get("scientific_review") != trace["review"]
        or request["inputs"].get("concerns") != [c.model_dump() for c in concerns]
        or request["inputs"]["reference_contract"]["concern_ids"] != sorted(c.id for c in concerns)
    ):
        raise IntegrityError("Rebuttal plan differs from the peer review")
    record = store.json(store.get("supplementary/" + key))
    schema = paper_supplementary_schema(workflow, recorded_schema=request["schema"])
    # Early v2 campaigns also used the three-task schema. Replay the exact
    # contract in the hash-bound request, never a relaxed replacement.
    if request["schema"] == PaperSupplementaryDesigns.model_json_schema():
        schema = PaperSupplementaryDesigns
    elif workflow.version == 2 and request["schema"] == PaperSupplementaryBatch.model_json_schema():
        schema = PaperSupplementaryBatch
    if request["schema"] != schema.model_json_schema():
        raise IntegrityError("Rebuttal planner schema differs from the campaign protocol")
    designs = schema.model_validate(output)
    plans = PaperSupplementaryPlans.model_validate(
        store.json(store.get("research-supplementary-plan/" + key))
    )
    from ...live import download_sets
    contract = request["inputs"]["action_contract"]
    if "downloads" in contract:
        contract = {**contract, "review_sets": download_sets.catalog(
            store, designs, contract.get("review_sets"))}
    incumbent = request["inputs"]["incumbent"]
    if issubclass(schema, ReviewerTasks) and (
        contract["execution_kinds"] != ["repeat", "paired_control", "reviewer_experiment"]
        or contract["fresh_seeds"] != store.get("supplementary-seeds/" + key)
        or incumbent != store.cached("live-trial/" + incumbent["id"], {"key": incumbent["id"]})
        or incumbent["id"] != store.json(store.get(f"paper/submission/method/{method}/draft/{index}"))["candidate_id"]
    ):
        raise IntegrityError("Rebuttal plan differs from the submitted method or fresh seed allocation")
    negotiation = negotiate(
        plans,
        concerns,
        contract["fresh_seeds"],
        contract["metrics"],
        contract["supported_diagnostics"],
        review_sets=contract.get("review_sets"),
    )
    if (
        not negotiation.contract_valid
        or negotiation.model_dump(mode="json") != record["negotiation"]
        or len(designs.plans) != len(plans.plans)
        or designs.unaddressed_concerns != plans.unaddressed_concerns
    ):
        raise IntegrityError("Supplementary negotiation differs from the peer review")
    executions = [SupplementaryExecution.model_validate(row) for row in record["executions"]]
    accepted = [d.plan.id for d in negotiation.decisions if d.status == "accepted"]
    if [row.plan_id for row in executions] != accepted:
        raise IntegrityError("Supplementary executions differ from accepted plans")
    by_id = {row.plan_id: row for row in executions}
    rejected, checked = {}, {}

    def check_arm(identifier):
        if identifier in checked:
            return checked[identifier]
        obs = _observation(store, identifier)
        checked[identifier] = obs
        if obs.status == "success":
            check, answer = _agent(store, identifier + "/rules")
            proof = store.get("paper/rules/" + identifier)
            if (
                check["role"] != "paper_rules"
                or check["inputs"]["purpose"] != "rebuttal"
                or check["inputs"]["result"] != obs.model_dump()
                or check["inputs"]["candidate"] != executed_proposal(store, obs).model_dump()
                or not proof
                or store.json(proof)["decision"] != answer
            ):
                raise IntegrityError("Rebuttal specification review differs from the execution")
            if not approved_screen(store, obs):
                rejected[identifier] = proof
        return obs

    for i, decision in enumerate(negotiation.decisions):
        plan = decision.plan
        design = designs.plans[i]
        paths = getattr(plan, "changed_files", None) or (
            [plan.changed_file] if plan.changed_file else []
        )
        if download_sets.plan_fields(design) != plan.model_dump(
            exclude={"changed_file", "changed_files", "candidate", "coding_failure_ref"}
        ) or paths != (design.change_plan.changed_files if design.change_plan else []):
            raise IntegrityError("Supplementary execution differs from the planner request")
        independent = plan.execution_kind == "reviewer_experiment"
        failure = getattr(plan, "coding_failure_ref", None)
        code_key = f"{key}/{i}/code"
        if (independent and decision.status == "accepted") or failure:
            source = store.json(incumbent["result"]["source_tree_ref"])
            code, _ = _agent(store, code_key)
            sent = code["inputs"]
            parent = store.json(sent["parent"]["parent_source_ref"])
            seeds = contract["fresh_seeds"][:plan.seed_count]
            if (
                code["role"] != "rebuttal_coder"
                or sent["supplementary_plan"] != design.model_dump()
                or (independent and sent["reviewer_requests"] != [
                    c.model_dump() for c in concerns if c.id in plan.concern_ids
                ])
                or (plan.execution_kind != "paired_control" and sent["accepted_seeds"] != seeds)
                or (design.change_plan and sent["change_plan"] != design.change_plan.model_dump())
                or sent["parent"]["trial_id"] != incumbent["id"]
                or source["bundle_ref"] != parent["bundle_ref"]
                or source["command"] != parent["command"]
            ):
                raise IntegrityError("Rebuttal coder differs from the approved reviewer task")
            if failure and (not issubclass(schema, ReviewerTasks)
                            or rebuttal_rejection(store, code_key, corrections) != failure
                            or plan.candidate.model_dump() != incumbent["candidate"]):
                raise IntegrityError("Rebuttal coding failure lacks a committed rejection")
        if decision.status != "accepted":
            continue
        from ...live.review_sets import arm_keys
        matched, *controls = arm_keys(key, i, plan)
        ids = [matched]
        observed = [check_arm(matched)]
        if independent:
            edit = store.db.execute("SELECT output_ref FROM calls WHERE key=?",
                                    ("parent-edit/" + code_key,)).fetchone()
            proof = store.json(edit[0]) if edit else {}
            if (proof.get("parent_trial_id") != incumbent["id"]
                    or proof["change_plan"] != design.change_plan.model_dump()
                    or store.json(proof["candidate_ref"]) != plan.candidate.model_dump()
                    or proof["candidate_source_ref"] != observed[0].source_tree_ref
                    or executed_proposal(store, observed[0]) != plan.candidate):
                raise IntegrityError("Independent experiment used a different implementation")
        if plan.execution_kind == "paired_control" and matched not in rejected:
            ids.append(controls[0])
            observed.append(check_arm(ids[-1]))
        if plan.review_set:
            expected_set = contract["review_sets"][plan.review_set]
            coder, _ = _agent(store, code_key)
            if (coder["inputs"].get("review_evaluation") != expected_set
                    or coder["inputs"]["supplementary_plan"] != design.model_dump()
                    or any(store.json(o.protocol_ref)["benchmark_grid"].get("review_set")
                           != {"id": plan.review_set, **expected_set} for o in observed)):
                raise IntegrityError("Rebuttal data selection differs from the approved plan")
        execution = by_id[plan.id]
        completed = all(o.status == "success" and o.id not in rejected for o in observed)
        if (
            execution.observation_ids != ids
            or [o.id for o in observed] != ids
            or execution.status != ("success" if completed else "failed")
            or execution.seeds != decision.accepted_seeds
            or execution.evaluation_count != sum(len(o.values) for o in observed)
            or (not completed and (execution.completed_diagnostics or execution.diagnostic_refs))
            or any(
                o.phase != "rebuttal"
                or not o.source_tree_ref
                or o.status == "interrupted"
                or store.json(o.protocol_ref)["seeds"] != decision.accepted_seeds
                for o in observed
            )
        ):
            raise IntegrityError("Supplementary status differs from committed observations")
        if plan.execution_kind != "repeat":
            continue
        request, output = _agent(store, f"{key}/{i}/code")
        sent = request["inputs"]
        handoff = RepeatHandoff.model_validate(output)
        run = observed[0]
        source = store.json(run.source_tree_ref)
        parent = store.json(handoff.parent_source_ref)
        if (
            request["role"] != "rebuttal_coder"
            or sent["supplementary_plan"]["id"] != plan.id
            or sent["supplementary_plan"]["execution_kind"] != "repeat"
            or sent["accepted_seeds"] != decision.accepted_seeds
            or not handoff.matches(sent["parent"], decision.accepted_seeds)
            or source["command"] != handoff.command
            or source["bundle_ref"] != parent["bundle_ref"]
        ):
            raise IntegrityError("Rebuttal repeat differs from its coding handoff")
    actual = {
        row[0].removeprefix("development/") for row in store.db.execute(
            "SELECT key FROM calls WHERE key LIKE ?", ("development/" + key + "/%",)
        )
    }
    if actual != checked.keys() or rejected != record.get("screen_rejections", {}):
        raise IntegrityError("Rebuttal observations or specification exclusions changed")
    coverage = rebuttal_coverage(store, negotiation, executions, rejected)
    if [c.model_dump(mode="json") for c in coverage] != record["coverage"]:
        raise IntegrityError("Supplementary coverage differs from recorded executions")
    # Only measurements used by a valid plan may enter the next submission.
    next_ref = store.get(f"paper/peer/method/{method}/review/{index + 1}")
    if not next_ref:
        raise IntegrityError("Missing ScholarPeer rebuttal")
    next_bundle = store.json(store.json(next_ref)["bundle_ref"])
    ledger = store.json(next_bundle["ledger_ref"])
    offered = {oid for oid in ledger["observations"] if oid.startswith(key + "/")}
    if offered != {oid for c in coverage for oid in c.observation_ids}:
        raise IntegrityError("Revised manuscript differs from eligible rebuttal measurements")
    if history is not None:
        history.extend(record["coverage"])
        responses = store.json(next_bundle["manuscript_ref"])["concern_responses"]
        expected = {
            item["concern_id"]: (
                {"executed": "executed", "partial": "limited", "unfulfilled": "unaddressed"}[item["status"]],
                item["observation_ids"],
            )
            for item in cumulative_coverage(history)
        }
        actual = {r["concern_id"]: (r["status"], r["experiment_ids"]) for r in responses}
        if len(responses) != len(expected) or actual != expected:
            raise IntegrityError("Revised manuscript lost cumulative rebuttal evidence")


def _verify_final_handoff(store, key, reviewed_ref):
    """Keep the exact ScholarPeer submission even when the final Writer fixes it."""
    from ..paper import integrity_stages

    submission_ref = store.get("paper/current_submission")
    submission = store.json(submission_ref)
    reviewed = store.json(reviewed_ref)
    final_ref = store.get("research_manuscript_bundle")
    final = store.json(final_ref)
    integrity_ref = store.get("paper/current_integrity")
    integrity = store.json(integrity_ref)
    stages = integrity_stages(store)
    if not stages:
        raise IntegrityError("Missing final review reports")
    stage = stages[-1]
    fields = ("ledger_ref", "manuscript_ref", "latex_ref", "pdf_ref")
    if (submission_ref != store.get("paper/submission/" + key.replace("/review/", "/draft/"))
            or submission_ref != store.get("paper/meta_submission/" + key.split("/review/")[0] + "/meta")
            or integrity.get("reviewed_submission_ref") != submission_ref
            or reviewed_ref != submission["bundle_ref"] or reviewed_ref != integrity["reviewed_bundle_ref"]
            or final_ref != integrity["bundle_ref"] or integrity_ref != store.get("paper/integrity/" + stage)
            or integrity["alignment_key"] != stage + "/alignment"
            or integrity["citations"]["review_key"] != stage + "/references"
            or any(submission[k] != reviewed[k] or integrity[k] != final[k] for k in fields)
            or any(integrity[k] != submission[k] for k in (
                "candidate_id", "ledger_ref", "evidence_ids", "observed", "screens", "specification",
                "attribution", "comparisons_ref"))):
        raise IntegrityError("ScholarPeer submission differs from final review provenance")
    previous = reviewed_ref
    if len(stages) > 1:
        from ..audit import _agent
        first, _ = _agent(store, stages[0] + "/alignment")
        last, _ = _agent(store, stage + "/alignment")
        if not _same_alignment_evidence(first, last):
            raise IntegrityError("Final correction changed the audited method or measurements")
    for index, successor_stage in enumerate(stages[1:]):
        successor = store.json(store.get("paper/integrity/" + successor_stage))["bundle_ref"]
        verify_correction_step(store, submission_ref, previous, successor, index)
        previous = successor
    if previous != final_ref:
        raise IntegrityError("Final manuscript differs from the correction chain")


def _same_alignment_evidence(first, last):
    return all(first["inputs"].get(k) == last["inputs"].get(k) for k in (
        "implementation", "public_sources", "problem", "published_target", "evidence",
        "historical_measurements", "attribution"))


def verify_correction_step(store, submission_ref, previous, successor, index):
    """Verify one immutable report and the editor's exact input and output."""
    from ..audit import _agent
    from ..manuscript import read_manuscript, legacy_draft_view
    from ..paper import (FINAL_STAGES, final_writer_revision,
                         finding_cleared, reference_packet)
    from ...integrations.paperorchestra.citations import compiled_bibliography
    from ...integrations.paperorchestra.manuscript_binding import verify_writer_bundle
    from ...store import canonical


    submission = store.json(submission_ref)
    reviewed = store.json(previous)
    final = store.json(successor)
    stage, next_stage = FINAL_STAGES[index:index + 2]
    prior = store.json(store.get("paper/integrity/" + stage))
    dynamic = ("bundle_ref", "manuscript_ref", "latex_ref", "pdf_ref")
    if (prior.get("reviewed_submission_ref") != submission_ref
            or prior.get("reviewed_bundle_ref") != submission["bundle_ref"]
            or (not index and previous != submission["bundle_ref"])
            or any(prior[k] != value for k, value in submission.items() if k not in dynamic)
            or prior["bundle_ref"] != previous
            or any(prior[k] != reviewed[k] for k in dynamic[1:])
            or not reviewed["ledger_ref"] == submission["ledger_ref"] == final["ledger_ref"]):
        raise IntegrityError("Correction changed the reviewed evidence or predecessor")
    ledger = store.json(reviewed["ledger_ref"])
    latex = store.read(reviewed["latex_ref"]).decode()
    bib = store.read(reviewed["bibliography_ref"]).decode()
    writer = store.json(reviewed["manifest_ref"])["writer"]
    compiled, issues = compiled_bibliography(store.json(writer["runtime_ref"]), ledger, allow_repair=True)
    packet = reference_packet(latex, bib, ledger["sources"], compiled)
    reference, finding = _agent(store, stage + "/references")
    inputs = reference["inputs"]
    lookup = inputs["lookup"]
    citations = {**lookup, "review": finding, "review_key": stage + "/references",
                 "corrections": [*lookup["corrections"], *finding["corrections"], *issues]}
    alignment, judgment = _agent(store, stage + "/alignment")
    sent = alignment["inputs"]
    current, _ = _agent(store, FINAL_STAGES[0] + "/alignment")
    from ..alignment_evidence import verify_alignment_evidence
    verify_alignment_evidence(store, ledger, sent)
    source = sent["authoritative_manuscript"]
    from ..score_claims import review_error, review_index
    score_issue = None
    if "score_claims" in judgment:
        score_issue = review_error(store, prior)
        if prior["score_review_error"] != score_issue or sent.get("score_numbers") != review_index(latex):
            raise IntegrityError("Prior numerical alignment differs from the submitted source")
    if (prior["alignment_key"] != stage + "/alignment"
            or prior["citations"] != citations or prior["alignment"] != judgment
            or (not citations["corrections"] and finding_cleared(judgment) and not score_issue)
            or reference["role"] != "paper_references" or inputs["latex"] != latex
            or any(inputs[k] != v for k, v in packet.items())
            or sorted(finding["checked_keys"]) != packet["cited_keys"]
            or alignment["role"] != "paper_alignment" or sent["citations"] != citations
            or sent["manuscript"] != store.json(reviewed["manuscript_ref"])
            or source["latex"] != latex or source["binding"] != writer
            or any(source[k] != reviewed[k] for k in ("latex_ref", "pdf_ref", "manifest_ref"))
            or not _same_alignment_evidence(current, alignment)):
        raise IntegrityError("Final correction differs from the original integrity findings")
    manuscript = read_manuscript(store.json(reviewed["manuscript_ref"]))
    draft = legacy_draft_view(manuscript, ledger).model_copy(update={"manuscript_ref": reviewed["manuscript_ref"]})
    revision = final_writer_revision(draft, ledger, latex, prior, compiled, issues)
    manifest = verify_writer_bundle(store, final, expected_image_digest=writer["image_digest"])
    report = store.json(manifest["writer"]["runtime_ref"])
    files = store.json(report["attempt_ref"])["files"]
    if (store.read(files["initial_manuscript.tex"]["ref"]) != latex.encode()
            or store.read(files["revision_feedback.txt"]["ref"]) != canonical({"manuscript_revision": revision})
            or store.json(final["manuscript_ref"])["concern_responses"] != sent["manuscript"]["concern_responses"]
            or store.get("manuscript/" + next_stage) != final["manuscript_ref"]
            or final["latex_ref"] == reviewed["latex_ref"]):
        raise IntegrityError("Final writer edit is not linked to the reviewed manuscript and findings")


def verify_reviews(store, config):
    """Replay prompt binding and all searches using committed receipts only."""
    from ..audit import _agent, _metadata
    from ..manuscript import PaperSubmission, after_meta_integrity, read_manuscript
    from ..reviews import validate_live_review_scale, validate_review_references

    def replay_ask(key, role, inputs, schema, *, validator):
        request, raw = _agent(store, key)
        sent = dict(request["inputs"])
        sent.pop("reference_contract", None)
        sent.pop("output_correction", None)
        if (
            sent != inputs
            or request["role"] != role
            or request["model"] != config.model
            or request["schema"] != schema.model_json_schema()
        ):
            raise IntegrityError("ScholarPeer call differs from reconstructed prompt: " + key)
        result = schema.model_validate(raw)
        if validator:
            validator(result)
        return result

    def check(value):
        _ensure(not validate_live_review_scale(value), "Invalid review scale")
        errors = validate_review_references(
            value,
            evidence_ids=set(ledger["entries"]),
            claim_ids={c.id for c in getattr(manuscript, "claims", ())},
            prior_concerns=[c for prior in prior_reviews for c in prior.concerns],
        )
        _ensure(not errors, "; ".join(errors))

    current = store.get("paper/current_peer")
    entries = dict(_metadata(store, "paper/peer/"))
    if not current or current not in entries.values():
        raise IntegrityError("Missing ScholarPeer transcript")
    problem = config.workflow.paper
    previous = {}
    method_reviews = {}
    histories = {}
    cumulative = store.json(store.get("paper/protocol")).get("rebuttal_coverage") == "cumulative_by_concern"
    for key, ref in entries.items():
        match = re.fullmatch(r"method/([01])/review/([012])", key)
        if not match:
            raise IntegrityError("Invalid ScholarPeer review stage")
        method, round_id = map(int, match.groups())
        prior_reviews = method_reviews.setdefault(method, [])
        trace = store.json(ref)
        bundle_ref = trace["bundle_ref"]
        bundle = store.json(bundle_ref)
        manifest = store.json(bundle["manifest_ref"])
        if (
            bundle["manuscript_ref"] != manifest["manuscript_ref"]
            or bundle["pdf_ref"] != manifest["pdf_ref"]
            or bundle["latex_ref"] != manifest["files"]["main.tex"]["ref"]
        ):
            raise IntegrityError("ScholarPeer submission does not match its manifest")
        manuscript = read_manuscript(store.json(bundle["manuscript_ref"]))
        if isinstance(manuscript, PaperSubmission) != after_meta_integrity(store):
            raise IntegrityError("ScholarPeer submission does not match its frozen protocol")
        if isinstance(manuscript, PaperSubmission):
            from ...integrations.paperorchestra.manuscript_binding import verify_writer_bundle
            verify_writer_bundle(store, bundle, expected_image_digest=config.workflow.compiler_image)
        ledger = store.json(manifest["ledger_ref"])
        search = ScholarSearch(
            store,
            problem.review_cutoff,
            replay=True,
            provider=problem.search_provider,
            max_requests=config.workflow.literature["max_requests"],
        )
        try:
            review, reproduced = run_review(
                key,
                problem,
                manuscript,
                store.read(bundle["latex_ref"]).decode(),
                search,
                replay_ask,
                check,
                bundle_ref,
                prior_reviews=prior_reviews,
                legacy_review="review_format" not in trace,
                # Historical single-result searches could only report no applicable prior art.
                # Reconstruct the original G.7 contract and G.8 input for those receipts.
                legacy_novelty=not any("search_limitation" in item for item in trace["qa"]),
            )
        except (AgentOutputError, ValueError, KeyError) as exc:
            raise IntegrityError("Cannot replay ScholarPeer evidence: " + key) from exc
        review_ref = store.get("research_review/" + key)
        if reproduced != trace or not review_ref or store.json(review_ref) != review.model_dump():
            raise IntegrityError("ScholarPeer evidence does not reproduce the recorded review")
        if ref == current:
            latest = store.json(store.get("live_review"))
            if (
                latest["review_ref"] != review_ref
                or latest["score"] != review.score
                or (not after_meta_integrity(store) and store.get("research_manuscript_bundle") != bundle_ref)
            ):
                raise IntegrityError("ScholarPeer review is not bound to the final submission")
            if after_meta_integrity(store):
                _verify_final_handoff(store, key, bundle_ref)
        prior_reviews.append(review)
        if round_id and previous.get((method, round_id - 1), 10) >= 8:
            raise IntegrityError("Invalid ScholarPeer rebuttal order")
        _verify_review_handoff(
            store,
            method,
            round_id,
            trace,
            ref,
            bundle,
            rebuttal=review.score < 8 and round_id < config.review_rounds,
            workflow=config.workflow,
            corrections=config.agent_output_retries,
            history=histories.setdefault(method, []) if cumulative else None,
        )
        previous[method, round_id] = review.score
    for (method, index), score in previous.items():
        if score < 8 and index < config.review_rounds and (method, index + 1) not in previous:
            raise IntegrityError("Missing ScholarPeer rebuttal")
    if (0, 0) not in previous:
        raise IntegrityError("Missing initial ScholarPeer review")
    return len(entries)
