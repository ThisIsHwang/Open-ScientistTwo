"""Offline reconciliation of ScientistTwo campaign artifacts and held-out results."""

from __future__ import annotations

from contextlib import closing
import math
from pathlib import Path
from statistics import fmean, median
from typing import Literal

from pydantic import Field, StrictBool

from ..live.evaluation import metric_specs, observation_metrics
from ..live.models import LiveSpec
from ..models import Record
from ..store import IntegrityError, Store, canonical, digest
from . import paper_tools
from .manuscript import verify_evidence_ledger
from .paper import TableReading, approved_screen, executed_proposal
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
    from .live_pilot import paper_dispatches

    bindings = paper_dispatches(store, config, completed=True)
    count = 0
    for row in store.db.execute("SELECT * FROM calls WHERE key LIKE 'live-agent/%'"):
        key = row["key"].removeprefix("live-agent/")
        ref = store.get("request/" + key)
        require(ref, "missing specialist request")
        request = store.json(ref)
        require(row["input_hash"] == digest(canonical(request)), "request hash mismatch")
        if not paper_tools.enabled(request["role"], request["inputs"]):
            continue
        ref = store.get("events/model/" + key + "/0")
        require(ref, "missing tool events")
        events = store.json(ref)
        response = store.json(row["output_ref"])
        require(
            response.get("synthetic") is False
            and isinstance(events, list)
            and events
            and all(isinstance(e, dict) and isinstance(e.get("item", {}), dict) for e in events)
            and paper_tools.completed(events)
            and events[-1].get("type") == "scientisttwo.structured_output_codec"
            and events[-1].get("origin") == "local_backend"
            and events[-1].get("validated_payload_sha256")
            == digest(canonical(response["payload"])),
            "invalid tool evidence or response binding",
        )
        codec = events[-1]
        binding = (
            request["role"],
            digest(canonical(request["inputs"])),
            codec.get("prompt_sha256"),
            codec.get("wire_output_sha256"),
            tuple(paper_tools.successful_tools(events)[:64]),
        )
        require(bindings[binding] > 0, "missing matching dispatch receipt")
        bindings[binding] -= 1
        count += 1
    require(count, "missing specialist calls")
    return count


def _verify_search(store, config):
    """Replay the phase transitions and derive search successes from committed trials."""
    from .audit import _agent, _observation

    problem = config.workflow.paper
    sign = 1 if problem.direction == "maximize" else -1
    history, successes = [], []

    def trial(key, phase, *, title=None, can_engineer=False):
        saved = store.cached("live-trial/" + key, {"key": key})
        require(saved and saved["id"] == key, "missing search trial " + key)
        result = _observation(store, key)
        require(
            result.id == key
            and result.phase == phase
            and canonical(saved["result"]) == canonical(result)
            and (title is None or saved["idea"]["title"] == title),
            "search trial differs from its proposal or execution: " + key,
        )
        history.append(key)
        decision = saved["decision"]["decision"]
        if result.status == "success" and not approved_screen(store, result):
            require(
                store.get("paper/rules/" + key) and decision == "Bad", "unscreened trial " + key
            )
            return decision
        request, critique = _agent(store, key + "/critic")
        inputs = request["inputs"]
        expected = critique["decision"]
        if expected == "Good" and not inputs["comparison"]["improved"]:
            expected = "Bad"
        if expected == "Engineer" and not can_engineer:
            expected = "Bad"
        require(
            request["role"] == "critic"
            and decision == expected
            and inputs["can_engineer"] is can_engineer
            and canonical(inputs["evidence"]["observation"]) == canonical(result),
            "search decision differs from the reviewed execution: " + key,
        )
        if decision == "Good":
            require(result.status == "success", "promotion after execution failure")
            if phase == "full":
                require(sign * (result.value - problem.reported_value) > 0, "invalid full-set gain")
                successes.append(key)
        return decision

    def evaluate(prefix, phase, title=None):
        for attempt in range(config.engineering_retries + 1):
            key = f"{prefix}/{phase}/{attempt}"
            decision = trial(
                key, phase, title=title, can_engineer=attempt < config.engineering_retries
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
        for j, proposal in enumerate(plan["proposals"]):
            prefix = f"search/{k}/{j}"
            if not evaluate(prefix, "subset", proposal["title"]):
                continue
            handoff = prefix + "/full-handoff"
            request, change = _agent(store, handoff)
            require(
                request["role"] == "full_set_coder"
                and request["inputs"]["subset_result"]["id"] == history[-1],
                "full-set handoff differs from the screened trial",
            )
            if (
                change["action"] == "ScientificChange"
                and trial(handoff + "/rescreen", "subset") != "Good"
            ):
                continue
            evaluate(prefix, "full")
            # A planned evolved proposal need not run if the seed just met the target.
            if len(successes) == config.success_target:
                break
        if len(successes) == config.success_target:
            break
    require(not plans, "unexpected search round after termination")
    for prefix in ("live-trial/", "development/"):
        keys = store.db.execute("SELECT key FROM calls WHERE key LIKE ?", (prefix + "search/%",))
        require(
            {row[0].removeprefix(prefix) for row in keys} == set(history),
            "unexpected search execution",
        )
    require(store.get("paper/successes") == successes, "invalid full-set successes")
    if successes:
        request, selection = _agent(store, "selection/review")
        require(
            request["role"] == "selection_review"
            and request["inputs"]["eligible_ids"] == successes
            and [t["id"] for t in request["inputs"]["candidates"]] == successes
            and selection["selected_id"] in successes,
            "selector did not receive all full-set successes",
        )
    return successes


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
    successes = _verify_search(store, config)
    report = {
        "outcome": outcome,
        "full_good": len(successes),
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
    if outcome == "unsupported_contribution":
        return [report]

    frozen = store.get("live_frozen")["best"]
    selected_id = frozen["id"]
    selected = _observation(store, selected_id)
    baseline = _observation(
        store, store.json(store.get("paper/baseline"))["reproduced"]["full"]["id"]
    )
    sign = 1 if problem.direction == "maximize" else -1
    require(
        selected.phase == "full"
        and sign * (selected.value - problem.reported_value) > 0
        and canonical(selected) == canonical(frozen["result"]),
        "full-set comparison changed",
    )
    integrity = store.json(store.get("paper/current_integrity"))
    bundle = store.json(store.get("research_manuscript_bundle"))
    require(
        bundle["ledger_ref"] == integrity.get("ledger_ref")
        and store.json(bundle["manifest_ref"])["ledger_ref"] == bundle["ledger_ref"],
        "paper evidence ledger changed",
    )
    ledger = store.json(bundle["ledger_ref"])
    verify_evidence_ledger(store, ledger)
    measured = {k for k, v in ledger["observations"].items() if v["status"] == "success"}
    require(
        measured == integrity["reexecuted"].keys() == integrity.get("screens", {}).keys(),
        "incomplete measurement screening or replay",
    )
    attribution = store.json(integrity["attribution"])
    require(
        integrity["candidate_id"] == attribution["candidate_id"] == selected_id,
        "attribution bound to a different candidate",
    )
    controls = attribution["judgment"]["supporting_control_ids"]
    require(
        controls and set(controls) <= attribution["eligible_controls"].keys(),
        "no supported mechanism",
    )
    for identifier in controls:
        group, _, _ = identifier.rsplit("/", 2)
        matched = _observation(store, group + "/matched")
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
            and control.protocol_hash == matched.protocol_hash
            and sign * (matched.value - control.value) > 0,
            "control comparison changed",
        )
    compliance = store.json(integrity["specification"])
    require(
        compliance["decision"]["supported"]
        and compliance["code_ref"] == selected.code_ref
        and compliance["observation_id"] == selected_id,
        "rule check changed",
    )
    require(
        integrity["alignment"]["supported"] and integrity["mechanical_status"] == "pass",
        "alignment or mechanical check failed",
    )
    citations = integrity["citations"]
    require(
        not citations["corrections"]
        and citations["cited_count"]
        and citations["cited_count"] == len(citations["verified"]),
        "incomplete citation checks",
    )
    require(
        {selected_id, baseline.id, *controls} <= integrity["reexecuted"].keys(),
        "missing re-execution",
    )
    for obs_id, ref in integrity["reexecuted"].items():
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
    review = store.json(store.get("live_review"))
    require(store.json(review["review_ref"])["score"] == review["score"], "score changed")
    report.update(
        gain_percent=fmean(gains),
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
    gains = [v["gain_percent"] for v in successes.values()]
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
        "successes": len(gains),
        "failures": len(runs) - len(incomplete) - len(gains),
        "success_percent": 100 * len(gains) / len(roster) if complete else None,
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
            if gains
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
