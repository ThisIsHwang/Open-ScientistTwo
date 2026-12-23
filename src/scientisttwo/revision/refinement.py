"""Test one meta-review-driven method change on the existing paper's frozen materials."""
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from ..models import Profile, Record
from ..research.contracts import ResultComparison
from ..research.paper import Attribution
from ..store import IntegrityError, canonical, digest
from .paths import INVALID_PLAN, MARKER, method_name
from .dispatch import DiscardedProgram
from .ledger import Ledger, publish
from .screening import candidate as execute_candidate
from .project import public_text
from .sandbox import Worker
from .stages import Judgment, Program, ProgramEdits, edit_program


Text = Annotated[str, Field(pattern=r"\S", max_length=4000)]
Component = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")]


class Change(Record):
    hypothesis: Text
    modification: Text
    components: list[Component] = Field(min_length=1, max_length=6)


class Proposal(Change):
    incumbent: Text
    metric: Text
    metric_excerpt: Text
    direction: Literal["maximize", "minimize"]
    unit: Text
    protocol: Text
    n: int = Field(gt=0, strict=True)
    files: list[Text] = Field(min_length=1, max_length=18)


class Strategy(Record):
    proposal: Proposal | None
    limitations: Text


class Adjustment(Record):
    change: Change | None
    limitations: Text


class Removal(Record):
    component: Component
    rationale: Text
    known_confounds: list[Text] = Field(default_factory=list, max_length=8)


class Ablations(Record):
    removals: list[Removal] = Field(max_length=6)


class Measurement(Record):
    metric: str
    unit: str
    n: int
    units_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    value: int | float
    diagnostics: dict


def _program(body, component, parent=None):
    # Never re-author the selected method for the ablation. The controller owns
    # the paired invocations. The scientific reviewers must still check the code.
    control, call = ("incumbent", "evaluate('incumbent', None)") if component is None else (
        "ablated", f"evaluate('revised', {component!r})")
    if parent is not None:
        # Run the exact selected implementation before loading its successor.
        body = parent["implementation"] + "\n_parent_arm = evaluate('revised', None)\n" + body
        call = "_parent_arm"
    return body + f"""

import json as _json
_results = {{"revised": evaluate('revised', None), "{control}": {call}}}
_checks = {{name: row.pop("checks") for name, row in _results.items()}}
print(_json.dumps(dict(results=_results, checks=_checks), allow_nan=False, separators=(',', ':')))
"""


def _compare(output, proposal, prior=None, *, incumbent=None):
    control = "incumbent" if prior is None else "ablated"
    results, checks = output["results"], output["checks"]
    if not isinstance(results, dict) or not isinstance(checks, dict) or (
            set(results) != set(checks) or set(results) != {control, "revised"}):
        raise ValueError("Missing matched arms")
    for name, row in results.items():
        tests = checks[name]
        if not isinstance(tests, dict) or not tests or not all(ok is True for ok in tests.values()):
            raise ValueError("Failed protocol checks")
        arm = Measurement.model_validate(row, strict=True)
        if (arm.metric, arm.unit, arm.n) != (proposal.metric, proposal.unit, proposal.n):
            raise ValueError("Changed full-set metric, unit or sample size")
    revised = results["revised"]
    if revised["units_sha256"] != results[control]["units_sha256"]:
        raise ValueError("Unmatched evaluation units")
    if prior is not None and canonical(revised) != canonical(prior["results"]["revised"]):
        raise ValueError("Intact method was not reproduced")
    if incumbent is not None and (
            canonical(results["incumbent"]) != canonical(incumbent["results"]["revised"])
            or canonical(checks["incumbent"]) != canonical(incumbent["checks"]["revised"])):
        raise ValueError("Improved incumbent was not reproduced")
    gain = revised["value"] - results[control]["value"]
    if not math.isfinite(gain):
        raise ValueError("Non-finite difference")
    return gain if proposal.direction == "maximize" else -gain


class _Retain(Exception):
    """A scientific stop. Dispatch, budget and integrity errors must propagate."""


@dataclass
class _Cycle:
    ledger: Ledger
    worker: Worker
    folder: Path
    prefix: str
    stem: str

    def ask(self, name, role, payload, schema):
        answer = self.ledger.ask(f"{self.prefix}/{name}", role, payload, schema)
        publish(self.folder / f"{self.stem}-{name}.json", canonical(answer))
        return answer

    def execute(self, name, code, task):
        publish(self.folder / f"{self.stem}-{name}.py", code.encode())
        receipt = execute_candidate(self.ledger, f"{self.prefix}/{name}", self.worker, code, task)
        if receipt["source"] != digest(code.encode()):
            raise IntegrityError("Changed method or ablation source")
        publish(self.folder / f"{self.stem}-{name}.json", canonical(receipt))
        return receipt


def _candidate(cycle, inputs, common, proposal, parent):
    plan = proposal.model_dump()
    files = proposal.files
    incumbent = {} if parent is None else dict(incumbent_source=parent["implementation"])
    previous = {}
    edit_base = None
    for attempt in range(4):
        name = f"comparison-{attempt}"
        excerpts = inputs.excerpts(files)
        request = dict(
            **common, **incumbent, plan=plan, files=excerpts, previous=previous, instruction=(
                "Implement the fixed proposal. Define evaluate(method, omit) in Python. The controller "
                "calls it for ('revised', None) and ('incumbent', None), then in a separate run for "
                "('revised', None) and ('revised', component ID) for EACH declared component. Omit "
                "only that component. If incumbent_source is supplied, the driver runs that exact "
                "source first as the incumbent. In this case provide a standalone revised implementation "
                "without future imports or references to _parent_arm. Preserve the original objective "
                "and protocol. Use the same evaluator and reset state and seeds per "
                "call. Compute from the complete frozen data. Never hard-code outcomes, change the "
                "plan, inspect credentials or use network. Assert coverage, leakage checks, guardrails "
                "and incumbent reproduction. Return a fresh dict per call with exactly metric, unit, n, "
                "value (finite number), units_sha256 (lowercase SHA256 of actual full ordered unit IDs, "
                "splits and seeds), diagnostics (deterministic dict with guardrails and limitations), "
                "checks (nonempty dict of named boolean tests). Do not print or call evaluate. Keep both "
                "rows together below 40000 JSON characters. Execution uses python -I -B - in /work, "
                "read-only /src, CPU, <2 GiB. Request essential additional_files with a comment in code "
                f"or provide the full implementation with []. Time limit {inputs.config.experiment_seconds}s."
            ))
        if edit_base is None:
            try:
                program = cycle.ledger.ask(f"{cycle.prefix}/{name}/code", "full_set_engineer", request, Program)
            except DiscardedProgram as discard:
                if discard.next_action == "generate" and not parent:
                    continue
                if not parent:
                    raise IntegrityError("Missing method implementation for verified edits")
                edit_base = parent["implementation"]
                continue
        else:
            edits = cycle.ask(name + "-edits", "full_set_engineer", dict(
                plan=plan, problem=previous, source=digest(edit_base.encode()),
                incumbent_source=digest(parent["implementation"].encode()),
                numbered_source="\n".join(f"{i} | {line}" for i, line in enumerate(edit_base.split("\n"), 1)),
                instruction=(
                    "Implement the frozen refinement as a small set of independent nonoverlapping edits "
                    "against numbered_source. Use inclusive 1-based line numbers. Return full replacement "
                    "lines with exact Python indentation and without prefixes. Empty text deletes lines. "
                    "The controller runs the original intact incumbent before your revised program. "
                    "Your edited source must also work alone for the new component removals. Preserve "
                    "the matched evaluator, all seeds, coverage checks, data, scoring and diagnostics. "
                    "Keep unchanged code intact. Do not reference _parent_arm. No external tools, printing, "
                    "file requests or additional output. Implement the following contract via edits only. "
                    + request["instruction"].split(" Request essential additional_files")[0]
                    + f" Time limit {inputs.config.experiment_seconds}s.")), ProgramEdits)
            try:
                program = edit_program(edit_base, edits)
            except ValueError as exc:
                previous = dict(reason=str(exc))
                continue
        if program.additional_files:
            files = program.additional_files + files
            previous = dict(reason="Requested excerpts supplied where available.")
            continue
        body = public_text(program.code)
        if parent and body.strip() == parent["implementation"].strip():
            raise _Retain("The ablation-driven implementation did not change.")
        code = _program(body, None, parent)
        execution = cycle.execute(name, code, dict(plan=plan, component=None,
                                                   parent=parent["source"] if parent else None))
        if execution["ok"]:
            break
        if edit_base is not None:
            edit_base = body
            previous = dict(execution=execution)
        else:
            previous = dict(code=code, execution=execution)
    else:
        raise _Retain("No executable full-set comparison within the implementation budget.")

    output = execution["output"]
    try:
        gain = _compare(output, proposal, incumbent=parent["measured"] if parent else None)
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise _Retain("Invalid, unmatched or incomplete full-set measurements.") from exc
    context = dict(**common, plan=plan, code=code, files=excerpts, execution=execution, gain=gain)
    check = cycle.ask("check", "experiment_critic", dict(
        **context, instruction=(
            "Verify the prespecified target and direction against the paper, faithful incumbent "
            "reproduction, actual hypothesis change, full population and matched evaluator, seeds, "
            "constraints and unit hashes using the code, sources and outputs. Reject leakage, fabricated "
            "values, proxy changes, missing evidence or unverifiable claims. A negative result is valid."
        )), Judgment)
    if not check.valid:
        raise _Retain("Invalid comparison. " + check.explanation)
    comparison = cycle.ask("decision", "result_comparison", dict(
        **context, critique=check.model_dump(), instruction=(
            "Compare the measured revision with its incumbent on all metrics and the meta-critique. "
            "Good requires strict gain on the unchanged full-set objective, a defensible scientific "
            "improvement and all guardrails satisfied. Otherwise return Bad and retain the incumbent."
        )), ResultComparison)
    if gain <= 0:
        raise _Retain("No strict improvement over the incumbent.")
    if comparison.decision != "Good":
        raise _Retain("Comparison rejected. " + comparison.reason)
    evidence = dict(id=cycle.prefix + "/comparison", valid=True, question=proposal.hypothesis,
                    plan=plan, method=program.rationale, implementation=body, source=execution["source"],
                    measured=output, interpretation_limits=check.explanation + " " + comparison.reason)
    return evidence, dict(**context, decision=comparison.model_dump())


def _ablate(cycle, candidate, context):
    batch = cycle.ask("ablation-plan", "ablation_planner", dict(
        **context, instruction=(
            "Plan one matched removal for EACH declared component ID, exactly once. Explain the "
            "invariants and what the control isolates. List known confounds. Return [] if no "
            "faithful ablation plan is possible."
        )), Ablations)
    if sorted(r.component for r in batch.removals) != sorted(candidate["plan"]["components"]):
        raise _Retain("The ablation plan does not cover each declared component exactly once.")

    # Each comparison uses the same implementation. Transmit its source only
    # once, with the exact appended driver for each matched control.
    body = candidate["implementation"]
    controls = {}
    eligible = []
    failed = []
    for index, removal in enumerate(batch.removals, 1):
        name = "ablation" if len(batch.removals) == 1 else f"ablation-{index}"
        control_id = f"{cycle.prefix}/{name}"
        code = _program(body, removal.component)
        result = cycle.execute(name, code, dict(plan=candidate["plan"], component=removal.component,
                                                 parent=candidate["source"]))
        if not result["ok"]:
            failed.append(control_id)
            continue
        try:
            effect = _compare(result["output"], Proposal.model_validate(candidate["plan"]),
                              prior=candidate["measured"])
        except (ValueError, KeyError, TypeError, OverflowError):
            failed.append(control_id)
            continue
        controls[control_id] = dict(removal=removal.model_dump(), driver=code[len(body):],
                                    source=result["source"], effect=effect, measured=result["output"])
        if effect > 0 and not removal.known_confounds:
            eligible.append(control_id)
    if failed:
        raise _Retain("Failed or unmatched ablations: " + ", ".join(failed))

    finding = cycle.ask("attribution", "ablation_critic", dict(
        **context, measured_controls=controls, eligible_controls=eligible, instruction=(
            "Assess all controls, including adverse effects. Each driver is appended to the revised "
            "implementation. Positive effect means removal hurt the objective. Check isolation, data, "
            "budget, seeds, grading, tuning, leakage and confounds. Cite only actual isolated gains "
            "from eligible_controls in supporting_control_ids. Good requires attributable gains. "
            "Use Refine for an actionable methodological weakness and Reject otherwise."
        )), Attribution)
    support = finding.supporting_control_ids
    if (len(set(support)) != len(support) or not set(support) <= set(eligible)
            or finding.decision == "Reject" or (finding.decision == "Good" and not support)):
        raise _Retain("Attribution not established. " + finding.reason)
    evidence = [
        dict(id=identifier, valid=True, question=row["removal"]["rationale"],
             method="Remove " + row["removal"]["component"], source=row["source"],
             measured=row["measured"], removal_effect=row["effect"],
             known_confounds=row["removal"]["known_confounds"], supports_attribution=identifier in support)
        for identifier, row in controls.items()
    ]
    candidate["attribution"] = finding.model_dump()
    return evidence, finding


def _superseded(item):
    # Retain prior objective, exact point estimates, unit hashes and adverse
    # effects. Diagnostics and code remain available in the sealed receipts.
    summary = {k: v for k, v in item.items() if k not in ("implementation", "measured")}
    arms = {name: {k: v for k, v in row.items() if k != "diagnostics"}
            for name, row in item["measured"]["results"].items()}
    return dict(**summary, superseded=True, measured=dict(results=arms))


def refine_method(ledger, inputs, worker, folder, key, tex, review, meta, history):
    """Only verified improvement and attribution authorize a new manuscript."""
    if meta["decision"] != "Refine":
        raise IntegrityError("Method refinement requires a Refine decision")
    prefix = key + "/method"

    def finish(reason, evidence=None):
        report = dict(promoted=bool(evidence), reason=reason, evidence=evidence or [])
        publish(folder / (method_name(ledger.store, key) + "-assessment.json"), canonical(report))
        return evidence or [], reason

    common = dict(manuscript=tex, review=review, meta_review=meta, previous_experiments=history,
                  author_requirements=inputs.config.author_guidelines, all_paths=sorted(inputs.files))
    # Give the planner protocol descriptions and source excerpts before it
    # freezes the primary outcome, population and experiment design.
    references = [p for p in inputs.catalog if p.endswith((".md", ".txt", ".py", ".R"))]
    references.sort(key=lambda path: not path.endswith((".md", ".txt")))
    cycle = _Cycle(ledger, worker, folder, prefix, "method")
    strategy = cycle.ask("plan", "method_disposition", dict(
        **common, materials=inputs.excerpts(references, limit=60000), instruction=(
            "Resolve the meta-critique with ONE substantive, testable change to the current method. "
            "Name the incumbent, revised hypothesis, modification, removable component IDs and frozen "
            "data/code files in priority order. Preserve the paper's primary metric, its direction, unit, splits, seeds, "
            "budget, scoring, guardrails and full population. Specify n (full evaluation units) and "
            "the protocol before coding. Copy a verbatim metric_excerpt from the manuscript containing "
            "the metric name. Never select a convenient subset, proxy or outcome after seeing results. "
            "Use only the supplied archive and offline Python. Return proposal=null and explain why in "
            "limitations if a faithful full-set comparison and removal are not feasible, including when "
            "a descriptive paper has no legitimate improvement target.")), Strategy)
    proposal = strategy.proposal
    if proposal is None:
        return finish(strategy.limitations)

    def normalize(value):
        return " ".join(value.casefold().split())

    if method_name(ledger.store, key) == "method-resolved":
        marker = ledger.store.json(ledger.store.get(MARKER))
        if marker["plan"] != digest(canonical(strategy)):
            raise IntegrityError("Path correction does not match original strategy")
        proposal = proposal.model_copy(update=dict(files=marker["files"]))
        publish(folder / "method-resolved-proposal.json", canonical(proposal))
    excerpt = normalize(proposal.metric_excerpt)
    if (excerpt not in normalize(tex) or normalize(proposal.metric) not in excerpt
            or normalize(proposal.incumbent) == normalize(proposal.hypothesis)
            or len(set(proposal.components)) != len(proposal.components)
            or not set(proposal.files) <= inputs.files.keys()):
        return finish(INVALID_PLAN)

    prior, parent = [], None
    limits = [strategy.limitations]
    for step in range(Profile.named("paper").ablation_rounds + 1):
        if step:
            cycle = _Cycle(ledger, worker, folder, f"{prefix}/refinement-{step}",
                           f"method-refinement-{step}")
            common = dict(common, previous_experiments=history + prior)
            adjustment = cycle.ask("plan", "method_disposition", dict(
                **common, incumbent_source=parent["implementation"], instruction=(
                    "Use the prior ablation critique, including adverse controls, to revise the "
                    "previously improved method. Specify a changed hypothesis, implementation change "
                    "and removable component IDs. The prior improved method is now the incumbent. "
                    "The metric, unit, direction, full population, protocol and data cannot change. "
                    "Return change=null if there is no defensible refinement."
                )), Adjustment)
            change = adjustment.change
            if (change is None or normalize(change.hypothesis) == normalize(proposal.hypothesis)
                    or len(set(change.components)) != len(change.components)):
                return finish("No viable ablation-driven refinement. " + adjustment.limitations)
            proposal = proposal.model_copy(update=dict(incumbent=proposal.hypothesis,
                                                        **change.model_dump()))
            limits.append(adjustment.limitations)
        try:
            candidate, context = _candidate(cycle, inputs, common, proposal, parent)
            controls, finding = _ablate(cycle, candidate, context)
        except _Retain as stop:
            return finish(str(stop))
        if finding.decision == "Good":
            return finish(" ".join(limits), [candidate, *controls, *prior])
        prior.extend(_superseded(item) for item in (candidate, *controls))
        parent = candidate
    return finish("Ablation refinement allowance exhausted. " + finding.reason)
