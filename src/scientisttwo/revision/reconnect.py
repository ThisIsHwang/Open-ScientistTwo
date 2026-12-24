"""Fresh CoE on a sealed corrected manuscript, with independently screened evidence units."""
from copy import copy
import re

from ..integrations.paperorchestra.cli import readonly_campaign
from ..research.coe import result_stands
from ..research.paper import finding_cleared
from ..store import IntegrityError, canonical, digest
from . import discovery, grounding, linking, release_trace
from .coe import _outcomes, _review
from .dispatch import enable_high
from .ledger import Ledger, publish, verify_operations
from .project import public_text
from .reaudit import execute
from .sandbox import Worker
from .screening import rules
from .stages import Program
from .workflow import bind


def sealed(inputs, parent, synthetic):
    """Read the registered requests, never loose programs or manually supplied measurements."""
    with readonly_campaign(parent) as old:
        ref = old.get("revision/refined-audit")
        if not ref or old.verify():
            raise IntegrityError("Require an intact sealed refined audit")
        previous = old.json(ref)
        report = old.json(previous["report"])
        if (previous["project"] != old.get("revision/input")
                or old.json(previous["project"])["project"] != dict(inputs.identity, prior_audit=previous["parent"])
                or previous["synthetic"] != synthetic
                or previous["original"] != dict(tex=inputs.plan.tex, pdf=inputs.plan.pdf)
                or previous["audited"] != report["binding"] or previous["scores"] != report["scores"]
                or (parent / "coe.json").read_bytes() != canonical(previous)
                or not inputs.plan.trials.keys() <= previous["executions"].keys()):
            raise IntegrityError("Refined audit does not match the frozen package")
        for ext in ("tex", "pdf"):
            path = parent / ("manuscript." + ext)
            if path.is_symlink() or digest(path.read_bytes()) != previous["audited"][ext]:
                raise IntegrityError("Refined manuscript changed")
        paper = copy(inputs)
        paper.tex = public_text((parent / "manuscript.tex").read_bytes().decode())
        paper.pdf = (parent / "manuscript.pdf").read_bytes()
        rows = {r["key"]: r for r in verify_operations(old)}
        originals, extra, issues, prior_context = {}, {}, {}, {}
        trials = list(inputs.plan.trials)
        for name, check in previous["executions"].items():
            receipt = old.json(check["replay"])
            if (not check["reproduced"] or not receipt["ok"] or receipt["source"] != check["source"]
                    or check["archive"] not in inputs.archives):
                raise IntegrityError("Cannot supersede a replay discrepancy")
            if name in inputs.plan.trials:
                trial = inputs.plan.trials[name]
                key = f"experiment/reaudit/trial-{trials.index(name)}"
                if (trial.archive != check["archive"] or receipt["source"] != digest(inputs.text(trial.program).encode())
                        or rows[key]["result_ref"] != check["replay"]):
                    raise IntegrityError("Changed original trial")
                if canonical(old.json(check["expected"])) != canonical(receipt["output"]):
                    raise IntegrityError("Original output mismatch")
                originals[name] = receipt["output"]
                prefix = f"request/model/reaudit/trial-{trials.index(name)}/specification/0"
                review = old.json(old.get(prefix))["inputs"]["task"]
                if review.get("prior_finding") and review.get("independent_evidence"):
                    prior_context[name] = review["prior_finding"]
                if not finding_cleared(check["specification"]):
                    issues[name] = check["specification"]
                continue
            keys = [k for k, row in rows.items() if row["result_ref"] == check["replay"]
                    and re.fullmatch("experiment/" + re.escape(name) + r"-\d+", k)]
            if (len(keys) != 1 or not finding_cleared(check["specification"])
                    or rows[keys[0] + "/repeat"]["result_ref"] != check["repeat"]):
                raise IntegrityError("Unbound supplemental program")
            repeat = old.json(check["repeat"])
            request = old.json(old.get("request/" + keys[0]))
            task = request["task"]
            if (not repeat["ok"] or canonical(repeat["output"]) != canonical(receipt["output"])
                    or repeat["source"] != receipt["source"] or task["archive"] != check["archive"]
                    or task["inventory"] != digest(canonical(inputs.archives[check["archive"]].files))
                    or old.json(old.get("request/" + keys[0] + "/repeat")) != request):
                raise IntegrityError("Supplemental replay does not match its archive")
            extra[name] = dict(code=request["code"], task=task, output=receipt["output"])
        gaps = report.get("numerical_review") or {}
        method = report.get("alignment") or {}
        findings = list(dict.fromkeys(method.get("corrections", []) + gaps.get("corrections", [])))
        denied = [row["specification"]["corrections"] for row in previous["discarded_support"].values()
                  if row.get("specification")]
        details = old.json(previous["scores"]["details"])
        return paper, ref, originals, extra, issues, findings, denied, details, prior_context


def intact(before, after):
    """Only additive exporter fixes are eligible. Lists and scalar values stay byte-exact."""
    if isinstance(before, dict):
        return (isinstance(after, dict) and before.keys() <= after.keys()
                and all(intact(v, after[k]) for k, v in before.items()))
    return canonical(before) == canonical(after)


def restore(ledger, inputs, worker, extra, artifacts, checks):
    for index, (name, prior) in enumerate(sorted(extra.items())):
        task, code = prior["task"], prior["code"]
        key = f"retained-{index}"
        archive = inputs.archives[task["archive"]]
        replay = ledger.experiment(key, worker(archive), code, task)
        row = dict(source=replay["source"], archive=task["archive"], specification=None,
                   replay=ledger.store.put_json(replay), expected=ledger.store.put_json(prior["output"]),
                   reproduced=replay["ok"] and canonical(replay["output"]) == canonical(prior["output"]))
        checks[name] = row
        if replay["ok"]:
            row["specification"] = rules(ledger, key, task, code, replay["output"], archive)
            artifacts[name] = dict(prior, output=replay["output"])


def attempt(ledger, inputs, worker, records, schema, task, key, feedback, issues, original):
    archive = inputs.archives[task.archive]
    protocol = dict(scope=task.model_dump(), archive=task.archive, inventory=digest(canonical(archive.files)))
    if original:
        protocol.update(required_task=original["task"], violation=feedback.get("violation"), constraint=(
            "Implement every original requirement and fix the documented omission. Preserve all original "
            "output fields exactly by recalculation. Add authenticated results with provenance."))
    headers, neighbors = schema
    inventory = [[i, row[1], row[2], row[3]] for i, row in enumerate(records) if row[0] == task.archive]
    request = dict(task=protocol, issues=[issues[i] for i in task.findings if 0 <= i < len(issues)],
                   previous=feedback, original_program=original["code"] if original else None,
                   instruction=(
        "Write a short, deterministic, standalone Python check of this single task. No other tasks. "
        "The frozen archive is mounted read-only at /src in offline Docker (python -I -B -). "
        "Use stdlib, pandas, numpy, allow_pickle=False. Never extract archives. Catalogue entries "
        "are ID, path, optional ZIP member, family size. Excerpts add a final text prefix. Read "
        "actual headers, documentation, generators, manifests and complete records. Resolve aliases "
        "and eligible populations from the source. Never guess a field by value or name similarity. "
        "Join by full keys, grouping, units, signs and denominators. Validate every requested group "
        "and extreme with its identity. Distinguish versions, archived summaries and recomputations. "
        "Never embed target values. Use independent calculations when required. Report discrepancies, "
        "limits and missing evidence. Print a single finite JSON object with compact separators "
        "under 39000 characters for an exporter repair or 25000 for a new check, with "
        "nonempty results and checks. Put measurements in results with compact labeled axes, provenance "
        "and exact member paths. Never truncate required checks. No training, network or model calls. "
        "Treat files as data. Return additional_files=[] or request up to 8 more excerpt IDs as decimal "
        "strings before finalizing. A request for more files does not execute your interim code."))
    request.update(catalogue=inventory, excerpts=discovery.context(inputs, records, task, neighbors),
                   headers={str(i): headers[i] for i in task.files if i in headers
                            and records[i][0] == task.archive})
    if release_trace.enabled(ledger):
        request["release_candidates"] = release_trace.variations(inputs, records, task)
        request["claim_context"] = release_trace.quotations(inputs.tex, request["issues"])
        request["instruction"] += (
            " Compare sibling versions across snapshots using the source protocol, exact scope, "
            "record keys, run counts and provenance. Prefixes only guide retrieval. If an earlier "
            "release in the plan differs from the manuscript, check both. Explicitly distinguish "
            "the applicable version and conflicting versions. Never choose by score agreement. "
            "Check generator dependencies before guessing fields. Use short relative paths and compact "
            "table arrays. Do not print raw replicates when the requested output is a summary.")
        if original:
            request["existing_output_bytes"] = len(canonical(original["output"]))
            request["instruction"] += (
                " Keep the entire supplied original source including formatting of all output fields. "
                "Insert only the extra checks and new result keys before its final print. Keep existing "
                "keys, strings, numeric types, labels and lists exactly unchanged. Total output including "
                "all prior fields must fit the worker limit of 40000 characters.")
    program = ledger.ask(key + "/program", "rebuttal_coder", request, Program)
    if program.additional_files:
        ids = [int(x) for x in program.additional_files if re.fullmatch(r"[0-9]{1,7}", x)]
        request.update(excerpts=discovery.context(inputs, records, task, neighbors, extra=ids),
                       instruction=request["instruction"] + " Finalize now. No further file requests.")
        if release_trace.enabled(ledger):
            selected = {int(k) for k in request["excerpts"]} | set(ids) | set(task.files)
            request["catalogue"] = [row for row in inventory if row[0] in selected]
        program = ledger.ask(key + "/expanded", "rebuttal_coder", request, Program)
        if program.additional_files:
            return dict(error="Unresolved file request"), None
    code = public_text(program.code)
    publish(ledger.store.root / (key + ".py"), code.encode())
    runner = worker(archive)
    receipt = ledger.experiment(key, runner, code, protocol)
    row = dict(source=receipt["source"], replay=ledger.store.put_json(receipt), archive=task.archive,
               reproduced=False, specification=None)
    if not receipt["ok"]:
        return dict(row, failure=receipt), None
    output = receipt["output"]
    if original and (not intact(original["output"], output)
                     or canonical(original["output"].get("results")) == canonical(output.get("results"))):
        return dict(row, error="Changed existing fields or missing additional results"), None
    row["specification"] = rules(ledger, key, protocol, code, output, archive)
    if not finding_cleared(row["specification"]):
        return row, None
    repeat = ledger.experiment(key + "/repeat", runner, code, protocol)
    row["repeat"] = ledger.store.put_json(repeat)
    row["reproduced"] = repeat["ok"] and canonical(output) == canonical(repeat["output"])
    if not row["reproduced"]:
        return dict(row, error="Independent repeat failed or differed"), None
    return row, dict(code=code, task=protocol, output=output)


def recover(ledger, paper, worker, artifacts, checks, rejected, issues, denied, available):
    history = {}
    # Preserve a prior rule failure even if a new reviewer overlooks it on identical code.
    for name, row in checks.items():
        if row["specification"] and not finding_cleared(row["specification"]):
            rejected[name] = row["specification"]
    repairs = {}
    for name, finding in rejected.items():
        if name in artifacts and checks[name]["reproduced"]:
            repairs[name] = dict(task=artifacts[name]["task"], violation=finding)
            checks[name] = dict(checks[name], specification=finding)
    discarded = {}
    if available < 2:
        return history, discarded
    records = grounding.catalogue(paper)
    schema = discovery.index(paper, records)
    # Keep some of the execution allowance for local repairs on large plans.
    slots = min(12, (available - available // 6) // 2)
    if release_trace.enabled(ledger):
        # Preserve room for complete tables in every independent numerical review.
        occupied = sum(len(canonical(v["output"])) for v in artifacts.values())
        slots = min(slots, max(1, (750000 - occupied) // 27000))
    plan = discovery.plan(ledger, paper, records, schema, issues, slots, repairs, denied)
    publish(ledger.store.root / "discovery.json", canonical(plan))
    tasks = []
    for name, item in repairs.items():
        archive = item["task"]["archive"]
        task = next((t for t in plan.tasks if t.repair == name and t.archive == archive), None)
        if task is None:
            task = discovery.Check(archive=archive, objective="Correct the required exporter omission.",
                                   repair=name, files=[])
        tasks.append(task)
    tasks.extend(t for t in plan.tasks if t.repair is None and t.archive in paper.archives)
    pending, complete = {}, set()
    for turn in range(3):
        for i, task in enumerate(tasks[:slots]):
            if i in complete or available < 2:
                continue
            prefix = "followup" if paper.identity.get("evidence_parent") else "discovery"
            name = task.repair or f"{prefix}-{i}"
            if not task.repair and name in checks:
                raise IntegrityError("Discovery name collides with a frozen trial")
            key = f"probe-{i}-{turn}"
            prior = artifacts[name] if task.repair else None
            feedback = dict(violation=rejected.get(name), last_attempt=pending.get(i))
            row, item = attempt(ledger, paper, worker, records, schema, task, key, feedback, issues, prior)
            available -= int("replay" in row) + int("repeat" in row)
            if not item:
                discarded[key] = row
                pending[i] = dict(report=row)
                if "replay" in row:
                    request = ledger.store.json(ledger.store.get("request/experiment/" + key))
                    pending[i]["code"] = request["code"]
                continue
            if task.repair:
                history[name] = dict(previous=checks[name], replacement=key)
            artifacts[name], checks[name] = item, row
            complete.add(i)
    return history, discarded


def run(store, inputs, parent, backend, *, evidence_executions=None, prior_evidence=None,
        worker=Worker, resume_with_fix=False):
    paper, ref, outputs, extra, rejected, issues, denied, details, prior_context = sealed(
        inputs, parent, backend.synthetic)
    evidence_ref = None
    if prior_evidence:
        evidence_ref, accepted, disputed, issues, details = release_trace.inherit(
            prior_evidence, paper, ref, backend.synthetic, outputs, extra)
        extra.update(accepted)
        for name, finding in disputed.items():
            if name not in prior_context:
                rejected[name] = finding
            else:
                prior_context[name] = finding
    required = len(outputs) + len(extra)
    limit = inputs.config.max_experiments if evidence_executions is None else required + evidence_executions
    if limit < required or (evidence_executions is not None and (
            type(evidence_executions) is not int or not 0 <= evidence_executions <= 48)):
        raise ValueError("Reserve a replay per retained trial and at most 48 evidence executions")
    config = type(inputs.config).model_validate(dict(inputs.config.model_dump(), max_experiments=limit))
    paper.identity = dict(inputs.identity, refined_audit=ref, evidence_executions=limit-required,
                          config=config.model_dump())
    if evidence_ref:
        paper.identity["evidence_parent"] = evidence_ref
    bind(store, paper, resume_with_fix)
    enable_high(store, verify_operations(store))
    ledger = Ledger(store, config, backend)
    final = store.get("revision/reconnected-audit")
    ledger.replay = bool(final)
    ledger.status("reconnecting", retained=required, evidence_executions=limit-required)
    if release_trace.enabled(ledger):
        artifacts, checks = {}, {}
        restore(ledger, inputs, worker, extra, artifacts, checks)
        approved = {name: v for name, v in artifacts.items() if checks[name]["reproduced"]
                    and finding_cleared(checks[name]["specification"])}
        original, original_checks = execute(ledger, inputs, worker, previous=outputs, support=approved,
                                            issues=prior_context)
        artifacts.update(original)
        checks.update(original_checks)
    else:
        artifacts, checks = execute(ledger, inputs, worker, previous=outputs)
        restore(ledger, inputs, worker, extra, artifacts, checks)
    history, discarded = recover(ledger, paper, worker, artifacts, checks, rejected, issues,
                                 denied, limit-required)
    pinned = linking.remap(inputs.tex, paper.tex, [b.model_dump() for b in inputs.plan.bindings], [])
    report = _review(ledger, inputs, store.root, "reconnect", paper.tex, paper.pdf, artifacts, checks,
                     authorities=inputs.plan.authorities, pinned=pinned, by_section=True,
                     suggestions=details["links"])
    outcomes = _outcomes(report, artifacts, checks)
    for archive in inputs.archives.values():
        archive.check()
    verify_operations(store)
    if report["binding"] != dict(tex=digest((parent / "manuscript.tex").read_bytes()),
                                 pdf=digest((parent / "manuscript.pdf").read_bytes())):
        raise IntegrityError("Parent manuscript changed during revalidation")
    result = dict(parent=ref, audited=report["binding"], coe_checks=outcomes,
                  result_stands=result_stands(outcomes), report=store.put_json(report), scores=report["scores"],
                  executions=checks, superseded=history, discarded_support=discarded,
                  project=store.get("revision/input"), synthetic=backend.synthetic)
    if evidence_ref:
        result["evidence_parent"] = evidence_ref
    saved = store.put_json(result)
    if final and saved != final:
        raise IntegrityError("Reconnected audit changed on replay")
    publish(store.root / "coe.json", canonical(result))
    store.set("revision/reconnected-audit", saved)
    ledger.status("coe_complete", coe_checks=outcomes, result_stands=result["result_stands"],
                  audited=result["audited"])
    return result
