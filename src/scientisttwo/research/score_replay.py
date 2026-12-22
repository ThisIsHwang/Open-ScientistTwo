"""ScientistTwo §4.2 I1: reproduce the reviewed measurements after the final Writer correction."""

import math
import re

from ..live.evaluation import metric_specs, observation_metrics
from ..store import IntegrityError, canonical, digest
from . import score_claims

POLICY = "frozen-manuscript-v1"


def _historical_score_candidates(latex, ledger):
    """Find additional replay candidates, never proof of a claim's meaning.

    Include all ambiguous matches at the precision shown in the manuscript.
    Publication targets, seed IDs, labels and TeX dimensions are not scores.
    """
    from ..integrations.paperorchestra.citations import without_comments
    from ..integrations.paperorchestra.manuscript_binding import _body, _SYNTAX

    start, end = _body(latex)
    body = _SYNTAX.sub(" ", without_comments(latex[start:end])).replace(r"\%", "%")
    tokens = set(re.findall(
        r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][-+]?\d+)?%?(?!\w)", body))
    # Group by display precision so matching is independent of the number
    # of repeated measurements or appearances in the submitted document.
    displayed = {}
    for token in tokens:
        literal = token.rstrip("%").lower()
        value = float(literal)
        if not math.isfinite(value):
            continue
        scale = 100 if token.endswith("%") else 1
        mantissa, _, exponent = literal.partition("e")
        decimals = len(mantissa.partition(".")[2])
        precision = decimals - (int(exponent) if exponent and len(exponent) <= 4 else 0)
        precision = min(15, max(-15, precision))
        displayed.setdefault((scale, precision), set()).add(round(value, precision))
    for key, entry in ledger["entries"].items():
        if entry.get("kind") not in ("measured", "derived"):
            continue
        values = [entry["value"], *(row["value"] for row in entry.get("per_seed", ()))]
        if any(round(value * scale, precision) in numbers
               for (scale, precision), numbers in displayed.items()
               for value in values
               if precision > 0 or float(value * scale).is_integer()):
            yield key


def reported_observations(store, integrity):
    """Resolve the frozen method, controls, cited results and their input observations.

    Candidate proposals / unrelated search history alone never trigger replay.
    Published comparisons are external numbers, not local execution records.
    """
    ledger = store.json(integrity["ledger_ref"])
    manuscript = store.json(integrity["manuscript_ref"])
    targets = {integrity["candidate_id"]}
    targets.update(score_claims.subjects(integrity.get("alignment", {})))
    targets.update(store.json(integrity["attribution"])["measured_controls"])
    for response in manuscript["concern_responses"]:
        targets.update(response["experiment_ids"])
    table_ids = set(manuscript.get("table_ids", ()))
    table_ids.update(ledger["figures"][fid]["table_id"] for fid in manuscript.get("figure_ids", ()))
    pending = []
    diagnostics = {entry["artifact_ref"]: key for key, entry in ledger["entries"].items()
                   if entry.get("kind") == "diagnostic"}
    for table_id in table_ids:
        table = ledger["tables"][table_id]
        if table.get("kind") == "diagnostic":
            pending.append(diagnostics[table["diagnostic_ref"]])
        else:
            pending.extend(table["evidence_ids"])
    # Resolve the exact document before considering additional history.
    from .manuscript import SUBMISSION_FORMAT
    from ..integrations.paperorchestra.manuscript_binding import verify_bound_manifest

    bundle = store.json(store.get("research_manuscript_bundle"))
    manifest = store.json(bundle["manifest_ref"])
    if (any(bundle[k] != integrity[k] for k in ("ledger_ref", "manuscript_ref", "latex_ref", "pdf_ref"))
            or any(manifest[k] != bundle[k] for k in ("ledger_ref", "manuscript_ref"))
            or manifest["files"]["main.tex"]["ref"] != bundle["latex_ref"]):
        raise IntegrityError("Score replay requires the exact reviewed manuscript")
    verify_bound_manifest(store, manifest)
    if manifest["writer"].get("submission_format") == SUBMISSION_FORMAT:
        # All supplied local measurements are in scope, even if rounded or
        # shown only in plots. Do not replay unrelated search trials by default.
        submission = store.json(integrity["reviewed_submission_ref"])
        if (submission["evidence_ids"] != integrity["evidence_ids"]
                or submission["ledger_ref"] != integrity["ledger_ref"]):
            raise IntegrityError("Replay material differs from the reviewed evidence")
        targets.update(integrity["evidence_ids"])
        targets.update(row["id"] for row in store.json(store.get("paper/baseline"))["reproduced"].values())
        if "score_claims" not in integrity.get("alignment", {}):
            pending.extend(_historical_score_candidates(store.read(bundle["latex_ref"]).decode(), ledger))
    else:
        # Preserve the exact replay policy of archived, indexed manuscripts.
        bindings = store.json(manifest["writer"]["bindings_ref"])
        pending.extend(span["evidence_id"] for span in bindings.get("numeric_values", ())
                       if span["location"] != "method_metadata")
        pending.extend(k for item in manuscript["claims"] for k in item["evidence_ids"])
    by_ref = {v["observation_ref"]: k for k, v in ledger["observations"].items()}
    visited = set()
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        item = ledger["entries"][key]
        if item.get("observation_id"):
            targets.add(item["observation_id"])
        targets.update(by_ref[ref] for ref in item.get("input_refs", ()) if ref in by_ref)
        pending.extend(item.get("input_ids", ()))
    # A documented execution failure is not a score. Never silently remove a
    # successful dependency just because its verification record disappeared.
    for identifier in targets - set(integrity["observed"]):
        record = ledger["observations"].get(identifier)
        if not record or record["status"] == "success":
            raise IntegrityError("Missing reported observation " + identifier)
    return sorted(targets.intersection(integrity["observed"]))


def measurement_checks(store, integrity, checks):
    """Bind the submitted score evidence to its exact subject and replay.

    Multiple metrics or occurrences backed by one execution use the same
    proof. External comparisons have no corresponding local score to rerun.
    """
    ledger = store.json(integrity["ledger_ref"])
    measured = {}
    for key, entry in ledger["entries"].items():
        if entry["kind"] != "measured" or entry["observation_id"] not in checks:
            continue
        if entry.get("numeric_provenance", "").startswith("paired-timing-measurements-"):
            continue  # Timing diagnostics do not belong to the benchmark metric contract.
        name = entry["observation_id"]
        record = ledger["observations"][name]
        if (entry["observation_ref"] != record["observation_ref"]
                or record["observation_ref"] != integrity["observed"][name]):
            raise IntegrityError("Mismatched observation for measured score " + key)
        obs = store.json(record["observation_ref"])
        metrics = obs["metrics"] or {obs["metric"]: obs["value"]}
        values = obs["metric_values"] or {obs["metric"]: obs["values"]}
        metric = entry["metric"]
        if (obs["protocol_hash"] != entry["protocol_hash"]
                or [r["seed"] for r in entry["per_seed"]] != store.json(obs["protocol_ref"])["seeds"]
                or entry["value"] != metrics[metric]
                or [r["value"] for r in entry["per_seed"]] != values[metric]):
            raise IntegrityError("Manuscript score differs from measurement " + key)
        measured[key] = {"observation_id": name, "metric": metric, "evidence_sha256": digest(canonical(entry)),
                         "check_ref": checks[name]}
    if {v["observation_id"] for v in measured.values()} != checks.keys():
        raise IntegrityError("Replayed observations lack manuscript score evidence")
    return measured


def _grid_matches(config, original, replay, protocol, store):
    """Reject cancelling drift even if each seed aggregate appears reproducible."""
    from ..live.benchmark_grid import require_paper_grid, verify_observation

    grid = require_paper_grid(config, verify_files=False)
    if grid is None:
        return False
    from ..live.review_sets import selected_set
    name = selected_set(original.id, original.phase)
    if name:
        if protocol is None:
            return False
        from ..live.download_sets import review_grid
        grid = review_grid(grid, name, store)
    seeds = grid.phase_seeds(original.phase)
    if protocol is not None:
        if (digest(canonical(protocol)) != original.protocol_hash or protocol["phase"] != original.phase
                or protocol.get("benchmark_grid") != grid.protocol(original.phase, original.benchmark_grid_sha256)):
            return False
        seeds = protocol["seeds"]
    for result in (original, replay):
        if any(not isinstance(row, dict) or set(row) != {"cell", "seed", "metrics"}
               or not isinstance(row["metrics"], dict) for row in result.metric_rows):
            return False
        verify_observation(config, result, grid, seeds=seeds)
    rules = metric_specs(config)
    for before, after in zip(original.metric_rows, replay.metric_rows, strict=True):
        if (before["cell"] != after["cell"] or before["seed"] != after["seed"]
                or any(abs(before["metrics"][k] - after["metrics"][k]) > rule.tolerance
                       for k, rule in rules.items())):
            return False
    return True


def matches(config, original, replay, *, protocol=None, store=None):
    """Check the executable, protocol and every declared aggregate, seed and cell score."""
    if (
        replay.id != "paper-recheck/" + digest(canonical(original))
        or original.status != "success" or replay.status != "success"
        or original.phase == "final" or replay.phase != original.phase
        or original.code_ref != replay.code_ref
        or not original.source_tree_ref or replay.source_tree_ref != original.source_tree_ref
        or not original.protocol_ref or replay.protocol_ref != original.protocol_ref
        or replay.protocol_hash != original.protocol_hash
    ):
        return False
    if (original.benchmark_grid_sha256 or replay.benchmark_grid_sha256
            or config.development.benchmark_grid):
        try:
            if not _grid_matches(config, original, replay, protocol, store):
                return False
        except (OSError, KeyError, ValueError, TypeError, OverflowError):
            return False
    first, second = (observation_metrics(config, o) for o in (original, replay))
    for key, rule in metric_specs(config).items():
        a = original.metric_values.get(key, original.values)
        b = replay.metric_values.get(key, replay.values)
        if (len(a) != len(b) or abs(first[key] - second[key]) > rule.tolerance
                or any(abs(x - y) > rule.tolerance for x, y in zip(a, b, strict=True))):
            return False
    return True


def verify(store, config, integrity):
    """Offline audit. Rebind both executions to the committed operation ledger."""
    from .audit import _observation
    from .paper import executed_proposal

    ref = store.get("paper/score_replay")
    if not ref:
        raise IntegrityError("Missing post-hoc score verification")
    receipt = store.json(ref)
    targets = reported_observations(store, integrity)
    if (receipt["policy"] != POLICY or receipt["integrity_ref"] != store.get("paper/current_integrity")
            or receipt["checks"].keys() != set(targets) or integrity["candidate_id"] not in targets):
        raise IntegrityError("Score replay differs from the frozen manuscript")
    for name in targets:
        proof_ref = receipt["checks"][name]
        proof = store.json(proof_ref)
        original = _observation(store, name)
        repeat = _observation(store, "paper-recheck/" + digest(canonical(original)))
        if (store.get("paper/reexecution/" + name) != proof_ref
                or proof.get("passed") is not True or original.id != name
                or canonical(store.json(proof["original"])) != canonical(original)
                or canonical(store.json(proof["repeat"])) != canonical(repeat)
                or not matches(config, original, repeat, protocol=store.json(original.protocol_ref), store=store)
                or executed_proposal(store, original) != executed_proposal(store, repeat)):
            raise IntegrityError("Score re-execution mismatch for " + name)
    if "research/score_claims.py" in config.implementation:
        measurements = measurement_checks(store, integrity, receipt["checks"])
        if (receipt.get("latex_ref") != integrity["latex_ref"]
                or receipt.get("measurement_checks") != measurements
                or receipt.get("claim_checks") != score_claims.bind(store, integrity, measurements)):
            raise IntegrityError("Score verification lost its manuscript evidence")
    return len(targets)


def run(controller, frozen):
    """Replay distinct measurements after review, before publishing a successful result."""
    from .audit import _observation

    store = controller.store
    ref = store.get("paper/current_integrity")
    integrity = store.json(ref)
    if (integrity["candidate_id"] != frozen["best"]["id"]
            or integrity["manuscript_ref"] != store.get("research_manuscript")):
        raise IntegrityError("Score replay requires the selected manuscript and code")
    if not store.get("paper/score_replay"):
        targets = reported_observations(store, integrity)
        if integrity["candidate_id"] not in targets:
            raise IntegrityError("Missing selected full measurement")
        if problem := score_claims.review_error(store, integrity):
            raise IntegrityError(problem)
        observations = [_observation(store, name) for name in targets]
        checks = controller.paper_reexecute("paper/frozen", observations)
        measurements = measurement_checks(store, integrity, checks)
        store.set("paper/score_replay", store.put_json({
            "policy": POLICY, "integrity_ref": ref, "checks": checks,
            "latex_ref": integrity["latex_ref"],
            "measurement_checks": measurements, "claim_checks": score_claims.bind(store, integrity, measurements),
        }, "paper-posthoc-score-verification"))
    verify(store, controller.config, integrity)
