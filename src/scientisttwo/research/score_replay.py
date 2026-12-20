"""ScientistTwo §4.2 I1: reproduce reported measurements after manuscript freeze."""

from ..live.evaluation import metric_specs, observation_metrics
from ..store import IntegrityError, canonical, digest

POLICY = "frozen-manuscript-v1"


def reported_observations(store, integrity):
    """Resolve the frozen method, controls, cited results and their input observations.

    Candidate proposals / unrelated search history alone never trigger replay.
    Published comparisons are external numbers, not local execution records.
    """
    ledger = store.json(integrity["ledger_ref"])
    manuscript = store.json(integrity["manuscript_ref"])
    targets = {integrity["candidate_id"]}
    targets.update(store.json(integrity["attribution"])["measured_controls"])
    for response in manuscript["concern_responses"]:
        targets.update(response["experiment_ids"])
    table_ids = set(manuscript["table_ids"])
    table_ids.update(ledger["figures"][fid]["table_id"] for fid in manuscript["figure_ids"])
    pending = []
    diagnostics = {entry["artifact_ref"]: key for key, entry in ledger["entries"].items()
                   if entry.get("kind") == "diagnostic"}
    for table_id in table_ids:
        table = ledger["tables"][table_id]
        if table.get("kind") == "diagnostic":
            pending.append(diagnostics[table["diagnostic_ref"]])
        else:
            pending.extend(table["evidence_ids"])
    # PaperOrchestra binds numeric spans in prose independently of claims and
    # table/figure selection. Resolve them from the exact reviewed source.
    from ..integrations.paperorchestra.manuscript_binding import verify_bound_manifest

    bundle = store.json(store.get("research_manuscript_bundle"))
    manifest = store.json(bundle["manifest_ref"])
    if (any(bundle[k] != integrity[k] for k in ("ledger_ref", "manuscript_ref", "latex_ref", "pdf_ref"))
            or any(manifest[k] != bundle[k] for k in ("ledger_ref", "manuscript_ref"))
            or manifest["files"]["main.tex"]["ref"] != bundle["latex_ref"]):
        raise IntegrityError("Score replay requires the exact reviewed manuscript")
    verify_bound_manifest(store, manifest)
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
    # A failed supplement can be documented, but it cannot be verified as a score.
    return sorted(targets.intersection(integrity["observed"]))


def matches(config, original, replay):
    """Check the frozen executable, protocol, aggregate and corresponding seed scores."""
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
                or not matches(config, original, repeat)
                or executed_proposal(store, original) != executed_proposal(store, repeat)):
            raise IntegrityError("Score re-execution mismatch for " + name)
    return len(targets)


def run(controller, frozen):
    """Run once, after the last meta decision and before protected final grading."""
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
        observations = [_observation(store, name) for name in targets]
        checks = controller.paper_reexecute("paper/frozen", observations)
        store.set("paper/score_replay", store.put_json({
            "policy": POLICY, "integrity_ref": ref, "checks": checks,
        }, "paper-posthoc-score-verification"))
    verify(store, controller.config, integrity)
