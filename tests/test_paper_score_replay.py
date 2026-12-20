"""Score verification executes only after a submission is frozen, never per draft."""

import pytest

from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.research.score_replay import reported_observations
from scientisttwo.store import IntegrityError
from test_scientisttwo_v1 import make


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, roles = make(tmp_path, rebuttal=True)
    try:
        yield controller, store, roles
    finally:
        store.close()


def test_final_score_replay_follows_meta_covers_reported_dependencies_and_resumes(study, monkeypatch):
    controller, store, roles = study
    execute = controller.runner.execute
    replays = []

    def observe(key, candidate, phase, **kwargs):
        if key.startswith("paper-recheck/"):
            assert roles[-1] == "paper_meta" and store.get("live_frozen")
            assert phase != "final" and not store.get("live_final")
            replays.append(key)
        return execute(key, candidate, phase, **kwargs)

    monkeypatch.setattr(controller.runner, "execute", observe)
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    proof = store.json(store.get("paper/current_integrity"))
    ref = store.get("paper/score_replay")
    receipt = store.json(ref)
    checks = receipt["checks"]
    best = proof["candidate_id"]
    assert {best, "method/0/ablation/0/0/control", "method/0/rebuttal/0/0/control"} <= checks.keys()
    assert len(checks) == len(set(replays)) == len(replays)
    assert verify_paper(store, controller.config)[0]["verified_score_replays"] == len(checks)
    assert controller.run() == state
    assert len(replays) == len(checks)

    # A detached claim list cannot suppress measurements in the reviewed source.
    manuscript = store.json(proof["manuscript_ref"])
    manuscript.update(claims=[], table_ids=[], figure_ids=[])
    with pytest.raises(IntegrityError, match="exact reviewed manuscript"):
        reported_observations(store, dict(proof, manuscript_ref=store.put_json(manuscript)))
    original = store.json(checks[best])
    store.set("paper/score_replay", None)
    with pytest.raises(IntegrityError, match="Missing post-hoc"):
        verify_paper(store, controller.config)
    store.set("paper/score_replay", ref)
    checks[best] = store.put_json(dict(original, repeat=original["original"]))
    store.set("paper/reexecution/" + best, checks[best])
    store.set("paper/score_replay", store.put_json(receipt))
    with pytest.raises(IntegrityError, match="re-execution mismatch"):
        verify_paper(store, controller.config)


def test_score_drift_prevents_verified_publication_even_if_aggregate_is_unchanged(study, monkeypatch):
    controller, store, _ = study
    execute = controller.runner.execute

    def drift(key, candidate, phase, **kwargs):
        result = execute(key, candidate, phase, **kwargs)
        if key.startswith("paper-recheck/") and len(result.values) >= 2:
            changed = list(result.values)
            changed[0] += 0.001
            changed[1] -= 0.001
            return result.model_copy(update={
                "values": changed, "metric_values": {**result.metric_values, result.metric: changed}
            })
        return result

    monkeypatch.setattr(controller.runner, "execute", drift)
    state = controller.run()
    assert state["status"] == "blocked" and state["outcome"] == "paper_evidence_incomplete", state
    assert "Score re-execution failed" in state["reason"]
    assert store.get("live_frozen") and not store.get("live_final")
    assert not store.get("paper/score_replay")

def test_numeric_prose_without_tables_or_figures_is_replayed(study):
    controller, store, _ = study
    respond = controller.backend.responder

    def prose(role, inputs):
        value = respond(role, inputs)
        if role == "paperorchestra_bindings":
            value.update(table_ids=[], figure_ids=[])
        return value

    controller.backend.responder = prose
    assert controller.run()["outcome"] == "development_improvement"
    bundle = store.json(store.get("research_manuscript_bundle"))
    ledger = store.json(bundle["ledger_ref"])
    writer = store.json(bundle["manifest_ref"])["writer"]
    bindings = store.json(writer["bindings_ref"])
    measured = {ledger["entries"][span["evidence_id"]]["observation_id"]
                for span in bindings["numeric_values"]
                if ledger["entries"][span["evidence_id"]]["kind"] == "measured"}
    receipt = store.json(store.get("paper/score_replay"))
    assert "baseline/subset" in measured and len(measured) >= 5
    assert measured <= receipt["checks"].keys()
    verify_paper(store, controller.config)
    receipt["checks"].pop("baseline/subset")
    store.set("paper/score_replay", store.put_json(receipt))
    with pytest.raises(IntegrityError, match="Score replay differs"):
        verify_paper(store, controller.config)
