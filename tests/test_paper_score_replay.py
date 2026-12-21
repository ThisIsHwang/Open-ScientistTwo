"""Score reproduction follows the completed method and runs separately."""

import pytest

from scientisttwo.research.coe import DIMENSIONS, assess, result_stands
from scientisttwo.research.paper import EvidenceUnavailable, FINAL_REVIEW
from scientisttwo.research.posthoc import verify_scores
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
            assert roles[-1] == "paper_alignment" and store.get("paper/result")
            assert phase != "final" and not store.get("live_final")
            replays.append(key)
        return execute(key, candidate, phase, **kwargs)

    monkeypatch.setattr(controller.runner, "execute", observe)
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert not replays and not store.get("live_frozen") and not store.get("live_final")
    audit = verify_paper(store, controller.config)[0]
    assert audit["posthoc_score_verification"] == "not_run"
    assert not audit["result_stands"]
    assert audit["coe_checks"]["score_verification"] == "unverified"
    store.set("paper/posthoc-status", "pass")
    with pytest.raises(IntegrityError, match="Missing post-hoc"):
        verify_paper(store, controller.config)
    store.set("paper/posthoc-status", "not_run")
    verified = verify_scores(controller)
    assert verified["result_stands"] is True and verified["coe_checks"] == dict.fromkeys(DIMENSIONS, "pass")
    assert verified["coe_report_refs"] == [store.get("paper/integrity/" + FINAL_REVIEW)]
    proof = store.json(store.get("paper/current_integrity"))
    ref = store.get("paper/score_replay")
    receipt = store.json(ref)
    checks = receipt["checks"]
    best = proof["candidate_id"]
    assert {best, "method/0/ablation/0/0/control", "method/0/rebuttal/0/0/control"} <= checks.keys()
    assert len(checks) == len(set(replays)) == len(replays)
    audit = verify_paper(store, controller.config)[0]
    assert audit["verified_score_replays"] == len(checks) and audit["result_stands"] is True
    assert controller.run() == state
    store.set("paper/posthoc-complete", None)
    with pytest.raises(IntegrityError, match="Missing post-hoc"):
        verify_paper(store, controller.config)
    store.set("paper/posthoc-status", "running")
    assert verify_paper(store, controller.config)[0]["posthoc_score_verification"] == "running"
    verify_scores(controller)
    assert store.get("paper/posthoc-complete") == ref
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
    assert state["status"] == "complete"
    with pytest.raises(EvidenceUnavailable, match="Score re-execution failed"):
        verify_scores(controller)
    assert store.get("paper/result") and not store.get("live_final")
    assert store.get("live_state") == state
    assert store.get("paper/posthoc-status") == "failed"
    assert assess(store, 0)["result_stands"] is False
    assert assess(store, 0)["coe_checks"]["score_verification"] == "fail"
    assert not store.get("paper/score_replay")


def test_score_audit_covers_supplied_results_without_an_indexer_role(study):
    controller, store, roles = study
    assert controller.run()["outcome"] == "development_improvement"
    assert "paperorchestra_bindings" not in roles
    proof = store.json(store.get("paper/current_integrity"))
    measured = set(proof["evidence_ids"]) & set(proof["observed"])
    verify_scores(controller)
    receipt = store.json(store.get("paper/score_replay"))
    assert "baseline/subset" in receipt["checks"] and measured <= receipt["checks"].keys()
    verify_paper(store, controller.config)
    receipt["checks"].pop("baseline/subset")
    store.set("paper/score_replay", store.put_json(receipt))
    with pytest.raises(IntegrityError, match="Score replay differs"):
        verify_paper(store, controller.config)


def test_posthoc_verdict_requires_explicit_pass_in_all_four_dimensions():
    import itertools

    for statuses in itertools.product(("pass", "fail", "unverified", None), repeat=4):
        outcomes = {k: v for k, v in zip(DIMENSIONS, statuses, strict=True) if v}
        assert result_stands(outcomes) is (statuses == ("pass",) * 4)


def test_only_retained_correction_decides_the_posthoc_verdict(study):
    controller, store, roles = study
    from scientisttwo.research.paper import FINAL_CORRECTION

    original = controller.backend.responder

    def correction(role, inputs):
        response = original(role, inputs)
        if role == "paper_alignment" and roles.count(role) == 1:
            response.update(supported=False, corrections=["Clarify how the control was run."])
        return response

    controller.backend.responder = correction
    state = controller.run()
    assert state["status"] == "complete"
    audit = verify_scores(controller)
    reports = [store.get("paper/integrity/" + stage) for stage in (FINAL_REVIEW, FINAL_CORRECTION)]
    assert audit["coe_report_refs"] == reports
    assert store.json(reports[0])["alignment"]["supported"] is False
    assert store.json(reports[1])["alignment"]["supported"] is True
    assert audit["result_stands"] and store.get("live_state") == state
    store.set("paper/integrity/" + FINAL_CORRECTION, None)
    assert not assess(store, audit["verified_score_replays"])["result_stands"]


def test_source_classification_error_reaches_existing_writer_correction(study):
    controller, store, roles = study
    scripted = controller.backend.responder

    def missing(role, inputs):
        output = scripted(role, inputs)
        if role == "paper_alignment" and roles.count(role) == 1:
            output["score_claims"] = []
        return output

    controller.backend.responder = missing
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("paper_alignment") == 2 and not store.get("paper/score_replay")
    first = store.json(store.get("paper/integrity/" + FINAL_REVIEW))
    assert "No local score" in first["score_review_error"]
    assert verify_scores(controller)["result_stands"] is True
    receipt = store.json(store.get("paper/score_replay"))
    assert any(c["kind"] == "measured" for c in receipt["claim_checks"])
    receipt["claim_checks"].pop()
    store.set("paper/score_replay", store.put_json(receipt))
    with pytest.raises(IntegrityError, match="lost its manuscript evidence"):
        verify_paper(store, controller.config)
