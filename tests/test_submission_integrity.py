"""The reviewed submission keeps its identity through final citation and code checks."""
import pytest

from scientisttwo.store import IntegrityError
from test_scientisttwo_v1 import make, verify_paper


def test_citation_review_triggers_correction_without_a_separate_peer_score(tmp_path):
    controller, store, roles = make(tmp_path)
    respond = controller.backend.responder
    corrected = []
    try:
        def inspect(role, inputs):
            value = respond(role, inputs)
            if role == "paper_references":
                assert inputs["bibliography"] and inputs["latex"]
                assert set(inputs["cited_keys"]) == inputs["retrieved_records"].keys()
                assert all(row["title"] for row in inputs["retrieved_records"].values())
                if roles.count(role) == 1:
                    value.update(supported=False, corrections=["Correct the cited method attribution."])
            if role == "paper_alignment":
                assert inputs["problem"]["reported_value"] == inputs["published_target"]["value"]
                assert inputs["citations"]["review"]["checked_keys"]
            if role == "paperorchestra_model" and inputs["scripted_previous_latex"]:
                corrected.append(inputs["upstream_role"])
                assert inputs["paper_draft_enhancement"]
                assert "Correct the cited method attribution." in inputs["prompt"]
                assert "--- CURRENT LATEX SOURCE ---" in inputs["prompt"]
            return value

        controller.backend.responder = inspect
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        assert roles.count("paper_references") == roles.count("paper_alignment") == 2
        assert roles.count("peer_summary") == 1
        assert roles.index("peer_review") < roles.index("paper_meta") < roles.index("paper_references")
        assert "paperorchestra_bindings" not in roles
        assert corrected == ["content_refinement"]
        assert verify_paper(store, controller.config)
        proof = store.json(store.get("paper/current_integrity"))
        proof["citations"]["review"]["reason"] = "Replaced after review"
        store.set("paper/current_integrity", store.put_json(proof))
        with pytest.raises(IntegrityError, match="reference review"):
            verify_paper(store, controller.config)
    finally:
        store.close()


def test_seed_and_evolved_ideas_share_the_executed_subset_parent(tmp_path):
    controller, store, roles = make(tmp_path)
    respond = controller.backend.responder
    evolved = []
    try:
        def inspect(role, inputs):
            if role == "evolve":
                assert inputs["parent"]["trial_id"] == "baseline"
                assert any(t["decision"]["decision"] == "Good" for t in inputs["attempts"])
                evolved.append(inputs["parent"]["parent_source_ref"])
            if role == "implement" and "parent" in inputs:
                assert inputs["parent"]["parent_source_ref"] == evolved[-1]
            if role == "full_set_critic":
                assert inputs["stage_contract"]["current_phase"] == "full"
                assert inputs["stage_contract"]["reference_role"] == "published_full_set"
                assert inputs["stage_contract"]["reference_observation_id"] is None
                assert "reproduced_delta" not in inputs["comparison"]
            return respond(role, inputs)

        controller.backend.responder = inspect
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        assert evolved and set(controller.baselines) == {"subset"}
        assert "baseline_engineer" not in roles
        assert verify_paper(store, controller.config)
        original = store.json(store.get("paper/current_integrity"))
        attribution = store.json(original["attribution"])
        attribution["judgment"]["reason"] = "Replaced after review"
        original["attribution"] = store.put_json(attribution)
        store.set("paper/current_integrity", store.put_json(original))
        with pytest.raises(IntegrityError, match="attribution differs"):
            verify_paper(store, controller.config)
    finally:
        store.close()


def test_supplied_work_rechecked_through_configured_search(tmp_path, monkeypatch):
    from scientisttwo.research.manuscript import _bib_key

    controller, store, _ = make(tmp_path, provider="openalex_s2")
    try:
        source = {"id": "original-paper", "title": "A Verified Title"}
        controller.sources = [source]
        queries = []

        def retrieve(query, *, count, minimum):
            queries.append((query, count, minimum))
            return {
                "sources": [{
                    "metadata_status": "verified", "scholarly": True,
                    "provider": "semantic_scholar", "title": "A verified title",
                    "arxiv_id": "2601.12345",
                }],
                "provenance": {"operation_key": "verified lookup"},
            }

        monkeypatch.setattr(controller, "paper_search", retrieve)
        key = _bib_key("original-paper")
        review = controller.paper_citations(r"\cite{" + key + "}")
        assert queries == [(source["title"], 5, 0)]
        assert not review["corrections"]
        assert review["verified"][0]["id"] == "2601.12345"
        assert review["verified"][0]["retrieved_record"]["provider"] == "semantic_scholar"
    finally:
        store.close()
