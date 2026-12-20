"""Missing topical evidence differs from a failed request or a novelty verdict."""
from contextlib import closing
from urllib.parse import urlsplit

import pytest

from scientisttwo.research import audit, literature
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError
from test_openalex_s2 import OA, S2, response
from test_paper_search_policy import use_archived_seed_policy
from test_scientisttwo_v1 import HTTPResponse, make


def _fixture(tmp_path, monkeypatch, *, available=0, failure=None):
    monkeypatch.setattr(literature.time, "sleep", lambda _: None)
    controller, store, roles = make(tmp_path, provider="openalex_s2", reject=True)
    requests = []

    def transport(url, **kwargs):
        requests.append(url)
        host = urlsplit(url).hostname
        sparse = "narrow" in url
        if host == "api.openalex.org":
            if failure:
                return failure
            return response(results=[] if sparse and not available else [OA])
        if host == "api.semanticscholar.org":
            return response(data=[] if sparse else [S2])
        if host == "export.arxiv.org":
            return HTTPResponse(200, b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
        assert host == "api.crossref.org"
        return response(message={"items": []})

    controller.literature_transport = transport
    respond = controller.backend.responder

    def scripted(role, inputs):
        value = respond(role, inputs)
        if role == "initial_idea":
            value["public_query"] = "narrow synthetic"
        if role == "additional_idea" and inputs["index"] == 0:
            prior = inputs["previous_assessment"]
            assert prior["sparse_search"]["source_count"] == available
            assert prior == inputs["rejection_history"][-1]
            assert prior["rejected_idea"]["hypothesis"] == value["hypothesis"]
            assert "assessment" not in prior
        return value

    controller.backend.responder = scripted
    return controller, store, roles, requests


@pytest.mark.parametrize("available", [0, 1])
def test_sparse_lookup_accepts_a_new_query_only_after_two_references(tmp_path, monkeypatch, available):
    controller, store, roles, requests = _fixture(tmp_path, monkeypatch, available=available)
    with closing(store):
        outcome = controller.run()
        assert outcome["outcome"] == "no_successful_idea", outcome
        assert roles.count("initial_idea") == 1
        assert roles.count("novelty_checker") == controller.config.workflow.seed_ideas
        assert not store.get("novelty/seed/0/0/novelty")
        assert store.get("novelty/seed/0/1/novelty")
        assert store.get("research-admission/seed/0/1/regenerate")
        assert len(set(requests)) == len(requests) == 6
        assert verify_paper(store, controller.config)
        with closing(audit._ReplayStore(tmp_path / "audit", store)) as replay:
            assert audit._literature(store, replay)
        key = "paper/rejected/seed/0/0"
        rejection = store.json(store.get(key))
        rejection["sparse_search"]["source_count"] = 2
        store.set(key, store.put_json(rejection))
        with pytest.raises(IntegrityError, match="wrong seed rejection"):
            verify_paper(store, controller.config)


@pytest.mark.parametrize("failure", [HTTPResponse(401, b"{}"), HTTPResponse(200, b"not-json"), None])
def test_unavailable_or_legacy_search_does_not_regenerate(tmp_path, monkeypatch, failure):
    controller, store, roles, requests = _fixture(tmp_path, monkeypatch, failure=failure)
    with closing(store):
        if failure is None:
            use_archived_seed_policy(controller)
        for _ in range(2):
            state = controller.run()
            assert state["outcome"] == "paper_evidence_incomplete", state
            assert not store.get("paper/rejected/seed/0/0")
            assert roles == ["limitations", "verify_limitations", "initial_idea"]
            assert len(requests) == 4
