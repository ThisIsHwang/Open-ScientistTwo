"""Offline ranked-index searches, date boundaries and credential isolation."""

from contextlib import closing
import io
import json
from time import monotonic
from urllib.parse import parse_qs, urlsplit

import pytest

from scientisttwo.research import index_transport as transport, literature as lit
from scientisttwo.research.scholarpeer.search import ScholarSearch
from scientisttwo.store import Store

OA = {
    "title": "Controlled feature experiments",
    "doi": "https://doi.org/10.1234/EXAMPLE",
    "publication_date": "2025-06-03",
    "authorships": [{"author": {"display_name": "Ada Author"}}],
    "primary_location": {"source": {"display_name": "TACL"}},
    "abstract_inverted_index": {"controls": [1], "Matched": [0], "matter": [2]},
}
S2 = {
    "title": "Auditing model routing",
    "year": 2024,
    "externalIds": {"ArXiv": "2401.00001v2"},
    "authors": [{"name": "B Author"}],
    "abstract": "A comparative analysis.",
}


def response(**records):
    return lit.HTTPResponse(200, json.dumps(records).encode())


@pytest.fixture
def store(tmp_path, monkeypatch):
    for name in transport.KEYS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(lit.time, "sleep", lambda seconds: None)
    with closing(Store(tmp_path)) as s:
        yield s


def search(store, send):
    return ScholarSearch(
        store, "2025-06-03", allow_network=True, provider="openalex_s2", transport=send
    )


def test_priority_dates_canonical_ids_and_network_free_replay(store):
    seen = []

    def send(url, **kwargs):
        host = urlsplit(url).hostname
        params = parse_qs(urlsplit(url).query)
        seen.append(host)
        if host == "api.openalex.org":
            assert "to_publication_date:2025-06-03" in params["filter"][0]
            return response(
                results=[
                    OA,
                    dict(OA, title="Future", publication_date="2025-06-04"),
                    dict(OA, title="Removed", doi="10.1111/2", is_retracted=True),
                    dict(
                        OA,
                        title="Malformed",
                        doi="10.1111/3",
                        abstract_inverted_index={"oops": [None]},
                    ),
                ]
            )
        assert host == "api.semanticscholar.org"
        assert params["year"] == ["2022-2025"]
        return response(
            data=[
                S2,
                dict(S2, title="Uncertain", year=2025, externalIds={"DOI": "10.2345/unknown"}),
                dict(S2, title=OA["title"], externalIds={"DOI": "10.1234/example"}),
                dict(S2, title="Old", year=2022, externalIds={"DOI": "10.9999/old"}),
            ]
        )

    live = search(store, send)
    rows = live.find(["model routing"], minimum=2, recent=True)
    assert seen == ["api.openalex.org", "api.semanticscholar.org"]
    assert [r["id"] for r in rows] == ["doi:10.1234/example", "arxiv:2401.00001"]
    assert rows[0]["text"] == "Matched controls matter"
    assert rows[0]["venue"] == "TACL" and rows[1]["precision"] == "year"
    replay = ScholarSearch(store, "2025-06-03", provider="openalex_s2", replay=True)
    assert replay.find(["model routing"], minimum=2, recent=True) == rows
    assert replay.log == live.log


def test_fallback_only_after_insufficient_index_results(store):
    seen = []

    def send(url, **kwargs):
        host = urlsplit(url).hostname
        seen.append(host)
        if host == "api.openalex.org":
            return response(results=[OA])
        if host == "api.semanticscholar.org":
            return response(data=[])
        if host == "export.arxiv.org":
            return lit.HTTPResponse(200, b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
        assert host == "api.crossref.org"
        return response(
            message={
                "items": [
                    {
                        "DOI": "10.1234/fallback",
                        "title": ["Additional study"],
                        "published": {"date-parts": [[2024]]},
                        "abstract": "An extra paper.",
                    }
                ]
            }
        )

    live = search(store, send)
    rows = live.find(["model routing"], minimum=2)
    assert [r["id"] for r in rows] == ["doi:10.1234/example", "doi:10.1234/fallback"]
    assert seen == ["api.openalex.org", "api.semanticscholar.org"] * 3 + [
        "export.arxiv.org",
        "api.crossref.org",
    ]
    assert [r["provider"] for r in live.log] == ["openalex_s2"] * 3 + ["public"]


def test_paper_discovery_records_and_explicit_network_permission(store):
    def send(url, **kwargs):
        if url.startswith(transport.OPENALEX):
            return response(results=[OA])
        assert url.startswith(transport.SEMANTIC_SCHOLAR)
        return response(data=[S2])

    cfg = lit.LiteratureConfig(providers=["openalex_s2"], max_requests=600)
    args = (store, cfg, "model routing before:2025-06-04", [])
    with pytest.raises(lit.NetworkDisabledError):
        lit.retrieve_literature(*args, transport=send)
    result = lit.retrieve_literature(*args, allow_network=True, transport=send)
    assert [s["provider"] for s in result["sources"]] == ["openalex", "semantic_scholar"]
    assert all(s["content_ref"] and s["metadata_status"] == "verified" for s in result["sources"])
    assert lit.retrieve_literature(*args, allow_network=True, replay_only=True) == result
    with pytest.raises(ValueError, match="standalone"):
        lit.LiteratureConfig(providers=["openalex_s2", "crossref"])


def test_live_transport_only_sends_key_to_its_own_endpoint(store, monkeypatch):
    class Answer(io.BytesIO):
        headers = {}
        status = 200

    class Fake:
        def open(self, request, timeout):
            url = request.full_url
            if url.startswith(transport.OPENALEX):
                assert parse_qs(urlsplit(url).query)["api_key"] == ["oa-test-sentinel"]
                assert not request.get_header("X-api-key")
                return Answer(response(results=[OA]).body)
            assert url.startswith(transport.SEMANTIC_SCHOLAR)
            assert "api_key" not in url
            assert request.get_header("X-api-key") == "s2-test-sentinel"
            return Answer(response(data=[S2]).body)

    with pytest.raises(ValueError, match="OPENALEX_API_KEY"):
        lit.require_search_credentials("openalex_s2")
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-test-sentinel")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2-test-sentinel")
    monkeypatch.setattr(transport.Path, "home", lambda: store.root)
    monkeypatch.setattr(lit, "build_opener", lambda *args: Fake())
    lit.require_search_credentials("openalex_s2")
    assert search(store, lit.public_transport).find(["routing"])
    for f in store.root.rglob("*"):
        if f.is_file():
            assert b"test-sentinel" not in f.read_bytes()
    with pytest.raises(ValueError, match="Unexpected"):
        lit._validate_url(transport.OPENALEX + "?api_key=example")
    with pytest.raises(ValueError, match="Unapproved"):
        lit._validate_url(
            "https://api.semanticscholar.org.evil.example/graph/v1/paper/search?query=foo"
        )


def test_semantic_scholar_shares_one_rate_limit_across_paths_and_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(transport.Path, "home", lambda: tmp_path)
    pauses = []
    monkeypatch.setattr(transport.time, "sleep", pauses.append)
    now = monotonic()
    monkeypatch.setattr(transport.time, "monotonic", lambda: now)
    with pytest.raises(OSError), transport.rate_slot(transport.SEMANTIC_SCHOLAR):
        raise OSError("request failed")
    with transport.rate_slot(transport.OPENALEX):
        assert not pauses
    with transport.rate_slot("https://api.semanticscholar.org/graph/v1/paper/other"):
        assert len(pauses) == 1 and pauses[0] >= 1


def test_openalex_s2_paper_workflow_and_audit(tmp_path, monkeypatch):
    import hashlib
    from scientisttwo.research.audit import _ReplayStore, _literature
    from scientisttwo.research.paper_audit import verify_paper
    from test_scientisttwo_v1 import make

    monkeypatch.setattr(lit.time, "sleep", lambda _: None)

    def send(url, **kwargs):
        if url.startswith(transport.OPENALEX):
            key = hashlib.sha256(url.encode()).hexdigest()[:12]
            return response(
                results=[
                    dict(OA, doi=f"10.1111/{key}{n}", title=f"Offset paper {key}-{n}")
                    for n in range(10)
                ]
            )
        assert url.startswith(transport.SEMANTIC_SCHOLAR)
        return response(data=[dict(S2, externalIds={"ArXiv": "2301.01234"})])

    ctrl, store, roles = make(tmp_path, provider="openalex_s2")
    ctrl.literature_transport = send
    with closing(store):
        result = ctrl.run()
        assert result["outcome"] == "development_improvement", result
        assert len([r for r in roles if r.startswith("peer_")]) == 20
        assert verify_paper(store, ctrl.config)[0]["verified_reviews"] == 1
        with closing(_ReplayStore(tmp_path / "audit", store)) as replay:
            assert _literature(store, replay)
