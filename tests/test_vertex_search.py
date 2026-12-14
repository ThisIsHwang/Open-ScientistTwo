"""Exercise the real Google grounding wire format, ranking, cutoff and offline replay."""

from contextlib import closing
from io import BytesIO
import json
from urllib.error import HTTPError

import pytest

from scientisttwo.research import literature as lit, vertex
from scientisttwo.research.scholarpeer.search import ScholarSearch
from scientisttwo.store import Store, canonical

PAPER = "https://proceedings.neurips.cc/paper_files/paper/2024/hash/example-Abstract.html"
HOSTILE = "https://proceedings.neurips.cc.evil.invalid/paper/2023/bad"
PAGE = b'<meta name="citation_title" content="First proceedings paper"><meta name="citation_abstract" content="External abstract.">'
ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2501.12345v1</id><published>2025-01-11</published>
<title>Second reference</title><summary>Actual arXiv abstract</summary></entry>
<entry><id>http://arxiv.org/abs/2401.12345v2</id><published>2024-01-11</published>
<updated>2026-01-27</updated><title>Future revision</title><summary>Ineligible revision</summary></entry>
</feed>"""


class Response(BytesIO):
    status = 200
    headers = {}


@pytest.fixture
def google(monkeypatch):
    calls = []
    monkeypatch.setenv("VERTEX_API_KEY", "fake-vertex")
    monkeypatch.setattr(lit.time, "sleep", lambda x: None)

    class Browser:
        def open(self, request, timeout):
            calls.append(request.full_url)
            if request.full_url == vertex.ROOT + vertex.PATH:
                assert request.get_header("X-goog-api-key") == "fake-vertex"
                assert request.get_method() == "POST"
                data = json.loads(request.data)
                assert data["tools"] == [{"googleSearch": {}}]
                assert data["generationConfig"] == {"temperature": 0.7}
                assert "before:2025-09-18" in data["contents"][0]["parts"][0]["text"]
                chunks = [
                    {"web": {"uri": link, "title": "untrusted label"}}
                    for link in [
                        HOSTILE,
                        PAPER,
                        vertex.REDIRECT + "one",
                        "https://arxiv.org/html/2501.12345v1",
                        "https://arxiv.org/pdf/2401.12345",
                        "https://arxiv.org/abs/2501.12345",
                    ]
                ]
                return Response(
                    canonical(
                        {
                            "candidates": [
                                {
                                    "content": {"parts": [{"text": "do not use"}]},
                                    "groundingMetadata": {
                                        "groundingChunks": chunks,
                                        "webSearchQueries": ["optimization"],
                                    },
                                }
                            ]
                        }
                    )
                )
            assert not request.get_header("X-goog-api-key")
            if request.full_url == vertex.REDIRECT + "one":
                raise HTTPError(
                    "redirect",
                    302,
                    "moved",
                    {"Location": "https://arxiv.org/abs/2501.12345v1"},
                    BytesIO(),
                )
            if request.full_url == PAPER:
                return Response(PAGE)
            assert request.full_url.startswith("https://export.arxiv.org/api/query?")
            return Response(ATOM)

    monkeypatch.setattr(lit, "build_opener", lambda *args: Browser())
    monkeypatch.setattr(vertex, "build_opener", lambda *args: Browser())
    return calls


def test_real_wire_novelty_two_ranked_across_venues(tmp_path, google):
    with closing(Store(tmp_path)) as store:
        config = lit.LiteratureConfig(
            providers=["vertex_google"], max_sources=2, retrieve_arxiv_html=False
        )

        def retrieve():
            return lit.retrieve_literature(
                store, config, "optimization before:2025-09-18", [], allow_network=True
            )

        result = retrieve()
        assert retrieve() == result
        assert [s["title"] for s in result["sources"]] == [
            "First proceedings paper",
            "Second reference",
        ]
        assert [s["passages"][0]["text"] for s in result["sources"]] == [
            "External abstract.",
            "Actual arXiv abstract",
        ]
        assert result["sources"][1]["metadata_status"] == "verified"
        assert len(google) == 4 and HOSTILE not in google
        assert "fake-vertex" not in json.dumps(result)
        assert not any(b"do not use" in f.read_bytes() for f in (tmp_path / "artifacts").iterdir())


def test_vertex_scholarpeer_uses_grounded_sources_and_replays(tmp_path, google, monkeypatch):
    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(store, "2025-09-17", allow_network=True, provider="vertex_google")
        results = search.find(["optimization"], minimum=2)
        assert [r["venue"] for r in results] == ["NeurIPS", "arXiv"]
        assert search.log[0]["provider"] == "vertex_google"
        monkeypatch.delenv("VERTEX_API_KEY")
        assert (
            ScholarSearch(store, "2025-09-17", replay=True, provider="vertex_google").find(["optimization"], minimum=2)
            == results
        )
        assert len(google) == 4 and HOSTILE not in google


def test_grounding_required_and_no_provider_substitution(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "my-team")
    monkeypatch.setenv("GOOGLE_OAUTH_ACCESS_TOKEN", "fake-oauth")
    monkeypatch.delenv("VERTEX_API_KEY", raising=False)

    class NoGrounding:
        def open(self, request, timeout):
            assert "/projects/my-team/locations/global/" in request.full_url
            assert request.get_header("Authorization") == "Bearer fake-oauth"
            return Response(b'{"candidates":[{"content":{"parts":[{"text":"fake"}]}}]}')

    monkeypatch.setattr(vertex, "build_opener", lambda *args: NoGrounding())
    url = vertex.discovery_url("vertex_google", "topic", 1)
    with pytest.raises(ValueError, match="grounding"):
        lit.public_transport(url, timeout=60, max_bytes=1000)
    for bad in [
        HOSTILE,
        "https://openreview.net/forum?id=test&other=1",
        "https://proceedings.neurips.cc/paper/2024/../secret",
    ]:
        with pytest.raises(ValueError):
            lit._validate_url(bad)
    with pytest.raises(ValueError, match="web search"):
        lit.google_organic({"searchParameters": {"type": "scholar"}, "organic": []})
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT")
    monkeypatch.setenv("SERPER_API_KEY", "other")
    assert not lit.google_available("vertex_google") and lit.google_available("google")
    with pytest.raises(ValueError, match="VERTEX_API_KEY"):
        lit.public_transport(url, timeout=60, max_bytes=1000)


def test_current_year_proceedings_need_a_matching_publication_date():
    from datetime import date
    from scientisttwo.research.scholarpeer.search import _proceedings

    item = {"link": PAPER, "title": "Novelty source", "snippet": "evidence"}
    cutoff = date(2024, 9, 17)
    assert _proceedings(item, None, cutoff) is None
    item["publication_date"] = "2024-09-17"
    assert _proceedings(item, None, cutoff)["precision"] == "day"
    for day in ["2024-09-18", "2023-09-17"]:
        item["publication_date"] = day
        assert _proceedings(item, None, cutoff) is None


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://aclanthology.org/2024.acl-main.1.pdf",
            "https://aclanthology.org/2024.acl-main.1/",
        ),
        (
            "https://proceedings.neurips.cc/paper_files/paper/2024/file/abc7-Paper-Conference.pdf",
            "https://proceedings.neurips.cc/paper_files/paper/2024/hash/abc7-Abstract-Conference.html",
        ),
        ("https://openreview.net/pdf?id=abc12", "https://openreview.net/forum?id=abc12"),
        (
            "https://proceedings.mlr.press/v100/name19a/name19a.pdf",
            "https://proceedings.mlr.press/v100/name19a.html",
        ),
        (
            "https://openaccess.thecvf.com/content/CVPR2024/papers/Title_paper.pdf",
            "https://openaccess.thecvf.com/content/CVPR2024/html/Title_paper.html",
        ),
        ("https://untrusted.example/2024.acl-main.1.pdf", None),
    ],
)
def test_grounded_pdf_maps_only_to_known_primary_pages(url, expected):
    assert vertex._destination(url, None, 3) == expected


def test_venue_body_beats_citation_only_social_preview(tmp_path):
    from datetime import date
    from scientisttwo.research.scholarpeer.search import _proceedings

    document = b"""<meta name="citation_title" content="Primary text">
    <meta property="og:description" content="A. Author, B. Author, ACL 2024">
    <meta name="citation_publication_date" content="2024/07/01">
    <div>Abstract correction form</div>
    <div class="card-body acl-abstract"><h5>Abstract</h5><div><p>Primary <em>evidence.</em></p></div></div>
    <div>Unrelated page navigation</div>"""
    with closing(Store(tmp_path)) as store:
        client = lit._Requests(
            store,
            lit.LiteratureConfig(providers=["vertex_google"]),
            lambda *a, **kw: lit.HTTPResponse(200, document),
        )
        items = [{"link": "https://aclanthology.org/2024.acl-main.1/"}]
        vertex.hydrate(items, client)
        row = _proceedings(items[0], None, date(2024, 8, 1))
        assert row["text"] == "Primary evidence." and row["scope"] == "proceedings abstract"
        assert row["published"] == "2024-07-01"
