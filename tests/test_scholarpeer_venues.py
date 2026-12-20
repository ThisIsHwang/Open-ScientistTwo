"""Only the review's scholarly searches apply §3.1 and G.7 venue selection."""

from contextlib import closing

from scientisttwo.research import index_transport, literature
from scientisttwo.research.scholarpeer.search import ScholarSearch
from scientisttwo.store import Store
from test_openalex_s2 import OA, S2, response


def _row(i, venue):
    return dict(
        OA,
        title=f"Indexed article {i}",
        doi=f"10.1234/study{i}",
        primary_location={"source": {"display_name": venue}},
    )


def test_review_filters_before_dedup_and_replays_discipline_specific_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(literature.time, "sleep", lambda _: None)

    def send(url, **kwargs):
        if url.startswith(index_transport.OPENALEX):
            return response(
                results=[
                    _row(1, "Journal of statistics"),
                    _row(2, "CVPR"),
                    _row(3, "CVPR Workshops"),
                    _row(4, "ACM SIGGRAPH"),
                    _row(5, "Transactions of the Association for Computational Linguistics"),
                    _row(6, None),
                    _row(7, "European Conference on Computer Vision"),
                ]
            )
        assert url.startswith(index_transport.SEMANTIC_SCHOLAR)
        return response(data=[dict(S2, title="Indexed article 1")])

    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(store, "2025-06-03", allow_network=True, transport=send)
        query = ["rendering methods"]
        rows = search.find(query, review_venues=["SIGGRAPH"], minimum=4)
        assert [r["id"] for r in rows] == [
            "arxiv:2401.00001",
            "doi:10.1234/study2",
            "doi:10.1234/study4",
            "doi:10.1234/study7",
        ]
        assert search.log[0]["accepted"] == [r["id"] for r in rows]
        replay = ScholarSearch(store, "2025-06-03", replay=True)
        assert replay.find(query, review_venues=["SIGGRAPH"], minimum=4) == rows
        assert replay.log == search.log
        # General lookups and the G.5 baseline scout retain dated journal records.
        assert len(replay.find(query)) == 7
        assert replay.find(query)[0]["venue"] == "Journal of statistics"


def test_review_fallback_still_filters_nonconference_crossref_hits(tmp_path, monkeypatch):
    monkeypatch.setattr(literature.time, "sleep", lambda _: None)

    def send(url, **kwargs):
        if url.startswith(index_transport.OPENALEX):
            return response(results=[_row(1, "Journal of statistics")])
        if url.startswith(index_transport.SEMANTIC_SCHOLAR):
            return response(data=[])
        if url.startswith("https://export.arxiv.org/"):
            return literature.HTTPResponse(200, b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
        assert url.startswith("https://api.crossref.org/")
        return response(
            message={
                "items": [
                    {
                        "DOI": f"10.1234/fallback{i}",
                        "title": [f"Alternate article {i}"],
                        "container-title": [venue],
                        "published": {"date-parts": [[2024]]},
                        "abstract": "Synthetic abstract for testing.",
                    }
                    for i, venue in enumerate(["Journal of statistics", "ACL"])
                ]
            }
        )

    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(store, "2025-06-03", allow_network=True, transport=send)
        rows = search.find(["language models"], review_venues=[])
        assert [r["id"] for r in rows] == ["doi:10.1234/fallback1"]
        assert [step["accepted"] for step in search.log] == [[], [], [], ["doi:10.1234/fallback1"]]
