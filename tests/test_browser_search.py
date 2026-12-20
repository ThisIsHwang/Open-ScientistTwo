"""Offline contract tests for Codex Desktop link exchange and metadata verification."""

from contextlib import closing
import json
from urllib.parse import parse_qs, urlsplit

import pytest
from typer.testing import CliRunner

from scientisttwo.research import browser_search as browser
from scientisttwo.research import literature as lit
from scientisttwo.research.audit import _ReplayStore, _literature
from scientisttwo.research.cli import app
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.research.scholarpeer.search import ScholarSearch
from scientisttwo.store import Store
from test_scientisttwo_v1 import IDS, make

CUTOFF = "2026-09-17"
ARXIV = "https://arxiv.org/abs/"
DOI = "https://doi.org/10.1234/test"


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in (
        "SERPER_API_KEY",
        "VERTEX_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "SCIENTISTTWO_BROWSER_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SCIENTISTTWO_BROWSER_WAIT_SECONDS", "0")
    monkeypatch.setattr(lit.time, "sleep", lambda _: None)


def metadata(url, **kwargs):
    if url == "https://api.crossref.org/works/10.1234%2Ftest":
        item = {
            "DOI": "10.1234/test",
            "title": ["A DOI publication"],
            "abstract": "An abstract",
            "published": {"date-parts": [[2024, 1, 1]]},
        }
        return lit.HTTPResponse(200, json.dumps({"message": item}).encode())
    assert url.startswith("https://export.arxiv.org/api/query?id_list=")
    args = parse_qs(urlsplit(url).query)
    assert set(args) == {"id_list", "max_results"}
    ids = args["id_list"][0].split(",")
    assert int(args["max_results"][0]) == len(ids)
    body = (
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        + "".join(
            f"<entry><id>https://arxiv.org/abs/{ident}v1</id><title>Research {ident}</title>"
            "<published>2024-01-01T00:00:00Z</published>"
            + ("<updated>2026-09-18T00:00:00Z</updated>" if ident == "2401.99999" else "")
            + "<summary>Verified fixture abstract</summary></entry>"
            for ident in reversed(ids)
        )
        + "</feed>"
    )
    return lit.HTTPResponse(200, body.encode())


def pending(directory):
    files = [p for p in directory.glob("*.request.json") if not browser.response_path(p).exists()]
    assert len(files) == 1
    return files[0]


def test_desktop_only_cli_exact_ids_dates_and_offline_replay(tmp_path, monkeypatch):
    root = tmp_path / "exchange"
    monkeypatch.setenv("SCIENTISTTWO_BROWSER_DIR", str(root))
    cli = CliRunner()
    calls = []

    def exact(url, **kwargs):
        calls.append(url)
        return metadata(url, **kwargs)

    with closing(Store(tmp_path / "review")) as store:
        with pytest.raises(lit.NetworkDisabledError):
            ScholarSearch(store, CUTOFF, provider="browser")
        with pytest.raises(ValueError, match="Missing frozen"):
            ScholarSearch(store, CUTOFF, provider="browser", replay=True).find(["topic"])
        assert not root.exists()
        search = ScholarSearch(store, CUTOFF, provider="browser", allow_network=True, transport=exact)
        opts = dict(minimum=3, recent=True, exclude=["Private Title"])
        queries = ["a public topic", "other topic"]
        with pytest.raises(browser.BrowserPending):
            search.find(queries, **opts)
        assert not calls
        request = pending(root)
        listing = cli.invoke(app, ["browser-pending", str(root)])
        assert listing.exit_code == 0 and "Private Title" not in listing.output
        req = json.loads(listing.output)[0]
        assert req["path"] == str(request) and req["since"] == "2023-09-17"
        assert req["queries"] == queries and req["minimum"] == 3
        submit = ["browser-submit", str(request)]
        assert cli.invoke(app, submit + ["--no-results"]).exit_code == 2
        links = [ARXIV + IDS[1], DOI, ARXIV + "2401.99999"]
        assert cli.invoke(app, submit + links).exit_code == 0
        assert cli.invoke(app, submit + links).exit_code == 2
        with pytest.raises(browser.BrowserPending):
            search.find(queries, **opts)
        supplement = pending(root)
        assert browser.request_data(supplement)["minimum"] == 1
        browser.submit(supplement, [ARXIV + IDS[0]])
        papers = search.find(queries, **opts)
        assert [r["id"] for r in papers] == [
            "arxiv:" + IDS[1],
            "doi:10.1234/test",
            "arxiv:" + IDS[0],
        ]
        assert len(calls) == 3
        assert search.log[0]["desktop_selections"][0]["links"] == links
        for path in root.iterdir():
            path.unlink()
        replay = ScholarSearch(store, CUTOFF, provider="browser", replay=True)
        assert replay.find(queries, **opts) == papers
        assert replay.log == search.log
        assert not list(root.iterdir())


def test_no_substitution_even_for_optional_or_untrusted_links(tmp_path):
    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(store, CUTOFF, provider="browser", allow_network=True, transport=metadata)
        with pytest.raises(browser.BrowserPending):
            search.find(["public task"], minimum=0)
        path = pending(browser.directory(store))
        for link in [
            "https://arxiv.org.evil.test/abs/2301.01234",
            "https://arxiv.org/abs/2301.01234?redirect=evil",
            "https://doi.org/10.1234/x#secret",
            "https://user:pw@arxiv.org/abs/2301.01234",
            "http://127.0.0.1/",
        ]:
            with pytest.raises(ValueError):
                browser.submit(path, [link])
        with pytest.raises(ValueError, match="distinct"):
            browser.submit(path, [ARXIV + IDS[0], "https://arxiv.org/pdf/" + IDS[0] + ".pdf"])
        assert CliRunner().invoke(app, ["browser-submit", str(path), "--no-results"]).exit_code == 0
        assert search.find(["public task"], minimum=0) == []
        assert store.get("research/literature/request_count") is None
        with pytest.raises(ValueError, match="different search"):
            browser._validate(browser.request_data(path), {"request": "other", "links": []})
        with pytest.raises(ValueError):
            lit.LiteratureConfig(providers=["browser", "public"])


def test_interrupted_metadata_does_not_trigger_rediscovery(tmp_path):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(store, CUTOFF, provider="browser", allow_network=True, transport=interrupted)
        with pytest.raises(browser.BrowserPending):
            search.find(["public task"])
        path = pending(browser.directory(store))
        browser.submit(path, [ARXIV + IDS[0]])
        with pytest.raises(KeyboardInterrupt):
            search.find(["public task"])
        with pytest.raises(ValueError, match="unknown_completion"):
            search.find(["public task"])
        assert store.get("research/literature/request_count") == 1


def test_campaign_pauses_then_continues_and_audits_without_desktop(tmp_path, monkeypatch):
    controller, store, roles = make(tmp_path, provider="browser")
    root = browser.directory(store)
    controller.literature_transport = metadata
    writer_roles = []
    responder = controller.backend.responder

    def tracked(role, inputs):
        if role == "paperorchestra_model":
            writer_roles.append(inputs["upstream_role"])
        return responder(role, inputs)

    controller.backend.responder = tracked
    try:
        state = controller.run()
        assert state["outcome"] == "awaiting_browser_links" and state["status"] == "interrupted"
        deadline = store.get("live_deadline")
        path = pending(root)
        assert browser.request_data(path)["minimum"] == 2
        browser.submit(path, [ARXIV + IDS[0], ARXIV + IDS[1]])
        # The next desktop pause belongs to outline-guided literature, before
        # the independent ScholarPeer survey. A restart must reuse the outline.
        first = ResearchController(
            store, controller.config, controller.adapter, controller.backend, controller.runner,
            budget=controller.budget, allow_network_literature=True, literature_transport=metadata,
        )
        state = first.run()
        assert state["outcome"] == "awaiting_browser_links", state
        assert roles.count("paperorchestra_model") == 1
        path = pending(root)
        data = browser.request_data(path)
        assert data["queries"] == ["synthetic offset tests literature"]
        assert data["minimum"] == 2
        browser.submit(path, [ARXIV + "2401.81001", ARXIV + "2401.81002"])
        answered = []

        def answer(path, data):
            publish(path, data)
            if "queries" in data:
                answered.append(data)
                n = max(data["minimum"], 2)
                links = [ARXIV + f"2401.{1000 * len(answered) + i:05d}" for i in range(n)]
                browser.submit(path, links)

        publish = browser._publish
        monkeypatch.setattr(browser, "_publish", answer)
        resume = ResearchController(
            store,
            controller.config,
            controller.adapter,
            controller.backend,
            controller.runner,
            budget=controller.budget,
            allow_network_literature=True,
            literature_transport=metadata,
        )
        state = resume.run()
        assert state["outcome"] == "development_improvement", state
        assert store.get("live_deadline") == deadline
        assert answered[0]["minimum"] == 30
        assert writer_roles[:3] == ["outline", "literature_review", "section_writing"]
        assert writer_roles.count("outline") == writer_roles.count("literature_review") == 1
        plan = store.json(store.get("paperorchestra-literature/method/0/draft/0/manuscript"))
        assert set(plan["papers"]) == {"arxiv:2401.81001", "arxiv:2401.81002"}
        assert set(plan["papers"]) <= {s["id"] for s in resume.sources}
        assert len([r for r in roles if r.startswith("peer_")]) == 20
        assert store.json(store.get("paper/current_peer"))["search_provider"] == "browser"
        for path in root.iterdir():
            path.unlink()
        assert verify_paper(store, resume.config)[0]["verified_reviews"] == 1
        with closing(_ReplayStore(tmp_path / "audit", store)) as replay:
            assert _literature(store, replay)
        assert not list(root.iterdir())
    finally:
        store.close()


def test_shared_directory_isolates_jobs_and_live_wait(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    monkeypatch.setenv("SCIENTISTTWO_BROWSER_DIR", str(root))
    monkeypatch.setenv("SCIENTISTTWO_BROWSER_WAIT_SECONDS", "120")
    shared = dict(provider="browser", allow_network=True, transport=metadata)
    with closing(Store(tmp_path / "one")) as a, closing(Store(tmp_path / "two")) as b:

        def deliver(wait):
            assert 0 < wait <= 2
            browser.submit(pending(root), [ARXIV + IDS[0]])

        monkeypatch.setattr(browser.time, "sleep", deliver)
        search = ScholarSearch(a, CUTOFF, remaining=lambda: 45, **shared)
        assert search.find(["topic"])[0]["id"] == "arxiv:" + IDS[0]
        with pytest.raises(browser.BrowserPending):
            ScholarSearch(b, CUTOFF, **shared).find(["topic"])
        assert b.get("research/literature/request_count") is None
        assert a.get("research/browser_id") != b.get("research/browser_id")
        assert len(list(root.glob("*.request.json"))) == 2


def test_citations_require_a_matching_committed_selection(tmp_path):
    with closing(Store(tmp_path)) as store:
        config = lit.LiteratureConfig(providers=["browser"], max_sources=1)
        assert not config.retrieve_arxiv_html

        def lookup():
            return lit.retrieve_literature(
                store,
                config,
                "dense search before:2026-09-18",
                [],
                allow_network=True,
                transport=metadata,
            )

        with pytest.raises(browser.BrowserPending):
            lookup()
        path = pending(browser.directory(store))
        browser.submit(path, [ARXIV + IDS[0]])
        bundle = lookup()
        source = bundle["sources"][0]
        assert browser.selected(store, source)
        assert not browser.selected(store, {**source, "id": "arxiv:" + IDS[1]})
        source["provenance"][0]["desktop_link"] = ARXIV + IDS[2]
        assert not browser.selected(store, source)
        assert lit.search_readiness("browser")["requires_desktop_links"]
        assert "google_search_configured" not in lit.search_readiness("browser")


def test_metadata_request_must_exactly_match_selection(tmp_path):
    with closing(Store(tmp_path)) as store:
        config = lit.LiteratureConfig(providers=["browser"])
        client = lit._Requests(store, config, metadata)
        client.discovery.append({"links": [ARXIV + IDS[0]]})
        for url in [
            "https://export.arxiv.org/api/query?id_list=" + IDS[1] + "&max_results=1",
            "https://export.arxiv.org/api/query?id_list=" + IDS[0] + "&search_query=topic",
            "https://api.crossref.org/works/10.1234%2Ftest",
            "https://google.serper.dev/search?q=topic",
        ]:
            with pytest.raises(ValueError, match="exact paper"):
                client.get(url)
        assert not client.receipts and not store.get("research/literature/request_count")
