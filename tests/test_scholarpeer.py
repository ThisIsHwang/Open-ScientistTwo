"""No network, GPUs, API keys or real model calls."""

from contextlib import closing
from datetime import date
from functools import partial
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from typer.testing import CliRunner

from scientisttwo.backends import FixtureBackend, structured_schema
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.research import stages
from scientisttwo.research.literature import NetworkDisabledError, HTTPResponse
from scientisttwo.research.scholarpeer.cli import app, execute
from scientisttwo.research.scholarpeer.evaluation import (
    TASK,
    HMax,
    SideBySide,
    DIMENSIONS,
    SOURCES,
    judge,
)
from scientisttwo.research.scholarpeer import prompts
from scientisttwo.research.scholarpeer.prompts import (
    BUNDLE_SHA256,
    EVALUATORS,
    render,
    templates,
    parameters,
)
from scientisttwo.research.scholarpeer.search import ScholarSearch, arxiv_entries
from scientisttwo.research.scholarpeer.workflow import SCHEMAS, run_review, verify_reviews
from scientisttwo.store import IntegrityError, Store
from test_scientisttwo_v1 import make, transport

EXAMPLE = Path(__file__).parents[1] / "examples" / "scholarpeer-review.example.json"
JOB = {"paper_text": "Anonymous full paper", "cutoff_date": "2026-09-17"}


@pytest.fixture(autouse=True)
def skip_fixture_sleep(monkeypatch):
    monkeypatch.setattr(FixtureBackend, "model", "scripted-fixture-v1", raising=False)
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)


def test_complete_published_bundle_and_single_substitution():
    items = templates()
    assert set(items) == set(SCHEMAS) | set(EVALUATORS)
    assert {v["section"] for v in items.values()} == {
        *(f"G.{i}" for i in range(1, 9)),
        *(f"H.{i}" for i in range(1, 4)),
    }
    assert sum(len(v) - 1 for v in items.values()) == 20
    for name, template in items.items():
        values = {field: "Example {paper_text} {cutoff_date}" for field in parameters(template)}
        output = render(name, **values)
        assert output["sha256"] == BUNDLE_SHA256
        assert "Example {paper_text} {cutoff_date}" in output["user"]
        with pytest.raises(ValueError):
            render(name, **values, bad="field")
    assert "30-50" in items["literature"]["user"]
    assert "{paper_text}" not in items["novelty_answer"]["user"]
    assert "{paper_text}" in items["other_answer"]["user"]
    assert "before" in items["novelty_answer"]["user"].lower()
    assert (
        hashlib.sha256(Path(prompts.__file__).with_name("templates.json").read_bytes()).hexdigest()
        == BUNDLE_SHA256
    )


def test_archive_tampering_rejected(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.scholarpeer.prompts.BUNDLE_SHA256", "0" * 64)
    with pytest.raises(IntegrityError):
        templates()


def test_arxiv_cutoff_and_revision_do_not_leak_future_drafts():
    def entry(i, published, updated):
        return (
            f"<entry><id>https://arxiv.org/abs/2501.0000{i}v2</id>"
            f"<published>{published}</published><updated>{updated}</updated>"
            f"<title>Study {i}</title><summary>abstract</summary></entry>"
        )

    body = (
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        + entry(1, "2025-02-01", "2025-02-28")
        + entry(2, "2025-02-01", "2025-03-01")
        + entry(3, "2025-03-01", "2025-03-01")
        + entry(4, "2023-01-01", "2023-01-02")
        + entry(5, "", "")
        + entry(6, "2025-01-01", "2025-02-28")
        + "</feed>"
    ).encode()
    found = arxiv_entries(
        body, [f"2501.0000{i}" for i in range(1, 6)], date(2024, 1, 1), date(2025, 2, 28)
    )
    assert list(found) == ["2501.00001"]
    with pytest.raises(ValueError):
        arxiv_entries(b"<!DOCTYPE feed>", [], None, date.today())


def test_conference_cutoff_dedup_and_replay(tmp_path):
    called = []

    def send(url, **kwargs):
        called.append(url)
        query = parse_qs(urlsplit(url).query)["q"][0]
        assert "before:2026-09-18" in query and "after:2023-09-16" in query
        items = [
            {"link": "https://" + link, "title": title, "snippet": "Abstract"}
            for title, link in [
                ("A Paper", "openaccess.thecvf.com/content/CVPR2025/html/sample.html"),
                ("A: Paper!", "aclanthology.org/2024.acl-main.1/"),
                ("New", "proceedings.neurips.cc/paper_files/paper/2026/hash/sample.html"),
                ("Too old", "icml.cc/virtual/2021/poster/1"),
                ("Ineligible", "openreview.net/forum?id=abc"),
                ("Spoof", "aclanthology.org.example.com/2024.acl-main.1/"),
                ("Invalid", "untrusted.invalid/text"),
            ]
        ]
        return HTTPResponse(200, json.dumps({"organic": items}).encode())

    with closing(Store(tmp_path)) as store:
        with pytest.raises(NetworkDisabledError):
            ScholarSearch(store, "2026-09-17")
        ss = ScholarSearch(
            store, "2026-09-17", provider="google", allow_network=True, transport=send
        )
        found = ss.find(["image quality"], recent=True)
        assert len(found) == 1 and found[0]["venue"] == "CVF"
        repeat = ScholarSearch(store, "2026-09-17", provider="google", replay=True)
        assert repeat.find(["image quality"], recent=True) == found and len(called) == 1
        with pytest.raises(ValueError, match="Missing frozen"):
            repeat.find(["other"], recent=True)
        with pytest.raises(ValueError):
            ss.find(["https://untrusted.invalid/"])
        assert len(called) == 1


def test_insufficient_sources_and_failed_network_are_not_novelty(tmp_path):
    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(
            store,
            "2026-09-17",
            allow_network=True,
            provider="vertex_google",
            transport=lambda *a, **kw: HTTPResponse(200, b'{"organic":[]}'),
        )
        with pytest.raises(ValueError, match="need 30"):
            search.find(["low coverage"], minimum=30)
        failed = ScholarSearch(
            store,
            "2026-09-17",
            allow_network=True,
            provider="vertex_google",
            transport=lambda *a, **kw: HTTPResponse(401, b""),
        )
        with pytest.raises(ValueError, match="retrieval unavailable"):
            failed.find(["unknown"], minimum=0)


def test_standalone_dry_run_without_authorization(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    runner = CliRunner()
    result = runner.invoke(app, ["check", str(EXAMPLE)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["max_calls"] == 20
    assert json.loads(result.output)["search_provider"] == "openalex_s2"
    assert json.loads(result.output)["openalex_s2_configured"] is False
    for extra in ([], ["--allow-live"]):
        result = runner.invoke(
            app, ["run", str(EXAMPLE), str(tmp_path / "no-run"), "--model", "example", *extra]
        )
        assert result.exit_code != 0 and not (tmp_path / "no-run").exists()


def _vertex_job():
    # The fixture transport returns Google grounded results.
    return TASK.validate_json(EXAMPLE.read_bytes()).model_copy(update={"search_provider": "vertex_google"})


def _sparse_transport(url, **kwargs):
    if "related+work+offset" in url:
        # The same paper appears on every page. The second probe has ample results.
        return HTTPResponse(200, json.dumps({"organic": [{
            "title": "Earlier offset study", "snippet": "Similar method.",
            "link": "https://aclanthology.org/2024.acl-main.1/",
        }]}).encode())
    return transport(url, **kwargs)


@pytest.mark.parametrize("legacy", [False, True])
def test_single_result_is_disclosed_to_the_reviewer_and_replays(tmp_path, monkeypatch, legacy):
    controller, store, roles = make(tmp_path)
    controller.literature_transport = _sparse_transport
    respond = controller.backend.responder
    if legacy:
        monkeypatch.setattr(stages, "run_review", partial(run_review, legacy_novelty=True))

    def scripted(role, inputs):
        output = respond(role, inputs)
        if role == "peer_novelty_answer" and len(inputs["search_results"]) == 1:
            assert "2-3" in inputs["published_prompt"]["user"]
            assert ("Only one eligible" in inputs["response_contract"]) is not legacy
            if legacy:
                output.update(no_significant_prior_art=True, novelty="high",
                              supporting_papers=[], answer="No comparable result.")
        if role == "peer_review":
            assert ("Only one eligible" in inputs["published_prompt"]["user"]) is not legacy
        return output

    controller.backend.responder = scripted
    with closing(store):
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        assert roles.count("peer_novelty_answer") == 2
        assert verify_reviews(store, controller.config) == 1
        trace = store.json(store.get("paper/current_peer"))
        scarce, regular = trace["qa"][:2]
        assert len(regular["supporting_papers"]) == 2 and "search_limitation" not in regular
        if legacy:
            assert "search_limitation" not in scarce and not scarce["supporting_papers"]
        else:
            assert scarce["novelty"] == "medium" and not scarce["no_significant_prior_art"]
            source, = scarce["supporting_papers"]
            assert source["source_id"] == source["id"] and source["title"] == "Earlier offset study"
            assert "Only one eligible" in scarce["search_limitation"]


@pytest.mark.parametrize("fault", ["fake", "duplicate", "omitted", "singleton_with_many"])
def test_one_citation_exception_is_strictly_scoped(tmp_path, fault):
    original, fixture, _ = make(tmp_path)
    respond = original.backend.responder

    def corrupt(role, inputs):
        output = respond(role, inputs)
        if role == "peer_novelty_answer":
            papers = output["supporting_papers"]
            if fault == "fake":
                papers[0]["source_id"] = "not-retrieved"
            elif fault == "duplicate":
                papers.append(papers[0])
            elif fault == "omitted":
                papers.clear()
            else:
                del papers[1:]
        return output

    original.backend.responder = corrupt
    with closing(fixture), closing(Store(tmp_path / "bad")) as store, pytest.raises(AgentOutputError):
        execute(store, _vertex_job(), original.backend, allow_network=True, transport=_sparse_transport)


def test_standalone_replay_and_per_claim_counts(tmp_path):
    original, fixture, roles = make(tmp_path)
    job = _vertex_job()
    try:
        with closing(Store(tmp_path / "standalone")) as store:
            result = execute(store, job, original.backend, allow_network=True, transport=transport)
            assert result["calls"] == 20 and result["synthetic"]
            assert len(roles) == 20
            assert execute(store, job, original.backend) == result and len(roles) == 20
            with pytest.raises(IntegrityError, match="changed"):
                execute(store, job.model_copy(update={"title": "changed"}), original.backend)
    finally:
        fixture.close()


@pytest.mark.parametrize("fault", ["claim", "citation", "reference"])
def test_unjustified_or_incomplete_claims_rejected(tmp_path, fault):
    original, fixture, _ = make(tmp_path)
    previous = original.backend.responder

    def corrupt(role, inputs):
        data = previous(role, inputs)
        if fault == "claim" and role == "peer_novelty_questions":
            data["questions"].pop()
        if fault == "citation" and role == "peer_novelty_answer":
            data["supporting_papers"][0]["source_id"] = "not-retrieved"
        if fault == "reference" and role == "peer_literature":
            data["references"][0]["title"] = "Wrong"
        return data

    original.backend.responder = corrupt
    try:
        with closing(Store(tmp_path / "bad")) as store, pytest.raises(AgentOutputError):
            execute(
                store,
                _vertex_job(),
                original.backend,
                allow_network=True,
                transport=transport,
            )
    finally:
        fixture.close()


def test_h_judges_independent_and_labels_restored(tmp_path):
    for schema in (SideBySide, HMax):
        assert structured_schema(schema.model_json_schema())["additionalProperties"] is False

    def responder(role, inputs):
        if role == "judge_queries":
            return {"queries": ["topic methods", "topic comparisons"]}
        paired = role == "judge_pairwise"
        assert inputs["published_prompt"]["section"] == ("H.2" if paired else "H.1")
        result = {SOURCES: [inputs["search_results"][0]["id"]]}
        for d in DIMENSIONS:
            result[d + " Reason"] = "Based on retrieved work"
            if paired:
                result[d + " Better Assistant"] = "A"
            else:
                result[d + " Score"] = 7
        return result

    for data in (
        {"task": "hmax", "ai_review": "summary", "human_review": ["human"]},
        {"task": "pairwise", "review_a": "one", "review_b": "two"},
    ):
        job = TASK.validate_python({**JOB, **data, "search_provider": "vertex_google"})
        with closing(Store(tmp_path / job.task)) as store:
            record = execute(
                store, job, FixtureBackend(responder), allow_network=True, transport=transport
            )
            assert record["calls"] == 6
            report = record["result"]
            assert len(report["trials"]) == 3
            if job.task == "hmax":
                assert report["summary"]["Overall"] == {"mean": 7, "std": 0}
            else:
                for row in report["trials"]:
                    assert row["judgment"]["Overall Better Assistant"] == (
                        "B" if row["swapped"] else "A"
                    )


def test_gains_prompt_separate_and_bounded():
    def ask(key, role, inputs, schema):
        assert inputs["published_prompt"]["section"] == "H.3"
        assert "1 evaluation traces" in inputs["published_prompt"]["user"]
        return schema.model_validate(
            {"gains": [{"category": "Evidence", "explanation": "Stronger"}], "losses": []}
        )

    job = TASK.validate_python(
        {
            "task": "gains",
            "model_a": "Alpha",
            "model_b": "Beta",
            "sxs_evaluations": [{"Overall Better Assistant": "A"}],
        }
    )
    assert judge(job, ask, None, 43) == {
        "Alpha Gains": {"Evidence": "Stronger"},
        "Alpha Losses": {},
    }


def test_all_twenty_codex_requests_carry_exact_max_prompts(tmp_path):
    from scientisttwo.backends import CodexBackend
    from scientisttwo.process import ProcessResult

    original, fixture, roles = make(tmp_path)
    event = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 1}})
    job = _vertex_job()

    def simulate(argv, timeout, *, stdin):
        assert argv.count('model_reasoning_effort="max"') == 1
        assert argv.count('web_search="disabled"') == 1
        assert "SERPER_API_KEY" not in stdin
        payload = json.loads(stdin)
        inputs = payload["inputs"]
        assert inputs["published_prompt"]["sha256"] == BUNDLE_SHA256
        assert "user" in inputs["published_prompt"]
        role = payload["role"]
        raw = original.backend.responder(role, inputs)
        model = SCHEMAS[role.removeprefix("peer_")]
        encoded = model.model_validate(raw).model_dump(mode="json")
        Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(encoded))
        return ProcessResult(0, event, "", 0.02)

    backend = CodexBackend(tmp_path, "fixture-model", executor=simulate, allow_live=True)
    try:
        with closing(Store(tmp_path / "wire")) as store:
            result = execute(store, job, backend, allow_network=True, transport=transport)
            assert result["calls"] == len(roles) == 20
            assert store.db.execute("SELECT sum(tokens) FROM live_operations").fetchone()[0] == 200
    finally:
        fixture.close()


def test_interrupted_scholarpeer_reuses_committed_calls(tmp_path):
    original, fixture, roles = make(tmp_path)
    job = _vertex_job()
    try:
        with closing(Store(tmp_path / "interrupted")) as store:

            def interrupted(url, **kw):
                if len(roles) == 3:
                    raise KeyboardInterrupt
                return transport(url, **kw)

            with pytest.raises(KeyboardInterrupt):
                execute(store, job, original.backend, allow_network=True, transport=interrupted)
            assert len(roles) == 3
            with pytest.raises(ValueError, match="unknown_completion"):
                execute(store, job, original.backend, allow_network=True, transport=transport)
            assert len(roles) == 3
    finally:
        fixture.close()


def test_keyless_full_pipeline_frozen_search_and_audit(tmp_path, monkeypatch):
    from scientisttwo.research.audit import _ReplayStore, _literature
    from scientisttwo.research.paper_audit import verify_paper
    from test_scientisttwo_v1 import FEED

    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    hosts = set()

    def public(url, **kwargs):
        host = urlsplit(url).hostname
        hosts.add(host)
        if host == "export.arxiv.org":
            return HTTPResponse(200, FEED)
        assert host == "api.crossref.org"
        assert "until-pub-date" in url and "has-abstract" in url
        prefix = hashlib.sha256(url.encode()).hexdigest()[:16]
        items = [
            {
                "DOI": f"10.1234/{prefix}{i}",
                "title": [f"Additional evidence {prefix} {i}"],
                "abstract": "Study results and benchmarks",
                "container-title": ["ICML"],
                "published": {"date-parts": [[2024, 5, 10]]},
            }
            for i in range(10)
        ]
        return HTTPResponse(200, json.dumps({"message": {"items": items}}).encode())

    controller, store, roles = make(tmp_path, provider="public")
    controller.literature_transport = public
    try:
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        assert hosts == {"export.arxiv.org", "api.crossref.org"}
        assert len([r for r in roles if r.startswith("peer_")]) == 20
        report = store.json(store.get("paper/current_peer"))
        assert report["search_provider"] == "public"
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == 1
        with closing(_ReplayStore(tmp_path / "audit", store)) as replay:
            assert _literature(store, replay)
    finally:
        store.close()


def test_public_search_dates_and_provider_lock(tmp_path):
    from scientisttwo.research.scholarpeer.public import _interval

    assert _interval([2024, 2]) == (date(2024, 2, 1), date(2024, 2, 29), "month")
    assert _interval([2024, 2, 30]) is None
    assert _interval([2024])[1] == date(2024, 12, 31)
    with closing(Store(tmp_path)) as store, pytest.raises(ValueError, match="Unknown"):
        ScholarSearch(store, "2026-01-01", allow_network=True, provider="unrecognized")


def test_separate_google_and_public_benchmark_reporting():
    from scientisttwo.research.paper_audit import summarize

    with pytest.raises(ValueError, match="separately"):
        summarize(
            [
                {
                    "input_id": "neurips25-01",
                    "search_provider": "public",
                    "outcome": "no_successful_idea",
                },
                {
                    "input_id": "neurips25-02",
                    "search_provider": "google",
                    "outcome": "no_successful_idea",
                },
            ]
        )


def test_indexes_are_default_and_google_scholar_requires_explicit_selection(tmp_path, monkeypatch):
    from scientisttwo.research import literature
    from scientisttwo.research.policy import PAPER_PROFILE, profile_updates
    from test_scientisttwo_v1 import PROBLEM

    assert PROBLEM.search_provider == "openalex_s2"
    assert profile_updates(PAPER_PROFILE)["workflow"].literature["providers"] == ["openalex_s2"]
    assert (
        TASK.validate_python(
            {**JOB, "task": "hmax", "human_review": ["ok"], "ai_review": "ok"}
        ).search_provider
        == "openalex_s2"
    )
    calls = []
    key = "fake-transport-only"
    monkeypatch.setenv("SERPER_API_KEY", key)

    class Response:
        headers = {}
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit):
            return json.dumps(
                {
                    "searchParameters": {"type": "scholar"},
                    "organic": [
                        {
                            "title": f"Paper {i}",
                            "link": f"https://example.org/paper/{i}",
                            "publicationInfo": f"Author - Proceedings of ICML, {year}",
                            "year": year,
                            "snippet": "Relevant partial text",
                        }
                        for i, year in enumerate([2024, 2025, 2027])
                    ],
                }
            ).encode()

        def open(self, request, **kwargs):
            assert request.full_url == "https://google.serper.dev/scholar"
            assert request.get_method() == "POST"
            assert request.get_header("X-api-key") == key
            assert json.loads(request.data) == {"q": "quality diversity", "num": 10, "page": 1}
            calls.append(request.full_url)
            return self

    monkeypatch.setattr(literature, "build_opener", lambda *args: Response())
    with closing(Store(tmp_path)) as store:
        search = ScholarSearch(store, "2026-09-17", allow_network=True, provider="google_scholar")
        items = search.find(["quality diversity"])
        assert [v["title"] for v in items] == ["Paper 0", "Paper 1"]
        assert all(v["scope"] == "Google Scholar snippet" for v in items)
        bundle = literature.retrieve_literature(
            store,
            literature.LiteratureConfig(
                providers=["google_scholar"], max_sources=2, retrieve_arxiv_html=False
            ),
            "quality diversity before:2026-09-18",
            [],
            allow_network=True,
        )
        assert [v["title"] for v in bundle["sources"]] == ["Paper 0", "Paper 1"]
        assert all(
            v["content_status"] == "search_snippet" and v["metadata_status"] == "unverified"
            for v in bundle["sources"]
        )
        assert key not in json.dumps(bundle)
        assert len(calls) == 1
        assert ScholarSearch(store, "2026-09-17", replay=True, provider="google_scholar").find(["quality diversity"]) == items


def test_scholar_never_silently_switches_to_web_search(tmp_path):
    def send(url, **kwargs):
        assert url.startswith("https://google.serper.dev/scholar?")
        return HTTPResponse(200, b'{"searchParameters":{"type":"search"},"organic":[]}')

    with closing(Store(tmp_path)) as store:
        with pytest.raises(ValueError, match="Google Scholar"):
            ScholarSearch(store, "2026-01-01", allow_network=True, provider="google_scholar", transport=send).find(["topic"])
