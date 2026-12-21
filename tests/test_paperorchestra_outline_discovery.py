"""Offline outline discovery, S2 matching and the upstream citation prompt."""

from collections import Counter
from contextlib import closing
import json
from threading import Barrier, Lock, get_ident
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from scientisttwo.integrations.paperorchestra import literature as writer
from scientisttwo.integrations.paperorchestra.runtime import (
    _Runtime, RuntimeConfig, ScriptedTransport, bundled_upstream_root,
)
from scientisttwo.research import index_transport as endpoints, literature as lit
from scientisttwo.research.audit import _ReplayStore, _literature
from scientisttwo.research.manuscript import _bib_key, _source_verification
from scientisttwo.research.paper import EvidenceUnavailable
from scientisttwo.research.policy import PAPER_PROFILE, ResearchPolicy, profile_updates
from scientisttwo.research.scholarpeer.indexes import _title_score
from scientisttwo.store import Store, canonical, digest


CUTOFF = "2025-06-03"


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setattr(lit.time, "sleep", lambda _: None)
    workflow = profile_updates(PAPER_PROFILE)["workflow"]
    assert workflow.paperorchestra_discovery == "outline"
    assert ResearchPolicy().paperorchestra_discovery == "legacy"
    workflow = workflow.model_copy(update={"paper": SimpleNamespace(search_provider="openalex_s2")})
    with closing(Store(tmp_path / "store")) as store:
        store.set("research_local_sources", store.put_json([]))
        yield SimpleNamespace(
            store=store, config=SimpleNamespace(workflow=workflow), sources=[],
            budget=SimpleNamespace(remaining=lambda: 1000), allow_network_literature=True,
            literature_transport=None,
        )


def response(**kwargs):
    return lit.HTTPResponse(200, json.dumps(kwargs).encode())


def record(i, **changes):
    return {
        "title": f"Prior work {i}",
        "paperId": f"s{i}",
        "year": 2024,
        "authors": [{"name": "Alex Author"}],
        "venue": "TACL",
        "citationCount": 20,
        "abstract": f"Measured findings {i}.",
        "externalIds": {"DOI": f"10.1234/{i}"},
        **changes,
    }


def test_parallel_openalex_then_serial_s2_resume_and_replay(controller, tmp_path):
    barrier = Barrier(10, timeout=8)
    owner, lock = get_ident(), Lock()
    started, completed, checked = [], [], []
    tasks = [dict(section="Introduction", focus=f"topic {i}") for i in range(12)]
    # Different S2 query but the same six-term OpenAlex search.
    tasks += [dict(section="Methods", focus="one two three four five six " + word)
              for word in ("first", "second")]

    def send(url, **kwargs):
        params = parse_qs(urlsplit(url).query)
        if url.startswith(endpoints.OPENALEX):
            with lock:
                assert get_ident() != owner
                started.append(url)
                first_wave = len(started) <= 10
            if first_wave:
                barrier.wait()
            with lock:
                completed.append(url)
            return response(results=[])
        assert get_ident() == owner and len(completed) == 13 * 3
        assert url.startswith(endpoints.SEMANTIC_SCHOLAR)
        checked.append(params["query"][0])
        return response(data=[record(len(checked))])

    controller.literature_transport = send
    queries = list(writer._queries(tasks, outline_policy=True))
    # Simulate interruption between candidate collection and verification.
    pooled = writer._prefetch_candidates(controller, queries, CUTOFF)
    assert len(set(started)) == 13 and set(Counter(started).values()) == {3} and not checked
    assert Counter(task for task, _ in pooled) == Counter(queries)
    # Use independent committed request receipts to verify original worker
    # completion order, including two tasks sharing the same candidate page.
    receipts = [controller.store.json(row[0]) for row in controller.store.db.execute(
        "SELECT output_ref FROM calls WHERE key LIKE 'research/literature/request/%' ORDER BY rowid")]
    assert all(r["attempts"] == 3 and len(r["empty_candidate_pages"]) == 2 for r in receipts)
    completion = [parse_qs(urlsplit(r["url"]).query)["search"][0] for r in receipts]
    ordered = sorted(queries, key=lambda task: completion.index(" ".join(task[1].split()[:6])))
    plan = writer.discover(controller, tasks, CUTOFF)
    assert checked == [query for _, query, _ in ordered]
    assert len(started) == 39 and controller.store.get("research/literature/request_count") == 53
    controller.literature_transport = lambda *_a, **_k: pytest.fail("unexpected network access")
    assert writer.discover(controller, tasks, CUTOFF) == plan
    with closing(_ReplayStore(tmp_path / "audit", controller.store)) as replay:
        assert len(_literature(controller.store, replay)) == len(tasks)


def test_parallel_retries_cannot_overspend_or_repeat_unknown_completion(controller):
    calls = []
    tasks = [dict(section="Introduction", focus=f"topic {i}") for i in range(12)]

    def send(url, **kwargs):
        calls.append(url)
        return lit.HTTPResponse(503, b"")

    controller.literature_transport = send
    controller.store.set("research/literature/request_count", 596)
    with pytest.raises(EvidenceUnavailable):
        writer.discover(controller, tasks, CUTOFF)
    assert len(calls) == 4 and all(url.startswith(endpoints.OPENALEX) for url in calls)
    assert controller.store.get("research/literature/request_count") == 600
    # Lose only a completed call, keeping its durable pre-transport reservation.
    key = controller.store.db.execute(
        "SELECT key FROM metadata WHERE key LIKE 'research/literature/request/%' LIMIT 1"
    ).fetchone()[0]
    with controller.store.db:
        controller.store.db.execute("DELETE FROM calls WHERE key=?", (key,))
    with pytest.raises(ValueError, match="Uncommitted"):
        writer.discover(controller, tasks, CUTOFF)
    assert len(calls) == 4


def test_all_outline_tasks_exceed_legacy_bounds_without_repeating_searches(controller, tmp_path):
    seen = []

    def send(url, **_kwargs):
        params = parse_qs(urlsplit(url).query)
        seen.append(url)
        assert "private" not in url
        if url.startswith(endpoints.OPENALEX):
            assert "to_publication_date:2025-06-02" in params["filter"][0]
            return response(results=[])
        assert url.startswith(endpoints.SEMANTIC_SCHOLAR)
        q = params["query"][0]
        base = int(q.split()[-1]) * 20 if q.startswith("topic") else 999
        return response(data=[record(base + j) for j in range(18)])

    controller.literature_transport = send
    tasks = [dict(section="Introduction", focus=f"topic {n}", context="private") for n in range(9)]
    tasks.extend([
        dict(section="Introduction", focus="topic 0"),
        dict(section="Related Work: comparisons", focus="topic 0"),
        dict(section="Methods", search_type="targeted", focus="Author (Exact title)"),
        dict(section="Methods", search_type="targeted", focus="https://private.invalid"),
        dict(section="Methods", search_type="targeted", focus="/private/source"),
    ])
    plan = writer.discover(controller, tasks, CUTOFF)
    assert len(plan["searches"]) == 11
    assert len(plan["papers"]) == 9 * 15 + 1
    assert plan["selected_by_section"] == {"targeted": 1, "introduction": 135, "related_work": 0}
    assert plan["papers"]["doi:10.1234/999"]["query"] == "Exact title"
    # Ten distinct public queries, three empty candidate attempts then one
    # S2 fallback per query. Duplicate tasks reuse those receipts.
    assert len(set(seen)) == 20 and len(seen) == 40
    assert controller.store.get("research/literature/request_count") == 40
    assert writer.discover(controller, tasks, CUTOFF) == plan
    assert len(seen) == 40
    with closing(_ReplayStore(tmp_path / "audit", controller.store)) as replay:
        assert len(_literature(controller.store, replay)) == 10


def test_s2_identity_metadata_strict_cutoff_and_oa_title_enrichment(controller, tmp_path):
    lookups = []

    def send(url, **_kwargs):
        if url.startswith(endpoints.OPENALEX):
            return response(results=[{
                "title": "An independent study",
                "abstract_inverted_index": {"verified": [0]},
                "publication_year": 2023,
                "doi": "10.1234/candidate",
            }])
        assert url.startswith(endpoints.SEMANTIC_SCHOLAR)
        args = parse_qs(urlsplit(url).query)
        if args["query"] == ["An independent study"]:
            lookups.append(args)
            return response(data=[
                record(10, title="Unrelated paper"),
                record(11, title="An independent study", year=2023),
                record(12, title="An independent study", year=2024),
            ])
        return response(data=[
            record(1, publicationDate="2025-06-02"),
            record(2, paperId="s1"),
            record(3, title="Prior-work: 1"),
            record(4, publicationDate=CUTOFF),
            record(5, publicationDate="2025-06-04"),
            record(6, year=2025),
            record(7, abstract=""),
            record(8, is_retracted=True),
        ])

    controller.literature_transport = send
    plan = writer.discover(controller, [dict(section="Introduction", focus="example")], CUTOFF)
    assert set(plan["papers"]) == {"doi:10.1234/1", "doi:10.1234/11"}
    first = plan["papers"]["doi:10.1234/1"]
    assert first["publication_date"] == "2025-06-02"
    assert first["s2_id"] == "s1" and first["venue"] == "TACL" and first["citation_count"] == 20
    assert all(s["provider"] == "semantic_scholar" for s in controller.sources)
    assert len(lookups) == 1 and lookups[0]["limit"] == ["3"]
    with closing(_ReplayStore(tmp_path / "audit", controller.store)) as replay:
        assert len(_literature(controller.store, replay)) == 1


def test_unconfirmed_openalex_candidate_is_not_registered(controller):
    def send(url, **kwargs):
        if url.startswith(endpoints.OPENALEX):
            return response(results=[{
                "title": "abcdefghij", "abstract_inverted_index": {"a": [0]},
                "publication_year": 2023, "doi": "10.1234/a",
            }])
        assert url.startswith(endpoints.SEMANTIC_SCHOLAR)
        if "offset=" in url:
            return response(data=[])
        # Exactly 70, including the ten-point same-year bonus. The original
        # threshold is strictly greater than 70 and considers only three hits.
        rejected = record(1, title="abcdefwxyz", year=2023)
        return response(data=[rejected] * 3 + [record(2, title="abcdefghij")])

    assert _title_score(SimpleNamespace(title="abcdefghij", year=2023),
                        SimpleNamespace(title="abcdefwxyz", year=2023)) == 70
    controller.literature_transport = send
    with pytest.raises(EvidenceUnavailable, match="no verified"):
        writer.discover(controller, [dict(section="Introduction", focus="topic")], CUTOFF)
    assert controller.sources == []


def test_network_permission_and_request_budget_are_shared(controller):
    calls = []

    def send(url, **_kwargs):
        calls.append(url)
        return response(results=[])

    controller.literature_transport = send
    tasks = [dict(section="Introduction", focus="topic")]
    controller.allow_network_literature = False
    with pytest.raises(lit.NetworkDisabledError):
        writer.discover(controller, tasks, CUTOFF)
    assert not calls
    controller.allow_network_literature = True
    controller.store.set("research/literature/request_count", 599)
    with pytest.raises(EvidenceUnavailable):
        writer.discover(controller, tasks, CUTOFF)
    assert len(calls) == 1 and calls[0].startswith(endpoints.OPENALEX)
    assert controller.store.get("research/literature/request_count") == 600


def test_upstream_citation_goal_is_reported_without_new_quality_gate(controller, tmp_path):
    def send(url, **_kwargs):
        if url.startswith(endpoints.OPENALEX):
            return response(results=[])
        assert url.startswith(endpoints.SEMANTIC_SCHOLAR)
        return response(data=[record(i, abstract="ab" * 900) for i in range(11)])

    controller.literature_transport = send
    plan = writer.discover(controller, [dict(section="Introduction", focus="offset")], CUTOFF)
    sources = {s["id"]: s for s in controller.sources}
    ledger = {
        "sources": sources,
        "source_verification": _source_verification(controller.store, sources),
    }
    (tmp_path / "evidence_ledger.json").write_text(json.dumps(ledger))
    outline = {
        "intro_related_work_plan": {
            "introduction_strategy": {"search_directions": ["offset"]},
            "related_work_strategy": {"subsections": []},
        },
        "section_plan": [],
    }
    plan["outline_sha256"] = digest(canonical(outline))
    path = tmp_path / "outline.json"
    path.write_bytes(canonical(outline))
    root = bundled_upstream_root()
    template = (root / "templates/iclr2025/template.tex").read_text()
    (tmp_path / "template.tex").write_text(template)
    for name in ("idea_sparse.md", "experimental_log.md", "references.bib", "guidelines.md"):
        (tmp_path / name).write_text("fixture")
    text = template.replace("Introduction here.", r"Previous work \cite{" + _bib_key(next(iter(sources))) + "}.")
    text = text.replace("Related work here.", "Some related work.")
    runtime = _Runtime(root, tmp_path, ScriptedTransport([text]), None, RuntimeConfig())
    runtime.setup_modules()
    runtime.phase = "literature_review"
    out = tmp_path / "results"
    out.mkdir()
    assert writer._agent(runtime, tmp_path, tmp_path, out).max_workers == 3
    report = writer.write_literature(runtime, tmp_path, tmp_path, path, out,
                                     json.loads(canonical(plan)))
    assert "MUST cite at least 9" in runtime.calls[0]["prompt"]
    assert report["prompt_minimum_citations"] == 9
    assert report["meets_prompt_minimum"] is report["meets_paper_90_percent"] is False
    payload = json.loads(runtime.calls[0]["prompt"].split("\n\n")[-1])
    assert payload["citation_checklist"] == [_bib_key(s) for s in plan["paper_order"]]
    entry = payload["collected_papers"][0]
    assert entry["citation_count"] == 20 and entry["venue"] == "TACL"
    assert entry["abstract"] == "ab" * 750 + "... [Truncated]"
    assert controller.sources[0]["passages"][0]["text"] == "ab" * 900


def test_large_outline_library_binds_without_weakening_integrity(controller, tmp_path):
    from scientisttwo.integrations.paperorchestra.evidence import (
        DEFAULT_MAX_BYTES, OUTLINE_MAX_BYTES, export_evidence_bundle, verify_evidence_bundle,
    )
    from scientisttwo.integrations.paperorchestra.manuscript_binding import (
        bind_paperorchestra_manuscript, fixture_bindings,
    )
    from scientisttwo.research.manuscript import build_evidence_ledger
    from scientisttwo.store import IntegrityError
    from test_paperorchestra_evidence import committed

    store = controller.store
    sources = [
        dict(id=f"source-{i}", title=f"Article {i}", text="Detailed results. " * 460)
        for i in range(135)
    ]
    ledger = build_evidence_ledger(store, [committed(store)], sources)
    args = dict(ledger=ledger, title="Example", hypothesis="Test", upstream_revision="a" * 40)
    with pytest.raises(ValueError, match="byte limit"):
        export_evidence_bundle(store, tmp_path / "legacy", **args)
    path = tmp_path / "outline"
    manifest = export_evidence_bundle(store, path, **args, outline_discovery=True)
    assert manifest["limits"]["max_bytes"] == OUTLINE_MAX_BYTES
    assert sum(v["bytes"] for v in manifest["files"].values()) > DEFAULT_MAX_BYTES
    assert verify_evidence_bundle(path, store) == manifest
    keys = ",".join(_bib_key(s["id"]) for s in sources)
    latex = (r"\title{Example}\begin{document}" + "\n"
             r"\section{Source library} Related publications \cite{" + keys + r"}.\end{document}")
    bindings = fixture_bindings(latex, ledger)
    manuscript = bind_paperorchestra_manuscript(bindings, latex, ledger, synthetic_agents=True)
    assert len(manuscript.source_ids) == len(manuscript.related_work.source_ids) == 135
    bindings.source_ids.pop()
    with pytest.raises(ValueError, match="missing from canonical"):
        bind_paperorchestra_manuscript(bindings, latex, ledger, synthetic_agents=True)
    # The larger cap does not override the original frozen limit or file hashes.
    manifest["limits"].pop("outline_discovery")
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(IntegrityError, match="limit"):
        verify_evidence_bundle(path, store)
    manifest["limits"]["outline_discovery"] = True
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "references.bib").write_text("modified")
    with pytest.raises(IntegrityError, match="Modified frozen"):
        verify_evidence_bundle(path, store)


def test_every_openalex_candidate_is_enriched_before_any_topical_fallback(controller, tmp_path):
    titles = [f"A published result {i}" for i in range(15)]
    checked = []

    def send(url, **options):
        params = parse_qs(urlsplit(url).query)
        if url.startswith(endpoints.OPENALEX):
            assert params["per_page"] == ["15"]
            # These are only public candidates. None has a verified abstract or DOI yet.
            return response(results=[dict(title=t, publication_year=2024) for t in titles])
        assert url.startswith(endpoints.SEMANTIC_SCHOLAR)
        assert params["limit"] == ["3"] and options["timeout"] == 5
        assert "offset" not in params
        title = params["query"][0]
        checked.append(title)
        return response(data=[record(len(checked), title=title)])

    controller.literature_transport = send
    tasks = [dict(section="Introduction", focus="test evidence")]
    plan = writer.discover(controller, tasks, CUTOFF)
    assert checked == titles
    assert len(plan["papers"]) == 15
    assert plan["paper_order"] == [f"doi:10.1234/{i}" for i in range(1, 16)]
    assert controller.store.get("research/literature/request_count") == 16
    controller.literature_transport = lambda *a, **kw: pytest.fail("repeated lookup")
    assert writer.discover(controller, tasks, CUTOFF) == plan
    with closing(_ReplayStore(tmp_path / "audit", controller.store)) as replay:
        assert len(_literature(controller.store, replay)) == 1


def test_targeted_title_has_one_candidate_and_three_ranked_s2_matches(controller):
    sent = []

    def send(url, **options):
        params = parse_qs(urlsplit(url).query)
        sent.append(params)
        if url.startswith(endpoints.OPENALEX):
            assert params["per_page"] == ["1"]
            if len(sent) == 1:
                return response(results=[])
            return response(results=[dict(title="Target paper", publication_year=2022),
                                     dict(title="A different paper", publication_year=2022)])
        assert params["query"] == ["Target paper"] and params["limit"] == ["3"]
        return response(data=[record(1, title="Target paper", year=2021),
                              record(2, title="Target paper", year=2022)])

    controller.literature_transport = send
    task = dict(section="Methods", focus="Author (Target paper)", search_type="targeted")
    plan = writer.discover(controller, [task], CUTOFF)
    assert list(plan["papers"]) == ["doi:10.1234/2"]
    assert len(sent) == 3
    assert controller.store.get("research/literature/request_count") == 3


def test_targeted_match_without_abstract_cannot_substitute_a_different_paper(controller):
    def send(url, **kwargs):
        if url.startswith(endpoints.OPENALEX):
            return response(results=[dict(title="Title match", publication_year=2024)])
        assert "offset=" not in url
        return response(data=[record(1, title="Title match", abstract=""),
                              record(2, title="Title matches")])

    controller.literature_transport = send
    task = dict(section="Methods", focus="Author (Title match)", search_type="targeted")
    with pytest.raises(EvidenceUnavailable):
        writer.discover(controller, [task], CUTOFF)
    assert controller.store.get("research/literature/request_count") == 2


def test_explicit_discovery_attempt_and_timeout_caps_are_honored(controller):
    controller.config.workflow.literature.update(max_retries=0, request_timeout_seconds=2)
    calls = []

    def send(url, **options):
        calls.append(url)
        assert options["timeout"] == 2
        if url.startswith(endpoints.OPENALEX):
            return response(results=[])
        return response(data=[record(1)])

    controller.literature_transport = send
    writer.discover(controller, [dict(section="Introduction", focus="zero retries")], CUTOFF)
    assert len(calls) == 2


def test_legacy_writer_receipts_replay_the_previously_recorded_index_order(controller, tmp_path):
    sent = []

    def send(url, **options):
        sent.append(url)
        if url.startswith(endpoints.OPENALEX):
            return response(results=[dict(title="Older candidate", publication_year=2022,
                                          doi="10.1234/pre", abstract_inverted_index={"a": [0]})])
        assert "offset=" in url
        return response(data=[record(i) for i in range(10)])

    config = lit.LiteratureConfig(providers=["openalex_s2"], max_sources=15,
                                  max_results_per_provider=15)
    bundle = lit.retrieve_literature(controller.store, config,
        f"paperorchestra:exploration example before:{CUTOFF}", [], transport=send, allow_network=True)
    assert len(sent) == 2 and len(bundle["sources"]) == 10
    with closing(_ReplayStore(tmp_path / "audit", controller.store)) as replay:
        assert len(_literature(controller.store, replay)) == 1
