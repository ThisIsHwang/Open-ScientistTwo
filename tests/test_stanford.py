"""Exercise real controller and Codex boundaries without a remote submission or inference."""

from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import pytest
from pypdf import PdfReader, PdfWriter
from typer.testing import CliRunner

from scientisttwo.backends import CodexBackend
from scientisttwo.process import ProcessResult
from scientisttwo.research.literature import HTTPResponse
from scientisttwo.research.paper_audit import summarize
from scientisttwo.research.policy import PAPER_PROFILE, benchmark_titles
from scientisttwo.research.stanford.calibration import Dimensions, fit, score
from scientisttwo.research.stanford.cli import app
from scientisttwo.research.stanford.hosted import SITE, TOKEN
from scientisttwo.research.stanford.jobs import after_freeze, execute, verified, check_attached
from scientisttwo.research.stanford.retrieval import ADE, ARXIV, TAVILY, first_pages
from scientisttwo.store import Store, IntegrityError, canonical, digest


def pdf(n=1):
    writer = PdfWriter()
    for i in range(n):
        writer.add_blank_page(width=220 + i, height=300)
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()


def ok(**kw):
    return HTTPResponse(200, canonical(kw))


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("VISION_AGENT_API_KEY", "fake-ade")
    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily")
    monkeypatch.setenv("PAPERREVIEW_EMAIL", "example@invalid.invalid")
    monkeypatch.setattr("scientisttwo.research.stanford.retrieval.time.sleep", lambda _: None)


def web(calls, *, pending=False, malicious=False):
    def transport(request, **kwargs):
        url = request.full_url
        calls.append(url)
        assert "example@" not in url and request.get_header("Authorization") is None
        if url == SITE + "/api/get-upload-url":
            assert json.loads(request.data) == {"filename": "paper.pdf", "venue": "ICLR"}
            return ok(
                success=True,
                s3_key="example",
                presigned_fields={"key": "example", "signature": "temporary-secret"},
                presigned_url="https://s3.amazonaws.com.evil.invalid/"
                if malicious
                else "https://review-bucket.s3.us-west-2.amazonaws.com/",
            )
        if "amazonaws" in url:
            assert b"%PDF-" in request.data and b"temporary-secret" in request.data
            assert b"example@invalid.invalid" not in request.data
            return HTTPResponse(204, b"")
        if url == SITE + "/api/confirm-upload":
            assert parse_qs(request.data.decode()) == {
                "s3_key": ["example"],
                "venue": ["ICLR"],
                "email": ["example@invalid.invalid"],
            }
            return ok(token="secret-receipt")
        assert url == SITE + "/api/review/secret-receipt"
        if pending:
            return HTTPResponse(202, b"")
        return ok(
            sections={"summary": "Useful experiments"},
            numerical_score=6.5,
            venue="ICLR",
            email="example@invalid.invalid",
            token="secret-receipt",
        )

    return transport


def campaign(store):
    ref = store.put(pdf(), "pdf")
    store.set("live_backend", {"synthetic": False})
    store.set("live_frozen", {"best": "selected"})
    store.set("live_state", {"status": "complete", "outcome": "development_improvement"})
    store.set("research_manuscript_bundle", store.put_json({"pdf_ref": ref}))
    store.set("paper/current_integrity", store.put_json({"pdf_ref": ref}))
    store.set("research_final_bundle", store.put_json({"pdf_ref": store.put(b"protected", "pdf")}))
    return SimpleNamespace(workflow=SimpleNamespace(profile=PAPER_PROFILE), model="example")


def test_website_freeze_isolation_resume_and_audit(tmp_path):
    calls = []
    with closing(Store(tmp_path)) as store:
        config = campaign(store)

        def run(allow=True, **kwargs):
            return after_freeze(
                store,
                config,
                allow_network=True,
                allow_ade_upload=False,
                allow_stanford_upload=allow,
                polls=1,
                transport=web(calls, **kwargs),
            )

        assert run(False)["status"] == "awaiting_upload_permission"
        original = store.get("live_state")
        store.set("live_state", {"status": "blocked", "outcome": "development_improvement"})
        assert run() is None and not calls
        store.set("live_state", original)
        assert run(pending=True)["status"] == "pending" and len(calls) == 4
        assert (tmp_path / "stanford" / TOKEN).stat().st_mode & 0o777 == 0o600
        result = run()
        assert result["status"] == "complete" and result["score"] == 6.5
        assert result["accepted"] is None and result["calls"] == 0
        assert run() == result and len(calls) == 5
        assert store.get("live_state") == original
        payload = (tmp_path / "stanford" / "stanford.json").read_text()
        assert not any(v in payload for v in ("secret-receipt", "temporary-secret", "example@"))
        assert digest(pdf()) == result["pdf_sha256"]
        with pytest.raises(IntegrityError):
            check_attached(store, "a" * 64)
        store.set("paper/current_integrity", store.get("research_final_bundle"))
        with pytest.raises(IntegrityError, match="differs"):
            run()
        assert len(calls) == 5


def test_website_rejects_arbitrary_destinations_and_resubmission(tmp_path):
    calls = []
    with closing(Store(tmp_path)) as store:
        args = {"allow_stanford_upload": True, "allow_network": True}
        with pytest.raises(ValueError, match="destination"):
            execute(store, pdf(), **args, transport=web(calls, malicious=True))
        assert len(calls) == 1

        def interrupted(req, **kw):
            if req.full_url.endswith("confirm-upload"):
                raise KeyboardInterrupt()
            return web(calls)(req, **kw)

        with pytest.raises(KeyboardInterrupt):
            execute(store, pdf(), **args, transport=interrupted)
        with pytest.raises(IntegrityError, match="Uncertain"):
            execute(store, pdf(), **args, transport=web(calls))
        assert len(calls) == 3
        with pytest.raises(IntegrityError, match="changed"):
            execute(store, pdf(3), **args, transport=web(calls))


def arxiv():
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/2501.0000{i}v2</id><title>Topic {i}</title>"
        "<published>2025-01-04</published><updated>2025-04-10</updated>"
        f"<summary>Abstract {i}</summary><author><name>Researcher {i}</name></author></entry>"
        for i in range(1, 4)
    )
    return ('<feed xmlns="http://www.w3.org/2005/Atom">' + entries + "</feed>").encode()


def sources(calls):
    def transport(req, **kw):
        url = req.full_url
        calls.append(url)
        if url == ADE:
            assert req.get_header("Authorization") == "Bearer fake-ade"
            assert b'name="document"' in req.data
            if len(calls) == 1:
                truncated = req.data[req.data.index(b"%PDF-") : req.data.index(b"%%EOF") + 5]
                assert len(PdfReader(BytesIO(truncated)).pages) == 15
                return ok(markdown="# Manuscript\nEnglish input")
            return ok(markdown="A detailed method with controls.")
        if url == TAVILY:
            query = json.loads(req.data)
            assert query["include_domains"] == ["arxiv.org"]
            assert req.get_header("Authorization") == "Bearer fake-tavily"
            return ok(
                results=[
                    {"url": v}
                    for v in [
                        "https://arxiv.org/abs/2501.00001v1",
                        "https://arxiv.org/pdf/2501.00001",
                        "https://arxiv.org/html/2501.00002",
                        "https://arxiv.org.evil.com/abs/2501.00003",
                    ]
                ]
            )
        assert not req.get_header("Authorization")
        if url.startswith(ARXIV):
            assert "2501.00003" not in url
            return HTTPResponse(200, arxiv())
        assert url == "https://arxiv.org/pdf/2501.00002v2"
        return HTTPResponse(200, pdf())

    return transport


def backend(tmp_path, roles, bad=False):
    def simulate(argv, timeout, *, stdin):
        assert argv.count('model_reasoning_effort="max"') == 1
        assert argv.count('web_search="disabled"') == 1
        assert not any(
            k in stdin for k in ("fake-ade", "fake-tavily", "live_final", "internal_score")
        )
        role = json.loads(stdin)["role"].removeprefix("stanford_")
        roles.append(role)
        first, second = "arxiv:2501.00001", "arxiv:2501.00002"
        if role == "detail":
            assert "A detailed method" in stdin and "ablation" in stdin
        if role == "review":
            assert "Abstract 1" in stdin and "Consider controls" in stdin
        response = {
            "sanity": {"title": "Example", "academic_paper": True, "english": True},
            "queries": {
                "benchmarks_and_baselines": ["reference baseline"],
                "same_problem": ["same objective"],
                "related_techniques": ["matched ablations"],
            },
            "relevance": {
                "assessments": [
                    {"source_id": first, "method": "abstract", "focus": [], "relevance": "related"},
                    {
                        "source_id": second,
                        "method": "full_text",
                        "focus": ["ablation"],
                        "relevance": "direct",
                    },
                ]
            },
            "detail": {
                "summary": "Consider controls",
                "comparison": "differs",
                "evidence_locations": ["Section 4"],
            },
            "review": {
                "summary": "Well motivated",
                "strengths": ["Theory"],
                "weaknesses": ["Scope"],
                "detailed_comments": ["Limited tests"],
                "questions": ["What generalizes?"],
                "actionable_suggestions": ["Extend controls"],
                "cited_source_ids": ["unknown" if bad else first],
            },
            "dimensions": dict.fromkeys(Dimensions.model_fields, 6.5),
        }[role]
        Path(argv[argv.index("--output-last-message") + 1]).write_bytes(canonical(response))
        return ProcessResult(
            0,
            json.dumps(
                {"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 1}}
            ),
            "",
            0.01,
        )

    return CodexBackend(tmp_path, "model", executor=simulate, allow_live=True)


def test_codex_max_full_text_and_abstract_branches_and_replay(tmp_path):
    calls, roles = [], []
    manuscript = pdf(19)
    with closing(Store(tmp_path)) as store:

        def run():
            return execute(
                store,
                manuscript,
                backend=backend(tmp_path, roles),
                allow_network=True,
                allow_ade_upload=True,
                transport=sources(calls),
            )

        result = run()
        assert result["scoring"] == "uncalibrated-equal-weights"
        assert (
            result["estimated_score"] == 6.5 and "score" not in result and "accepted" not in result
        )
        assert result["calls"] == 6 and result["tokens"] == 60
        assert result["pages_analyzed"] == 15 and result["pdf_sha256"] == digest(manuscript)
        assert run() == verified(store, digest(manuscript)) == result
        assert calls.count(TAVILY) == 3 and calls.count(ADE) == 2 and len(calls) == 7
        assert roles == ["sanity", "queries", "relevance", "detail", "review", "dimensions"]
        assert not store.verify()
        result["estimated_score"] = 10
        store.set("stanford/result", store.put_json(result))
        with pytest.raises(IntegrityError, match="score"):
            run()


def test_unbound_citations_and_ambiguous_paid_calls_fail_closed(tmp_path):
    with closing(Store(tmp_path / "bad")) as store:
        with pytest.raises(ValueError, match="citation"):
            execute(
                store,
                pdf(19),
                backend=backend(tmp_path, [], True),
                allow_network=True,
                allow_ade_upload=True,
                transport=sources([]),
            )
    with closing(Store(tmp_path / "interrupted")) as store:
        calls = []

        def interrupt(request, **kwargs):
            calls.append(request.full_url)
            raise KeyboardInterrupt

        def run():
            execute(
                store,
                pdf(),
                backend=backend(tmp_path, []),
                allow_network=True,
                allow_ade_upload=True,
                transport=interrupt,
            )

        with pytest.raises(KeyboardInterrupt):
            run()
        with pytest.raises(IntegrityError, match="Uncertain"):
            run()
        assert calls == [ADE]


def test_limits_permissions_and_offline_cli(tmp_path):
    source = tmp_path / "paper.pdf"
    source.write_bytes(pdf())
    runner = CliRunner()
    assert runner.invoke(app, ["check"]).exit_code == 0
    for args in [
        [],
        ["--allow-live", "--allow-literature-network"],
        [
            "--allow-live",
            "--allow-literature-network",
            "--allow-ade-upload",
            "--allow-stanford-upload",
        ],
    ]:
        assert runner.invoke(app, ["run", str(source), str(tmp_path / "job"), *args]).exit_code != 0
    assert not (tmp_path / "job").exists()
    with pytest.raises(ValueError, match="10 MB"):
        first_pages(b"%PDF-" + b"x" * 11_000_000)
    assert first_pages(source.read_bytes()) == (source.read_bytes(), 1)


def test_fit_and_aggregate_are_independent_of_official_ratings(tmp_path):
    import numpy as np

    rng = np.random.default_rng(18)
    rows = []
    for i in range(300):
        dims = dict(zip(Dimensions.model_fields, rng.integers(1, 10, size=7).tolist()))
        rows.append(
            {
                "submission_id": str(i),
                "withdrawn": i >= 297,
                "human_score": (dims["originality"] + dims["clarity"]) / 2 if i < 297 else None,
                "dimensions": dims if i < 297 else None,
            }
        )
    model = fit(rows)
    assert model.test_count == 147 and model.train_count == 150 and model.test_mae < 1e-9
    assert model == fit(rows[::-1])
    assert (
        score(Dimensions(**rows[0]["dimensions"]), model)["estimated_score"]
        == rows[0]["human_score"]
    )
    with pytest.raises(ValueError, match="distinct"):
        fit(rows[:-1] + [rows[0]])
    labels = tmp_path / "labels.json"
    labels.write_bytes(canonical(rows))
    output = tmp_path / "weights.json"
    assert CliRunner().invoke(app, ["fit", str(labels), str(output)]).exit_code == 0
    ids = list(benchmark_titles())
    runs = [
        {
            "input_id": ids[i],
            "outcome": "development_improvement",
            "gain_percent": 2.0,
            "internal_score": 8.0,
            "pdf_sha256": "a" * 64,
            "stanford": {"status": "complete", "pdf_sha256": "a" * 64, **v},
        }
        for i, v in enumerate(
            [
                {
                    "mode": "codex",
                    "fit_sha256": None,
                    "scoring": "uncalibrated-equal-weights",
                    "estimated_score": 7.5,
                },
                {"mode": "website", "score": 6.3, "accepted": None},
            ]
        )
    ]
    report = summarize(runs)
    assert report["held_out"]["average"] == 6.3 and report["held_out"]["acceptance_percent"] is None
    assert report["independent_stanford_estimates"]["uncalibrated-equal-weights"]["average"] == 7.5


def test_live_dispatch_reviews_the_frozen_submission_once(tmp_path, monkeypatch):
    from scientisttwo.live import cli, reporting
    from scientisttwo.research import live_pilot
    from scientisttwo.research.stanford import jobs

    output = tmp_path / "study"
    calls, reports = [], []
    with closing(Store(output)) as store:
        config = campaign(store)
        config.native = SimpleNamespace(
            repository=None, public_dir=None, private_dir=None, candidate_dir=None
        )
        config.development = None
        config.provider = SimpleNamespace(kind="codex")
        config.engine_version = "research-v2"
    model_calls = []

    def prepared(store, *args, **kwargs):
        model_calls.append(len(calls))
        return store.get("live_state")

    actual = jobs.run_job
    monkeypatch.setattr(jobs, "run_job", lambda *a, **kw: actual(*a, transport=web(calls), **kw))
    monkeypatch.setattr(cli, "load_development", lambda *a: object())
    monkeypatch.setattr(cli, "live_readiness", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "DevelopmentRunner", lambda *a: None)
    monkeypatch.setattr(live_pilot, "run_prepared_live", prepared)
    monkeypatch.setattr(
        reporting, "write_report", lambda store, *a, **kw: reports.append(store.get(jobs.KEY))
    )
    cli.execute(config, output, True, True)
    cli.execute(config, output, True, True, allow_stanford_upload=True)
    cli.execute(config, output, True, True, allow_stanford_upload=True)
    assert [v["status"] for v in reports] == ["awaiting_upload_permission", "complete", "complete"]
    assert reports[-1]["score"] == 6.5
    assert model_calls == [0, 0, 4] and len(calls) == 4
    assert (output / "stanford" / "stanford.json").is_file()
    with pytest.raises(ValueError, match="one upload"):
        cli.execute(config, output, True, True, allow_ade_upload=True, allow_stanford_upload=True)


def test_suite_waits_for_all_assignments_and_reuses_website_receipts(tmp_path, monkeypatch):
    from scientisttwo.live import adapters, reporting, runtime, workspace
    from scientisttwo.live.suite import SuiteAssignment, SuiteSpec, suite_identity, inspect_suite
    from scientisttwo.live.suite_cli import app as suite_app
    from scientisttwo.research import live_pilot
    from scientisttwo.research.stanford import jobs
    from test_scientisttwo_v1 import make

    controller, original, _ = make(tmp_path / "fixture")
    original.close()
    config = controller.config.model_copy(
        update={"implementation": adapters.implementation_identity()}
    )
    suite = SuiteSpec(
        name="frozen-papers",
        wall_seconds=600,
        max_calls=50,
        max_experiments=50,
        implementation=suite_identity(),
        assignments=[
            SuiteAssignment(id=f"paper-{i}", campaign=config, repetition=i) for i in range(2)
        ],
    )
    manifest = tmp_path / "suite.json"
    manifest.write_text(suite.model_dump_json())
    destination = tmp_path / "out"
    calls, stages = [], []

    def prepare(store, config, *a, **kwargs):
        stages.append(("research", len(calls)))
        campaign(store)
        store.set("live_spec_ref", store.put_json(config))
        return store.get("live_state")

    actual = jobs.run_job

    def send_review(*args, **kwargs):
        stages.append(("review", len(calls)))
        return actual(*args, transport=web(calls), **kwargs)

    monkeypatch.setattr(jobs, "run_job", send_review)
    monkeypatch.setattr(adapters, "load_development", lambda *a: object())
    monkeypatch.setattr(workspace, "live_readiness", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "DevelopmentRunner", lambda *a, **kw: None)
    monkeypatch.setattr(live_pilot, "run_prepared_live", prepare)
    monkeypatch.setattr(reporting, "write_report", lambda *a, **kw: None)
    permissions = ["--allow-live", "--allow-literature-network", "--allow-stanford-upload"]
    for action in (["run", str(manifest)], ["resume"]):
        result = CliRunner().invoke(suite_app, [*action, str(destination), *permissions])
        assert result.exit_code == 0, (result.output, result.exception)
        _, summary = inspect_suite(destination)
        assert all(child["stanford"]["score"] == 6.5 for child in summary["assignments"])
    assert stages == [("research", 0), ("research", 0), ("review", 0), ("review", 4)]
    assert len(calls) == 8
