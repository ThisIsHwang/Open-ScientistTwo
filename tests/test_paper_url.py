"""One-URL entry point. No real network, provider calls, Docker or user config."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from typer.testing import CliRunner

from scientisttwo.backends import StructuredOutputCodec
from scientisttwo.cli import app
from scientisttwo.live import public_data
from scientisttwo.live.adapters import load_development
from scientisttwo.live.benchmark_grid import require_paper_grid
from scientisttwo.live.models import LiveSpec
from scientisttwo.models import AgentResult
from scientisttwo.paper_url import planning, resources, source, workflow
from scientisttwo.paper_url.protocol import Design, prepare_grid
from scientisttwo.store import digest

URL = "https://arxiv.org/abs/2601.12345v3"
PDF = "https://arxiv.org/pdf/2601.12345v3"
TRAIN = "https://example.org/train.csv"
TEST = "https://example.org/test.csv"
ROW = "Table 2. Accuracy (%) for the original classifier 83.5"
METHOD = "Our official dataset uses the fixed training and test splits."
TITLE = "A study of classification"
PAGES = [TITLE + " " + METHOD + " " + "Background. " * 30, ROW]
DATA = {
    PDF: b"%PDF-fake",
    TRAIN: b"id,x,y\na,1,0\nb,2,0\nc,5,1\nd,6,1\n",
    TEST: b"id,x,y\ne,1,0\nf,3,0\ng,4,1\nh,7,1\n",
}
IMAGE = "sha256:" + "a" * 64
REVIEW = dict(
    correct_publication_row_and_units=True,
    complete_original_evaluation=True,
    sources_match_original_splits=True,
    feasible_baseline=True,
    no_leakage_or_proxy=True,
    explanation="Checked the original splits and row.",
)


def design():
    return dict(
        title=TITLE,
        method="Reproduce the original linear classifier from Table 2.",
        evidence=dict(page=2, text=ROW),
        protocol=dict(page=1, text=METHOD),
        table="Table 2, original classifier, accuracy",
        printed_number="83.5",
        units="percent",
        metric="accuracy",
        other_metrics=["macro_f1"],
        target="y",
        numeric=["x"],
        categorical=[],
        text=[],
        ids=["id"],
        seeds=[7, 23],
        seed_source="Explicit original seeds",
        aggregation="mean",
        cells=[
            dict(dataset="demo", split="test", train="s1", test="s2", train_count=4, test_count=4)
        ],
        provenance="The paper links both public files directly.",
    )


def steps():
    return [
        {"requests": [{"url": url, "kind": "csv"} for url in (TRAIN, TEST)]},
        {"design": design()},
        REVIEW,
    ]


@pytest.fixture
def private(tmp_path, monkeypatch):
    auth = tmp_path / "authorization/test.json"
    monkeypatch.setattr(workflow, "profile_path", lambda: auth)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(workflow, "local_image", lambda image: IMAGE)
    monkeypatch.setattr(workflow, "probe_workers", lambda *images: ["sklearn", "pandas"])
    monkeypatch.setattr(workflow.live, "check_provider", lambda _: {"provider_ready": True})
    monkeypatch.setattr(
        workflow.live, "run_process", lambda *a, **k: type("Ok", (), dict(code=0, stdout=IMAGE))
    )
    monkeypatch.setattr(public_data, "download", lambda url, **kwargs: DATA[url])
    monkeypatch.setattr(source, "extract_pdf", lambda _: {"pages": PAGES, "links": [TRAIN, TEST]})
    return auth


def authorize():
    result = CliRunner().invoke(
        app, ["url-setup", "--allow-live", "--allow-literature-network", "--search", "public"]
    )
    assert result.exit_code == 0, (result.exception, result.output)


def scripted(monkeypatch, series):
    def invoke(self, role, inputs, schema):
        assert self.allow_live
        assert "g,4,1" not in json.dumps(inputs)
        assert StructuredOutputCodec(schema.model_json_schema()).wire_schema
        item = schema.model_validate(series.pop(0))
        return AgentResult(
            payload=item.model_dump(),
            backend="codex",
            model=self.model,
            synthetic=False,
            usage=dict(input_tokens=120, output_tokens=10),
        )

    monkeypatch.setattr(planning.CodexBackend, "invoke", invoke)


def test_one_argument_launch_and_frozen_grid(private, monkeypatch):
    authorize()
    scripted(monkeypatch, steps())
    launched = []

    def execute(config, run, **grants):
        assert grants == {"allow_live": True, "allow_literature_network": True}
        with workflow.closing(workflow.Store(run)) as store:
            store.set("live_state", {"outcome": "development_improvement"})
        launched.append(config)

    monkeypatch.setattr(workflow.live, "execute", execute)
    monkeypatch.setattr(workflow.live, "verify_scores", lambda output: launched.append("replay"))
    monkeypatch.setattr(workflow.live, "audit", lambda output: launched.append("audit"))
    result = CliRunner().invoke(app, ["from-url", URL])
    assert result.exit_code == 0, (result.exception, result.output)
    config, replay, audit = launched
    assert (replay, audit) == ("replay", "audit")
    root = next(Path("runs").iterdir())
    assert config == LiveSpec.model_validate_json((root / "study.json").read_bytes())
    assert config.max_calls == 357 and config.token_stop_threshold == 6000000 - 390
    assert 0 < config.campaign_seconds <= 43200 and config.max_experiments == 180
    assert config.workflow.paper.reported_value == 0.835
    assert config.workflow.baseline_mode == "reconstruct_from_sources"
    assert config.workflow.profile == "scientisttwo-codex-max"
    assert config.development.epsilon == 0
    assert set(config.development.metric_specs) == {"accuracy", "macro_f1"}
    grid = require_paper_grid(config)
    assert grid.paper_url == URL and grid.subset_seeds == [7] and grid.seeds == [7, 23]
    assert 0 < len(grid.subset_rows) < 4
    adapter = load_development(config.native, config.development)
    assert adapter.cells["cell-1"]["labels"] == [0, 0, 1, 1]
    test = root / "original/cell-1/public/test.csv"
    assert test.read_text().splitlines() == ["id,x", "e,1", "f,3", "g,4", "h,7"]
    assert (root / "original/cell-1/answers/labels.csv").read_text().startswith("id,y\n")
    assert json.loads((root / "status.json").read_bytes())["status"] == "complete"
    test.write_bytes(DATA[TEST])
    with pytest.raises(ValueError, match="changed"):
        require_paper_grid(config)


def test_no_implicit_grant_and_revocation(private, monkeypatch):
    runner = CliRunner()
    monkeypatch.setattr(public_data, "download", lambda *a, **kw: pytest.fail("unexpected request"))
    assert runner.invoke(app, ["from-url", URL]).exit_code != 0
    assert runner.invoke(app, ["url-setup", "--allow-live"]).exit_code != 0
    assert not private.exists()
    authorize()
    assert private.stat().st_mode & 0o077 == 0
    assert runner.invoke(app, ["url-setup", "--revoke"]).exit_code == 0
    assert not private.exists()


def test_inspect_only_and_no_overwrite(private):
    result = CliRunner().invoke(app, ["from-url", URL, "--inspect-only", "--output", "out"])
    assert result.exit_code == 0, result.exception
    assert json.loads(Path("out/paper.json").read_text())["sha256"] == digest(DATA[PDF])
    assert not Path("out/study.json").exists() and not private.exists()
    with pytest.raises(ValueError, match="fresh"):
        workflow.start(URL, Path("out"), inspect_only=True, prepare_only=False)


def test_rejection_prevents_start(private, monkeypatch):
    authorize()
    scripted(
        monkeypatch,
        [*steps()[:2], dict(REVIEW, no_leakage_or_proxy=False), {"blocker": "No official data"}],
    )
    with pytest.raises(ValueError, match="No official data"):
        workflow.start(URL, Path("out"), inspect_only=False, prepare_only=False)
    assert not Path("out/study.json").exists() and not Path("out/original").exists()
    assert json.loads(Path("out/status.json").read_bytes())["status"] == "blocked"


def test_repair_then_prepare_only(private, monkeypatch):
    authorize()
    series = steps()
    series.insert(1, {"design": dict(design(), printed_number="81.5")})
    scripted(monkeypatch, series)
    monkeypatch.setattr(workflow, "launch", lambda *a: pytest.fail("launched"))
    workflow.start(URL, Path("out"), inspect_only=False, prepare_only=True)
    assert not series
    assert json.loads(Path("out/status.json").read_text())["preparation_calls"] == 4


@pytest.mark.parametrize(
    "patch",
    [
        {"printed_number": "3.5"},
        {"printed_number": "83"},
        {"printed_number": "98.7"},
        {"title": "Another paper"},
        {"evidence": dict(page=1, text=ROW)},
        {"units": "native"},
        {"numeric": ["x", "y"]},
        {"metric": "made_up"},
        {"metric": "rmse"},
    ],
)
def test_fail_closed_on_wrong_evidence_or_inputs(patch):
    with pytest.raises(ValueError):
        Design(**(design() | patch)).validate_source({"pages": PAGES})


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org",
        "https://user@example.org/",
        "https://example.org/paper?api_key=123",
        "file:///tmp/x",
    ],
)
def test_not_public(url):
    with pytest.raises(ValueError):
        source.paper_link(url)


def test_venues_landing_and_version(tmp_path, monkeypatch):
    assert source.paper_link(URL + "#fig1") == PDF
    assert (
        source.paper_link("https://aclanthology.org/2026.acl-main.5/")
        == "https://aclanthology.org/2026.acl-main.5.pdf"
    )
    assert (
        source.paper_link("https://openreview.net/forum?id=xyz")
        == "https://openreview.net/pdf?id=xyz"
    )
    monkeypatch.setattr(source, "extract_pdf", lambda _: {"pages": PAGES, "links": []})
    article = "https://example.org/article"
    site = {
        article: b'<meta name="citation_pdf_url" content="p.pdf"><a href="other.pdf">Also</a>',
        "https://example.org/p.pdf": DATA[PDF],
    }
    assert source.read_paper(tmp_path, article, site.__getitem__)["pdf_url"].endswith("/p.pdf")
    with pytest.raises(ValueError, match="No public"):
        source.read_paper(tmp_path, article, lambda _: b"<html>Login</html>")


def test_headerless_zip_and_original_tags(tmp_path):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("demo.tsv", "a\t1\t0\tA\nb\t2\t1\tA\nc\t3\t0\tB\nd\t4\t1\tB\n")
    paper = {"pages": PAGES, "links": [TRAIN], "url": URL}
    inv = resources.Inventory(paper, lambda _: buf.getvalue())
    inv.inspect(
        resources.Request(
            url=TRAIN, kind="tsv", member="demo.tsv", header=["id", "x", "y", "split"]
        )
    )
    spec = design()
    spec["cells"][0].update(
        train="s1",
        test="s1",
        split_column="split",
        train_tag="A",
        test_tag="B",
        train_count=2,
        test_count=2,
    )
    dev, grid = prepare_grid(tmp_path / "original", Design(**spec), paper, inv)
    assert dev.benchmark_grid and len(grid.subset_rows) == 1
    assert (tmp_path / "original/cell-1/public/test.csv").read_text() == "id,x\nc,3\nd,4\n"


def test_no_repartition_or_unlinked_download(tmp_path):
    paper = {"pages": PAGES, "links": [TRAIN], "url": URL}
    inv = resources.Inventory(paper, DATA.__getitem__)
    with pytest.raises(ValueError, match="linked"):
        inv.inspect(resources.Request(url=TEST, kind="csv"))
    inv.inspect(resources.Request(url=TRAIN, kind="csv"))
    spec = design()
    spec["cells"][0]["test"] = "s1"
    with pytest.raises(ValueError, match="Separate training"):
        prepare_grid(tmp_path / "original", Design(**spec), paper, inv)


def test_table_one_screens_against_subsets_but_uses_publication_on_full(private, monkeypatch):
    from scientisttwo.live.evaluation import compare_observations
    from scientisttwo.live.models import Observation
    from scientisttwo.research.paper import published_comparison

    authorize()
    scripted(monkeypatch, steps())
    workflow.start(URL, Path("out"), inspect_only=False, prepare_only=True)
    config = LiveSpec.model_validate_json(Path("out/study.json").read_bytes())
    grid = require_paper_grid(config)

    def measurement(phase, score):
        seeds = grid.phase_seeds(phase)
        metrics = dict(accuracy=score, macro_f1=0.8)
        values = {k: [v] * len(seeds) for k, v in metrics.items()}
        return Observation(
            id="trial",
            phase=phase,
            status="success",
            protocol_ref="artifacts/abc.json",
            protocol_hash="abc",
            code_ref="source",
            source_tree_ref="source",
            metric="accuracy",
            metrics=metrics,
            value=score,
            values=values["accuracy"],
            metric_values=values,
            bundle_refs=["bundle"] * len(seeds),
            prediction_refs=["bundle"] * len(seeds),
            log_refs=["log"] * len(seeds),
            benchmark_grid_sha256=config.workflow.paper.benchmark_grid_sha256,
            metric_rows=[dict(seed=seed, cell="cell-1", metrics=metrics) for seed in seeds],
        )

    candidate = measurement("subset", 0.81)
    local = compare_observations(config, candidate, measurement("subset", 0.8))
    assert published_comparison(config, candidate, local)["improved"]
    assert not published_comparison(config, measurement("full", 0.81), None)["improved"]
    assert not published_comparison(config, measurement("full", 0.835), None)["improved"]
    assert published_comparison(config, measurement("full", 0.84), None)["improved"]
    partial = measurement("full", 0.99)
    partial.metric_rows.pop()
    assert not published_comparison(config, partial, None)["valid"]


def test_limited_preparation_stops_before_another_request(private, monkeypatch):
    assert (
        CliRunner()
        .invoke(
            app,
            [
                "url-setup",
                "--allow-live",
                "--allow-literature-network",
                "--search",
                "public",
                "--token-stop-threshold",
                "100",
            ],
        )
        .exit_code
        == 0
    )
    series = steps()
    scripted(monkeypatch, series)
    with pytest.raises(ValueError, match="threshold"):
        workflow.start(URL, Path("out"), inspect_only=False, prepare_only=False)
    assert len(series) == 2
    assert not Path("out/study.json").exists()


def test_uncertain_provider_usage_blocks_launch(private, monkeypatch):
    authorize()

    def unaccounted(*args, **kwargs):
        return AgentResult(payload={}, backend="codex", model="test", synthetic=False, usage={})

    monkeypatch.setattr(planning.CodexBackend, "invoke", unaccounted)
    with pytest.raises(ValueError, match="unknown usage"):
        workflow.start(URL, Path("out"), inspect_only=False, prepare_only=False)
    assert not Path("out/study.json").exists()
    assert json.loads(Path("out/preparation.json").read_text())[0]["state"] == "started"


def test_cropped_number_and_wrong_title_rejected():
    spec = design()
    spec["evidence"]["text"] = ROW[:-2]
    spec["printed_number"] = "83"
    with pytest.raises(ValueError, match="complete number"):
        Design(**spec).validate_source({"pages": PAGES})


def test_multi_cell_independent_json_and_fasttext_splits(tmp_path):
    import gzip

    paper = {"pages": PAGES, "links": [TRAIN, TEST], "url": URL}
    data = {
        TRAIN: json.dumps(
            {
                name: [{"text": f"sentence {k}", "label": k % 2} for k in indexes]
                for name, indexes in (("train", range(6)), ("test", range(6, 10)))
            }
        ).encode(),
        TEST: gzip.compress(b"__label__0 new text\n__label__1 other text\n"),
    }
    inv = resources.Inventory(paper, data.__getitem__)
    for key in ["train", "test"]:
        inv.inspect(resources.Request(url=TRAIN, kind="json", json_key=key))
    inv.inspect(resources.Request(url=TEST, kind="fasttext"))
    assert "new text" not in json.dumps(inv.catalog)
    specs = design()
    specs.update(
        target="label",
        numeric=[],
        text=["text"],
        ids=[],
        aggregation="weighted_mean",
        cells=[
            dict(
                dataset="corpus",
                split="old",
                train="s1",
                test="s2",
                train_count=6,
                test_count=4,
                weight=2,
            ),
            dict(
                dataset="corpus",
                split="new",
                train="s1",
                test="s3",
                train_count=6,
                test_count=2,
                weight=1,
            ),
        ],
    )
    dev, grid = prepare_grid(tmp_path / "original", Design(**specs), paper, inv)
    assert grid.subset == ["cell-1"] and grid.subset_rows is None
    assert grid.combine(
        "full", dev, [dict(accuracy=1.0, macro_f1=1.0), dict(accuracy=0.0, macro_f1=0.0)]
    )["accuracy"] == pytest.approx(2 / 3)


def test_separate_labels_reject_shuffled_ids(tmp_path):
    labels = "https://example.org/labels.csv"
    paper = {"pages": PAGES, "links": [TRAIN, TEST, labels], "url": URL}
    data = {**DATA, TEST: b"id,x\ne,1\nf,3\ng,4\nh,7\n", labels: b"id,y\nf,0\ne,0\ng,1\nh,1\n"}
    inv = resources.Inventory(paper, data.__getitem__)
    for url in (TRAIN, TEST, labels):
        inv.inspect(resources.Request(url=url, kind="csv"))
    specs = design()
    specs["cells"][0]["answers"] = "s3"
    with pytest.raises(ValueError, match="test IDs"):
        prepare_grid(tmp_path / "original", Design(**specs), paper, inv)


def test_leaked_feature_rejected(tmp_path):
    paper = {"pages": PAGES, "links": [TRAIN, TEST], "url": URL}
    data = {
        TRAIN: b"id,x,y\na,0,0\nb,0,0\nc,1,1\nd,1,1\n",
        TEST: b"id,x,y\ne,0,0\nf,0,0\ng,1,1\nh,1,1\n",
    }
    inv = resources.Inventory(paper, data.__getitem__)
    for url in (TRAIN, TEST):
        inv.inspect(resources.Request(url=url, kind="csv"))
    with pytest.raises(ValueError, match="duplicates"):
        prepare_grid(tmp_path / "original", Design(**design()), paper, inv)


def test_data_as_doc_blocked_and_cache_counted_only_once(monkeypatch):
    calls = []

    def response(url, **kwargs):
        calls.append(url)
        return DATA[url]

    monkeypatch.setattr(public_data, "download", response)
    fetch = resources.Downloads(lambda: 60)
    inv = resources.Inventory({"links": [TRAIN]}, fetch)
    with pytest.raises(ValueError, match="documentation"):
        inv.inspect(resources.Request(url=TRAIN, kind="documentation"))
    assert not calls
    for _ in range(2):
        inv.inspect(resources.Request(url=TRAIN, kind="csv"))
    assert calls == [TRAIN] and fetch.bytes == len(DATA[TRAIN])


def test_repository_and_arxiv_doi_resolution():
    assert source.paper_link("https://doi.org/10.48550/arXiv.2601.12345v3") == PDF
    assert source.paper_link("https://github.com/org/papers/blob/rev/a%20b.pdf") == (
        "https://raw.githubusercontent.com/org/papers/rev/a%20b.pdf"
    )


def test_archive_member_no_path_write_and_no_symlink():
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        item = tarfile.TarInfo("release/train.csv")
        item.size = len(DATA[TRAIN])
        archive.addfile(item, io.BytesIO(DATA[TRAIN]))
        link = tarfile.TarInfo("shortcut")
        link.type = tarfile.SYMTYPE
        link.linkname = "release/train.csv"
        archive.addfile(link)
    inv = resources.Inventory({"links": [TRAIN]}, lambda _: buffer.getvalue())
    inv.inspect(resources.Request(kind="tar_index", url=TRAIN))
    assert inv.catalog["s1"]["members"] == ["release/train.csv"]
    inv.inspect(resources.Request(kind="csv", url=TRAIN, member="release/train.csv"))
    assert inv.catalog["s2"]["rows"] == 4
    with pytest.raises(ValueError, match="Cannot parse"):
        inv.inspect(resources.Request(kind="csv", url=TRAIN, member="shortcut"))
