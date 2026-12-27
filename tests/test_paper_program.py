"""Only protocol fixtures, never source-paper reproduction claims."""

from contextlib import closing
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from scientisttwo.artifacts import restore_bundle
from scientisttwo.cli import app
from scientisttwo.live.adapters import load_development
from scientisttwo.live.benchmark_grid import require_paper_grid
from scientisttwo.live.grid_execution import audit_grid_protocol, audit_grid_seed
from scientisttwo.live.models import LiveSpec
from scientisttwo.live.runtime import Budget, DevelopmentRunner
from scientisttwo.paper_url import appendix, program, resources, source, workflow
from scientisttwo.paper_url.worker import predictions
from scientisttwo.store import Store, digest

from test_paper_url import REVIEW, URL, authorize, private, scripted  # noqa: F401


# A small, fully known assignment problem. Scores can be recomputed from the
# chosen permutation without ever executing a submitted solver in the grader.
PROTOCOL = """
import json
def build(cell, sources, public, answers):
    matrices = [[[5,1],[1,5]], [[3,4],[8,3]], [[2,8],[7,2]], [[3,1],[2,9]]]
    (public/"cost.json").write_text(json.dumps(matrices))
    (answers/"reference.json").write_text(json.dumps([2,6,4,3]))
    return len(matrices)
def control(public, answers, ids, payload, good):
    return [[1,0] if ((i in (0,3)) == good) else [0,1] for i in ids]
def grade(public, answers, ids, values, payload, seconds):
    matrices=json.loads((public/"cost.json").read_text())
    reference=json.loads((answers/"reference.json").read_text())
    gaps=[]
    for i,perm in zip(ids,values,strict=True):
        if sorted(perm)!=[0,1]: raise ValueError("invalid assignment")
        cost=sum(matrices[i][j][v] for j,v in enumerate(perm))
        gaps.append(cost-reference[i])
    return {"mean_gap":sum(gaps)/len(ids)}
"""
BASELINE = """
from pathlib import Path
import json,itertools
root=Path("/data/public")
assert not Path("/answers").exists()
assert not (root/"reference.json").exists()
costs=json.loads((root/"cost.json").read_text())
with open("predictions.jsonl","w") as output:
    for i in json.loads((root/"cases.json").read_text()):
        perm=min(itertools.permutations(range(2)), key=lambda p:sum(costs[i][j][v] for j,v in enumerate(p)))
        print(json.dumps({"id":i,"value":perm}),file=output)
"""
TITLE = "A test of minimum cost assignment"
METHOD = "Generate four fixed cost matrices and average the optimality gaps."
ROW = "Table 1. Mean gap for enumeration is 0.00"
PAGES = [TITLE + " " + METHOD + " Experiment description." * 15, ROW]
REVIEWED = {
    **REVIEW,
    "scoring_recomputes_raw_observations": True,
    "reference_and_negative_control_valid": True,
    "code_and_assets_safe_offline": True,
    "independent_of_candidate_implementation": True,
}


def specification():
    return dict(
        title=TITLE,
        method="Exhaustive minimum cost assignment by enumeration.",
        evidence={"page": 2, "text": ROW},
        protocol={"page": 1, "text": METHOD},
        table="Table 1, mean gap, enumeration",
        printed_number="0.00",
        units="native",
        metric="mean_gap",
        measurements=[
            {
                "name": "mean_gap",
                "direction": "minimize",
                "definition": "Mean cost over the optimum",
            }
        ],
        cells=[
            {
                "dataset": "assignment",
                "split": "fixed",
                "count": 4,
                "generator_evidence": {"page": 1, "text": METHOD},
            }
        ],
        contract="Read cost.json, a sequence of 2x2 cost matrices. Each value is a permutation of [0,1].",
        seeds=[7],
        seed_source="Single fixed seed",
        aggregation="mean",
        provenance="Fixed matrices defined by the test publication.",
        protocol_python=PROTOCOL,
        baseline_python=BASELINE,
    )


def paper():
    return dict(url=URL, pdf_url=source.paper_link(URL), pages=PAGES, links=[], sha256="1" * 64)


def fake_isolation(worker, job, inputs, *, output=None, remaining=None):
    if job["action"] == "build":
        (output / "public/cost.json").write_bytes(b"matrices")
        (output / "answers/reference.json").write_bytes(b"private reference")
        return {"count": 4}
    if job["action"] == "controls":
        return [{"mean_gap": 0}, {"mean_gap": 1}]
    assert set(inputs) == {"protocol.py", "answers", "inputs", "predictions.jsonl"}
    return {"mean_gap": 0}


def test_real_appendix_identifiers_and_all_official_aliases(tmp_path, monkeypatch):
    result = CliRunner().invoke(app, ["url-papers"])
    assert result.exit_code == 0
    papers = json.loads(result.stdout)
    assert len({p["pdf"] for p in papers}) == 107
    assert {p["benchmark_id"] for p in papers} == set(appendix.benchmark_titles())
    for p in papers:
        for key in ("pdf", "abstract", "event", "openreview"):
            if link := p.get(key):
                assert source.paper_link(link) == p["pdf"]
        if link := p.get("openreview"):
            assert source.paper_link(link.replace("/forum?", "/pdf?")) == p["pdf"]
        for t in [p["title"], *p.get("title_variants", [])]:
            pages = [t.upper().replace(" ", "\n") + " supporting information. " * 20]
            assert appendix.identify(URL, pages) == p
            monkeypatch.setattr(source, "extract_pdf", lambda path: dict(pages=pages, links=[]))
            info = source.read_paper(tmp_path, p["abstract"], lambda url: b"%PDF-fixture")
            assert info["appendix"]["benchmark_id"] == p["benchmark_id"]
            assert info["pdf_url"] == p["pdf"]
        with pytest.raises(ValueError, match="title"):
            appendix.identify(p["pdf"], [TITLE])
    assert appendix.identify(URL, [papers[0]["title"], papers[1]["title"]]) is None
    assert appendix.identify(URL, [TITLE]) is None


def test_one_url_program_freeze_review_and_launch(private, monkeypatch, tmp_path):  # noqa: F811
    authorize()
    monkeypatch.setattr(source, "extract_pdf", lambda _: dict(pages=PAGES, links=[]))
    monkeypatch.setattr(program, "isolated", fake_isolation)
    scripted(monkeypatch, [{"program": specification()}, REVIEWED])
    launched = []
    monkeypatch.setattr(workflow, "launch", lambda study, run: launched.append(study) or "finished")
    result = CliRunner().invoke(app, ["from-url", URL])
    assert result.exit_code == 0, (result.output, result.exception)
    [study] = launched
    config = LiveSpec.model_validate_json(study.read_bytes())
    assert config.development.adapter == "paper_program"
    assert config.workflow.paper.reported_value == 0 and config.max_calls == 358
    assert config.workflow.baseline_mode == "reconstruct_from_sources"
    grid = require_paper_grid(config)
    assert grid.subset_rows == [0, 1]
    adapter = load_development(config.native, config.development)
    assert adapter.baseline().files[0].content == BASELINE
    assert "def grade" not in json.dumps(adapter.context())
    assert "def grade" not in (study.parent / "public/provenance.json").read_text()
    for phase, expected in [("subset", [0, 1]), ("full", [0, 1, 2, 3])]:
        prepared = adapter.prepare(phase, tmp_path / phase)
        adapter.validate_partition(phase, prepared)
        pub = Path(prepared["public"]) / "cell-1"
        assert set(p.name for p in pub.iterdir()) == {"cases.json", "cost.json"}
        assert json.loads((pub / "cases.json").read_bytes()) == expected
        output = tmp_path / "prediction" / phase
        (output / "cell-1").mkdir(parents=True)
        (output / "cell-1/predictions.jsonl").write_text("raw")
        assert adapter.score_cells(phase, prepared, output, [1]) == [{"mean_gap": 0}]
    (study.parent / "original/cell-1/answers/protocol.py").write_text("modified")
    with pytest.raises(ValueError, match="changed"):
        require_paper_grid(config)


def test_unapproved_program_never_runs(private, monkeypatch):  # noqa: F811
    authorize()
    monkeypatch.setattr(source, "extract_pdf", lambda _: dict(pages=PAGES, links=[]))
    monkeypatch.setattr(program, "isolated", lambda *a, **k: pytest.fail("unreviewed execution"))
    scripted(
        monkeypatch,
        [
            {"program": specification()},
            {**REVIEWED, "code_and_assets_safe_offline": False},
            {"blocker": "Cannot measure original workload"},
        ],
    )
    result = CliRunner().invoke(app, ["from-url", URL])
    assert result.exit_code != 0
    root = next(Path("runs").iterdir())
    assert not (root / "study.json").exists()
    assert "Cannot measure original workload" in (root / "status.json").read_text()


@pytest.mark.parametrize(
    "bad",
    [
        {"cells": [dict(dataset="x", split="dev", count=2)]},
        {"metric": "some_unregistered_value"},
        {"printed_number": "0.0"},
        {"evidence": dict(page=1, text=ROW)},
        {"seeds": [1, 1]},
    ],
)
def test_protocol_requires_cited_data_and_measurements(bad):
    with pytest.raises(ValueError):
        program.Program(**{**specification(), **bad}).validate_source(paper())


@pytest.mark.parametrize(
    "data",
    [
        '{"score":1}',
        '{"id":1,"value":1}',
        '{"id":0,"value":null}',
        '{"id":0,"value":true,"value":1}',
        '{"id":0,"value":NaN}',
        '{"id":0,"value":1e400}',
        '{"id":0,"value":1}\n{"id":0,"value":2}',
        "",
        '{"id":false,"value":1}',
    ],
)
def test_reject_aggregate_incomplete_or_ambiguous_predictions(tmp_path, data):
    path = tmp_path / "predictions.jsonl"
    path.write_text(data)
    with pytest.raises(ValueError):
        predictions(path, [0])


def test_dead_scorer_and_unsafe_files(tmp_path, monkeypatch):
    def dead(worker, job, inputs, **kwargs):
        if job["action"] == "controls":
            return [{"mean_gap": 1}] * 2
        return fake_isolation(worker, job, inputs, **kwargs)

    monkeypatch.setattr(program, "isolated", dead)
    with pytest.raises(ValueError, match="distinguish"):
        program.prepare_program(
            tmp_path / "original",
            program.Program(**specification()),
            paper(),
            SimpleNamespace(assets={}),
            SimpleNamespace(),
            lambda: 1,
        )
    public = tmp_path / "original/cell-1/public"
    (public / "leak").symlink_to("../answers/reference.json")
    with pytest.raises(ValueError, match="regular"):
        program._hashes(public)


def test_opaque_assets_are_private_and_hashed(tmp_path, monkeypatch):
    fetch = resources.Downloads(lambda: 20)
    monkeypatch.setattr(fetch, "asset", lambda url, path: path.write_bytes(b"opaque data"))
    inventory = resources.Inventory(paper(), fetch, tmp_path)
    req = resources.Request(
        url="https://huggingface.co/public/test/resolve/main/test.safetensors", kind="asset"
    )
    inventory.inspect(req)
    assert inventory.catalog["s1"]["sha256"] == digest(b"opaque data")
    assert "opaque data" not in json.dumps(inventory.catalog)
    with pytest.raises(ValueError, match="Already"):
        inventory.inspect(req)
    with pytest.raises(ValueError, match="linked"):
        inventory.inspect(req.model_copy(update={"url": "https://unlinked.invalid/file"}))


@pytest.mark.container
def test_program_real_docker(tmp_path, monkeypatch):
    """Real controller preparation, isolated scorer, candidate, replay and receipt check."""
    image = workflow.local_image(
        os.environ.get("SCIENTISTTWO_WORKER_IMAGE", "scientisttwo-native:local")
    )
    worker = workflow.Profile(
        image=image,
        compiler_image=image,
        model="fixture",
        allow_live=True,
        allow_literature_network=True,
        search="public",
        max_calls=360,
        seconds=3600,
        max_experiments=12,
        token_stop_threshold=1000000,
        libraries=[],
    )
    monkeypatch.setattr(workflow, "load_profile", lambda: worker)
    monkeypatch.setattr(workflow, "preflight", lambda p: None)
    monkeypatch.setattr(workflow.live, "check", lambda study: None)
    monkeypatch.setattr(workflow, "read_paper", lambda *a: paper())
    scripted(monkeypatch, [{"program": specification()}, REVIEWED])
    root = tmp_path / "run"
    workflow.start(URL, root, inspect_only=False, prepare_only=True)
    config = LiveSpec.model_validate_json((root / "study.json").read_bytes())
    adapter = load_development(config.native, config.development)
    with closing(Store(root / "check")) as store:
        budget = Budget(store, config)
        runner = DevelopmentRunner(store, config, adapter, budget)
        runner.preflight()
        for phase in ("subset", "full"):
            result = runner.execute("check/" + phase, adapter.baseline(), phase)
            assert result.status == "success", (result.reason, result.metric_rows)
            assert result.metric_rows == [{"cell": "cell-1", "seed": 7, "metrics": {"mean_gap": 0}}]
            assert runner.execute("check/" + phase, adapter.baseline(), phase) == result
            prepared = store.json(store.get("prepared/" + phase))
            protocol = store.json(result.protocol_ref)
            audit_grid_protocol(config, adapter, prepared, protocol, result)
            replay = (root / "replay" / phase).resolve()
            restore_bundle(store, result.bundle_refs[0], replay)
            assert audit_grid_seed(store, adapter, prepared, protocol, result, 0, replay) == {
                "mean_gap": 0
            }
        assert len(budget.summary()) == 2
        assert store.verify() == []


def test_report_fanout_one_bad_pdf_does_not_hide_other_studies(tmp_path, monkeypatch):
    items, _ = appendix.catalog()
    assert len({p["pdf_sha256"] for p in items}) == 107
    assert sum(p["pages"] for p in items) == 3560
    observed = []

    def read(root, url, fetch):
        original = appendix.publication(url)
        observed.append(original["benchmark_id"])
        if len(observed) == 3:
            raise ValueError("paper unavailable")
        return {**paper(), "url": url, "appendix": original, "sha256": original["pdf_sha256"]}

    monkeypatch.setattr(workflow, "read_paper", read)
    monkeypatch.setattr(workflow, "load_profile", lambda: pytest.fail("inspection used a profile"))
    result = CliRunner().invoke(
        app,
        [
            "from-url",
            "https://arxiv.org/html/2609.19644v1",
            "--appendix",
            "--inspect-only",
            "--output",
            str(tmp_path / "batch"),
        ],
    )
    assert result.exit_code == 1
    assert observed == [p["benchmark_id"] for p in items]
    batch = json.loads((tmp_path / "batch/appendix.json").read_bytes())
    assert batch["blocked"] == ["neurips25-03"] and batch["finished"]
    assert batch["results"]["icml26-64"]["catalog_pdf_match"] is True
    assert batch["results"]["icml26-64"]["model_calls"] == 0
    with pytest.raises(ValueError, match="report URL"):
        workflow.start_appendix(URL, tmp_path / "fresh", inspect_only=True, prepare_only=False)


def test_approval_binds_exact_original_title_and_problem(tmp_path, monkeypatch):
    from scientisttwo.paper_url.protocol import freeze
    from scientisttwo.research.policy import PaperProblem

    monkeypatch.setattr(program, "isolated", fake_isolation)
    profile = workflow.Profile(
        image="sha256:" + "a" * 64,
        compiler_image="sha256:" + "b" * 64,
        model="fixture",
        allow_live=True,
        allow_literature_network=True,
        search="public",
        max_calls=360,
        seconds=3600,
        max_experiments=12,
        token_stop_threshold=1000000,
        libraries=[],
    )
    # Exercise identity binding without representing fixture metrics as publication data.
    for original in appendix.catalog()[0]:
        root = tmp_path / original["benchmark_id"]
        root.mkdir()
        article = {
            **paper(),
            "appendix": original,
            "url": original["abstract"],
            "pages": [original["title"] + " " + METHOD, ROW],
        }
        plan = program.Program(**{**specification(), "title": original["title"]})
        dev, grid = program.prepare_program(
            root / "original", plan, article, SimpleNamespace(assets={}), profile, lambda: 10
        )
        freeze(root, plan, article, dev, grid, profile, {"fixture": True})
        problem = PaperProblem.model_validate_json((root / "problem.json").read_bytes())
        assert problem.benchmark_id == original["benchmark_id"]
        assert problem.url == original["abstract"] and dev.adapter == "paper_program"
        with pytest.raises(ValueError, match="identify"):
            program.Program(**specification()).validate_source(article)


def test_controls_follow_review_and_can_be_repaired(private, monkeypatch):  # noqa: F811
    authorize()
    monkeypatch.setattr(source, "extract_pdf", lambda _: dict(pages=PAGES, links=[]))
    measurements = []

    def program_worker(worker, job, inputs, **kwargs):
        measurements.append(job["action"])
        if len(measurements) == 2:
            return [{"mean_gap": 10}, {"mean_gap": 10}]
        return fake_isolation(worker, job, inputs, **kwargs)

    monkeypatch.setattr(program, "isolated", program_worker)
    scripted(monkeypatch, [{"program": specification()}, REVIEWED] * 2)
    result = CliRunner().invoke(app, ["from-url", URL, "--prepare-only"])
    assert result.exit_code == 0, result.exception
    assert measurements == ["build", "controls", "build", "controls", "controls"]
    status = json.loads(next(Path("runs").glob("*/status.json")).read_bytes())
    assert status["preparation_calls"] == 4 and status["status"] == "prepared"


def test_large_stream_keeps_redirects_and_incomplete_assets_private(tmp_path, monkeypatch):
    import io
    from contextlib import nullcontext

    responses = []

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            pass

        def close(self):
            pass

        def getresponse(self):
            return nullcontext(responses.pop(0))

    class Reply:
        def __init__(self, data=b"", location=None, length=0):
            self.status = 302 if location else 200
            self.location = location
            self.length = length
            self.read1 = io.BytesIO(data).read1

        def getheader(self, name, default=None):
            return self.location if name == "Location" else default

    hosts = []

    def connect(host, deadline):
        hosts.append(host)
        return SimpleNamespace(settimeout=lambda t: None, fileno=lambda: -1)

    monkeypatch.setattr(resources, "HTTPSConnection", Connection)
    monkeypatch.setattr(resources.public_data, "connect", connect)
    monkeypatch.setattr(resources.shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 30))
    fetch = resources.Downloads(lambda: 30, asset_mb=1)
    url = "https://example.org/blob"
    responses.extend([Reply(location="https://mirror.example.org/blob"), Reply(b"private")])
    fetch.asset(url, tmp_path / "one")
    assert hosts == ["example.org", "mirror.example.org"]
    assert fetch.asset_bytes == 1024**2 - 7 and (tmp_path / "one").read_bytes() == b"private"
    for reply in [
        Reply(b"short", length=500),
        Reply(length=1024**2),
        Reply(location="file:///etc/"),
    ]:
        responses.append(reply)
        with pytest.raises(ValueError, match="unavailable"):
            fetch.asset(url, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_all_doc_links_resolve_to_the_registered_pdf():
    doc = (Path(__file__).parents[1] / "docs/appendix-papers.md").read_text()
    items, links = appendix.catalog()
    assert len(links) == 428
    for item in items:
        for field in ("abstract", "pdf", "openreview", "event"):
            assert "(" + item[field] + ")" in doc
            assert source.paper_link(item[field]) == item["pdf"]
        attachment = item["openreview"].replace("forum?", "attachment?") + "&name=pdf"
        assert source.paper_link(attachment) == item["pdf"]
        assert source.paper_link(item["abstract"] + "?utm_source=example") == item["pdf"]


def test_exact_author_evidence_for_a_figure_only_result():
    root = "https://github.com/example/original"
    revision = "d" * 40
    raw = f"https://raw.githubusercontent.com/example/original/{revision}/results.md"
    caption = "Figure 4. Assignment gaps by method."
    row = "Figure 4. Enumeration gap −1.42e−3"
    article = {**paper(), "links": [root], "pages": [PAGES[0], caption]}
    sources = resources.Inventory(
        article,
        lambda url: {
            "https://api.github.com/repos/example/original/git/trees/HEAD?recursive=1": json.dumps(
                {"sha": revision, "tree": [{"path": "results.md", "type": "blob"}]}
            ).encode(),
            raw: row.encode(),
        }[url],
    )
    sources.inspect(resources.Request(url=root, kind="github_tree"))
    sources.inspect(resources.Request(url=raw, kind="documentation"))
    data = {
        **specification(),
        "evidence": dict(page=2, text=caption),
        "printed_number": "−1.42e−3",
        "result_source": dict(source="s2", excerpt=row),
    }
    plan = program.Program(**data)
    assert plan.validate_source(article, sources) == -0.00142
    with pytest.raises(ValueError, match="complete number"):
        program.Program(**{**data, "printed_number": "−1.42"}).validate_source(article, sources)
    with pytest.raises(ValueError, match="directly linked"):
        plan.validate_source({**article, "links": []}, sources)
    sources.catalog["s1"]["commit"] = "c" * 40
    with pytest.raises(ValueError, match="directly linked"):
        plan.validate_source(article, sources)
    with pytest.raises(ValueError, match="verbatim"):
        plan.validate_source(paper(), sources)


def test_changed_batch_authorization_stops_before_second_paper(monkeypatch, tmp_path):
    authorized = SimpleNamespace(
        max_calls=4, seconds=60, asset_mb=32, model_dump=lambda: {"max_calls": 4}
    )
    sequence = iter([authorized, authorized, object()])
    monkeypatch.setattr(workflow, "load_profile", lambda: next(sequence))
    monkeypatch.setattr(workflow, "preflight", lambda _: None)

    def unavailable(*args):
        raise ValueError("Unavailable")

    monkeypatch.setattr(workflow, "read_paper", unavailable)
    with pytest.raises(ValueError, match="settings changed"):
        workflow.start_appendix(
            "https://arxiv.org/abs/2609.19644v1",
            tmp_path / "batch",
            inspect_only=False,
            prepare_only=False,
        )
    assert not (tmp_path / "batch/neurips25-02").exists()
    assert set(json.loads((tmp_path / "batch/appendix.json").read_bytes())["results"]) == {
        "neurips25-01"
    }


@pytest.mark.parametrize("section", ["models", "datasets"])
def test_source_revision_discovery_without_model_data(section):
    url = "https://huggingface.co/" + ("datasets/" if section == "datasets" else "") + "org/public"
    endpoint = "https://huggingface.co/api/" + section + "/org/public"
    meta = {
        "sha": "a" * 40,
        "private": False,
        "gated": False,
        "siblings": [{"rfilename": "train.parquet"}],
        "cardData": {"sample": "excluded"},
    }
    inv = resources.Inventory(paper(), lambda target: {endpoint: json.dumps(meta).encode()}[target])
    req = resources.Request(url=url, kind="huggingface_tree")
    inv.inspect(req)
    row = inv.catalog["s1"]
    assert row["resolve"] == url + "/resolve/" + "a" * 40 + "/"
    assert row["paths"] == ["train.parquet"] and "excluded" not in json.dumps(inv.catalog)
    assert (
        inv.location(resources.Request(url=url + "/blob/main/test.bin", kind="asset"))
        == url + "/resolve/main/test.bin"
    )
    meta["gated"] = "manual"
    with pytest.raises(ValueError):
        inv.inspect(req)
    assert set(inv.catalog) == {"s1"}


@pytest.mark.container
def test_binary_multicell_assets_and_scoring_boundary(tmp_path):
    """Use original file bytes, disjoint references, a joint metric and sealed binary output."""
    from scientisttwo.benchmarks.models import NativeResources
    from scientisttwo.live.benchmark_grid import GridAdapter

    image = workflow.local_image(
        os.environ.get("SCIENTISTTWO_WORKER_IMAGE", "scientisttwo-native:local")
    )
    profile = SimpleNamespace(resources=NativeResources(), image=image)
    blobs = {"s1": b"\x01\x02\x03", "s2": b"\x04\x05\x06"}
    inv = SimpleNamespace(assets={}, catalog={})
    for key, data in blobs.items():
        path = tmp_path / key
        path.write_bytes(data)
        inv.assets[key] = path
        inv.catalog[key] = {"sha256": digest(data), "url": "https://example.org/" + key}
    spec = specification()
    spec.update(
        binary=True,
        aggregation="weighted_mean",
        cells=[
            dict(dataset=k, split="test", assets=[k], weight=i, count=3)
            for i, k in enumerate(blobs, 1)
        ],
    )
    spec["protocol_python"] = """
def build(cell,sources,public,answers):
    x=(sources/cell["assets"][0]).read_bytes()
    (public/"x").write_bytes(x)
    (answers/"ref").write_bytes(x[::-1])
    return len(x)
def control(public,answers,ids,payload,good):
    data=(answers/"ref").read_bytes()
    payload.write_bytes(data if good else bytes(len(data)))
    return ids
def grade(public,answers,ids,values,payload,seconds):
    if ids!=values: raise ValueError("wrong IDs")
    ref=(answers/"ref").read_bytes()
    return {"mean_gap":sum(abs(x-y) for x,y in zip(ref,payload.read_bytes(),strict=True))/len(ids)}
"""
    root = tmp_path / "original"
    config, grid = program.prepare_program(
        root, program.Program(**spec), paper(), inv, profile, lambda: 90
    )
    adapter = GridAdapter(program.ProgramDevelopment(profile, config), profile, config, grid, root)
    assert [c.id for c in grid.selected("subset")] == ["cell-1"]
    prepared = adapter.prepare("full", tmp_path / "run")
    out = tmp_path / "predictions"
    for i, content in enumerate(blobs.values(), 1):
        target = out / f"cell-{i}"
        target.mkdir(parents=True)
        (target / "payload.bin").write_bytes(content[::-1] if i == 1 else bytes(len(content)))
        (target / "predictions.jsonl").write_text(
            "".join(json.dumps(dict(id=j, value=j)) + "\n" for j in range(3))
        )
    scores = adapter.score_cells("full", prepared, out, [1, 1])
    assert scores == [{"mean_gap": 0}, {"mean_gap": 5}]
    assert grid.combine("full", config, scores)["mean_gap"] == pytest.approx(10 / 3)
    (root / "cell-1/answers/ref").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="changed"):
        adapter.score_cells("full", prepared, out, [1, 1])
