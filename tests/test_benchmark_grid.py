"""Offline grid transport contract. Synthetic predictions, real scoring and audit."""
from contextlib import closing
import json
from pathlib import Path

import pytest

from scientisttwo.benchmarks.files import file_hash
from scientisttwo.live.adapters import implementation_identity, load_development
from scientisttwo.live.audit import audit_live
from scientisttwo.live.benchmark_grid import analysis_sha256, require_paper_grid
from scientisttwo.live.evidence_context import build_evidence_context
from scientisttwo.live.models import BenchmarkGridRef, DevelopmentSpec, LiveSpec
from scientisttwo.live.runtime import Budget, DevelopmentRunner
from scientisttwo.process import ProcessResult
from scientisttwo.research.execution_context import build_execution_context
from scientisttwo.research.paper import published_comparison
from scientisttwo.research.policy import PaperProblem, profile_updates
from scientisttwo.store import Store, canonical
from scientisttwo.live.workspace_models import WorkspaceSpec
from scientisttwo.live.workspace_task import freeze_workspace


def grid_config(tmp_path, *, weighted=False):
    public, private, candidate, evaluator = (
        tmp_path / item for item in ("public", "private", "candidate", "evaluator")
    )
    for folder in (public, private, candidate, evaluator):
        folder.mkdir()
    (public / "unused.txt").write_text("Separate native data")
    (private / "unused.txt").write_text("Separate native answers")
    (candidate / "train.py").write_text('''import csv
import os
from pathlib import Path

public = Path("/data/public")
assert set(p.name for p in public.iterdir()) == {"train.csv", "test.csv"}
assert not Path("/data/private").exists() and not Path("/evaluator").exists()
with (public / "train.csv").open() as stream:
    model = {row["X"]: row["Y"] for row in csv.DictReader(stream)}
with (public / "test.csv").open() as source, open("submission.csv", "w") as out:
    output = csv.writer(out)
    output.writerow(["ID", "Y"])
    for row in csv.DictReader(source):
        assert "Y" not in row
        output.writerow([row["ID"], model[row["X"].split("-")[0]]])
print("complete seed", os.environ["SCIENTISTTWO_SEED"])
''')
    (evaluator / "unavailable.py").write_text("raise RuntimeError('No native grading')\n")
    native = freeze_workspace(WorkspaceSpec(
        name="csv-grid", task_id="grid", data_provenance="contract_fixture",
        image="fake", grader_image="unavailable-grading-image",
        public_dir=public, private_dir=private, candidate_dir=candidate, evaluator_dir=evaluator,
        command=["python", "train.py"], evaluator_command=["python", "unavailable.py"],
        metric="accuracy", direction="maximize",
    ))
    # Neither tree is available to the grid workflow, even during audit.
    (private / "unused.txt").unlink()
    private.rmdir()
    (evaluator / "unavailable.py").unlink()
    evaluator.rmdir()
    dev = DevelopmentSpec(
        adapter="csv", metric="accuracy", direction="maximize", seeds=[11, 19],
        target="Y", prediction_columns=["Y"], text_column="X", epsilon=0,
        settings={"submission_columns": ["ID", "Y"], "id_columns": ["ID"]},
    )
    root = tmp_path / "original"
    cells = []
    for name in ("left", "right"):
        public, answers = root / name / "public", root / name / "answers"
        public.mkdir(parents=True)
        answers.mkdir()
        (public / "train.csv").write_text("ID,X,Y\n1,red,0\n2,blue,1\n")
        (public / "test.csv").write_text(f"ID,X\n3,red-{name}\n4,blue-{name}\n")
        (answers / "labels.csv").write_text("ID,Y\n3,0\n4,1\n")
        cells.append({"id": name, "dataset": "fiction", "split": name,
                      "public": {p.name: file_hash(p) for p in public.iterdir()},
                      "answers": {"labels.csv": file_hash(answers / "labels.csv")},
                      "weight": 3 if weighted and name == "right" else 1})
    target = dict(table="Synthetic Table A", reported_value=0.6, metric="accuracy", direction="maximize")
    manifest = root / "benchmark.json"
    manifest.write_bytes(canonical(dict(
        schema_version=1, paper_url="https://example.org/paper", **target,
        data_source="https://example.org/data", protocol_reference="Synthetic section 2",
        analysis_sha256=analysis_sha256(dev), seed_aggregation="mean",
        cell_aggregation="weighted_mean" if weighted else "mean", seeds=dev.seeds,
        cells=cells, subset=["left"], subset_seeds=[11],
    )))
    dev.benchmark_grid = BenchmarkGridRef(directory="original", manifest_sha256=file_hash(manifest))
    paper = PaperProblem(title="Synthetic", url="https://example.org/paper", problem="Synthetic",
                         benchmark_grid_sha256=file_hash(manifest), **target)
    changes = profile_updates(problem=paper)
    changes["workflow"].writer_backend = "paperorchestra"
    changes["workflow"].compiler_image = "sha256:" + "a" * 64
    return LiveSpec(
        native=native, development=dev, model="example", mode="research",
        max_calls=200, model_retries=0, campaign_seconds=300, token_stop_threshold=200,
        implementation=implementation_identity(), **changes,
    )


def grid_workspace(cfg):
    """A new paper study never needs a placeholder protected evaluator."""
    return freeze_workspace(cfg.native.model_dump(exclude={
        "private_dir", "private_manifest", "evaluator_dir", "evaluator_manifest",
        "grader_image", "evaluator_command",
    }))


def test_workspace_with_no_native_grader_is_for_paper_grid_only(tmp_path, monkeypatch):
    from scientisttwo.live.workspace_task import preflight

    cfg = grid_config(tmp_path)
    cfg.native = grid_workspace(cfg)
    assert not preflight(cfg.native)["ready"]
    with pytest.raises(ValueError, match="complete native evaluator"):
        freeze_workspace(dict(cfg.native.model_dump(), grader_image="incomplete"))
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        assert runner.execute("full", runner.adapter.baseline()).status == "success"
        assert "grading" not in store.get("live_images")


@pytest.mark.parametrize("fault", ["missing", "changed"])
def test_failed_grid_check_is_model_free_and_explains_cause(tmp_path, monkeypatch, fault):
    from scientisttwo.live import cli
    import typer

    cfg = grid_config(tmp_path)
    if fault == "missing":
        cfg.development.benchmark_grid = None
    else:
        (tmp_path / "original/left/public/test.csv").write_text("changed")
    path = tmp_path / "study.json"
    path.write_text(cfg.model_dump_json())
    records = []
    monkeypatch.setattr(cli, "emit", records.append)
    monkeypatch.setattr(cli, "check_provider", lambda _: pytest.fail("unexpected provider inspection"))
    with pytest.raises(typer.Exit):
        cli.check(path)
    [report] = records
    assert not report["ready"] and not report["benchmark_grid_verified"]
    assert report["live_model_calls"] == 0 and report["errors"]


class GridTransport:
    def __init__(self):
        self.calls = []
        self.fail_at = None

    def __call__(self, argv, timeout, **kwargs):
        if "inspect" in argv:
            return ProcessResult(0, "sha256:test-image", "", 0.01)
        assert "run" in argv and "--network=none" in argv
        mounts = {arg.rsplit(":", 2)[1]: Path(arg.rsplit(":", 2)[0])
                  for i, arg in enumerate(argv) if i and argv[i-1] == "-v"}
        assert set(mounts) == {"/control", "/bridge/bridge.py", "/workspace", "/data/public"}
        public = mounts["/data/public"]
        assert f"{public}:/data/public:ro" in argv
        assert {p.name for p in public.iterdir()} == {"train.csv", "test.csv"}
        assert (public / "test.csv").read_text().splitlines()[0] == "ID,X"
        seed = json.loads((mounts["/control"] / "job.json").read_text())["seed"]
        self.calls.append((public.name, seed))
        if len(self.calls) == self.fail_at:
            return ProcessResult(1, "", "Synthetic cell failure", 0.1)
        values = (0, 1) if public.name == "left" else ((1, 0) if seed == 11 else (0, 0))
        (mounts["/workspace"] / "submission.csv").write_text(f"ID,Y\n3,{values[0]}\n4,{values[1]}\n")
        return ProcessResult(0, "", "", 0.1)


def runner_for(store, cfg, monkeypatch):
    def no_native_grader(spec):
        pytest.fail("Paper benchmark execution must not inspect the protected native grader")

    monkeypatch.setattr("scientisttwo.live.runtime.preflight", no_native_grader)
    adapter = load_development(cfg.native, cfg.development)
    store.set("live_spec_ref", store.put_json(cfg))
    store.set("live_adapter_identity", adapter.identity())
    runner = DevelopmentRunner(store, cfg, adapter, Budget(store, cfg), executor=GridTransport())
    runner.preflight()
    return runner


@pytest.mark.parametrize("weighted,expected", [(False, [0.5, 0.75]), (True, [0.25, 0.625])])
def test_grid_uses_original_splits_aggregates_then_promotes_and_reaudits(tmp_path, monkeypatch, weighted, expected):
    cfg = grid_config(tmp_path, weighted=weighted)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        transport = runner.raw_executor
        baseline = runner.adapter.baseline()
        subset = runner.execute("baseline/subset", baseline, phase="subset")
        assert subset.status == "success", subset.reason
        assert subset.values == [1.0] and transport.calls == [("left", 11)]
        full = runner.execute("trial", baseline)
        assert full.status == "success", full.reason
        with pytest.raises(ValueError, match="protected native grading"):
            runner.final("forbidden", baseline)
        assert "grading" not in store.get("live_images")
        assert transport.calls[1:] == [("left", 11), ("right", 11), ("left", 19), ("right", 19)]
        assert full.values == expected and full.value == sum(expected) / 2
        assert [r["metrics"]["accuracy"] for r in full.metric_rows] == [1, 0, 1, 0.5]
        assert runner.execute("trial", baseline) == full and len(transport.calls) == 5
        from scientisttwo.integrations.paperorchestra.writer_context import build_writer_context
        ledger = {"includes_final": False, "observations": {
            obs.id: dict(observation_ref=store.put_json(obs), phase=obs.phase,
                         protocol_ref=obs.protocol_ref, protocol_hash=obs.protocol_hash,
                         code_ref=obs.code_ref, source_tree_ref=obs.source_tree_ref)
            for obs in (subset, full)
        }}
        writer = build_writer_context(store, ledger)
        assert writer["task"]["benchmark_grid"] == runner.adapter.context()["benchmark_grid"]
        assert "final_seed" not in writer["task"]["fields"]
        assert writer["protocols"][subset.id]["cells"] == ["left"]
        assert writer["protocols"][full.id]["cells"] == ["left", "right"]
        assert "labels.csv" not in json.dumps(writer)
        comparison = published_comparison(cfg, full, None)
        assert comparison["improved"] == (not weighted) and comparison["published_value"] == 0.6
        assert build_evidence_context(store, [full])["observations"][0]["training_executions"][0]["cell_launches"] == 2
        assert build_execution_context(store, [full])["observations"][0]["executions"][0]["cell_launches"] == 2
        assert not published_comparison(cfg, full.model_copy(update={"metric_rows": full.metric_rows[:-1]}), None)["valid"]
        forged = full.model_copy(deep=True)
        forged.metric_rows[0]["cell"] = "right"
        assert not published_comparison(cfg, forged, None)["improved"]
        cfg.workflow.paper.reported_value = 0.25
        assert not published_comparison(cfg, full, None)["valid"]
        cfg.workflow.paper.reported_value = 0.6
        with pytest.raises(ValueError, match="seeds"):
            runner.execute("missing-seed", baseline, seeds=[11])
        extra = runner.execute("fresh", baseline, phase="rebuttal", seeds=[123])
        assert [row["seed"] for row in extra.metric_rows] == [123, 123]
        audit = audit_live(store.root)
        assert audit["status"] == "pass" and audit["verification"]["complete"], audit["errors"]
        (store.root / full.artifact_refs[0]["right/submission.csv"]).write_text("tampered")
        assert audit_live(store.root)["status"] == "fail"


def test_failed_grid_cell_never_yields_partial_success(tmp_path, monkeypatch):
    cfg = grid_config(tmp_path)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        runner.raw_executor.fail_at = 3
        result = runner.execute("broken", runner.adapter.baseline())
        assert result.status == "execution_failed"
        assert not result.metric_rows and not result.values and result.value is None
        assert not published_comparison(cfg, result, None)["improved"]
        assert len(runner.raw_executor.calls) == 3


@pytest.mark.parametrize("bad", ["source", "hash", "score", "table", "seed", "analysis", "answers",
                                  "public", "duplicate", "unknown", "all", "seeds-only", "linked", "protected"])
def test_requires_exact_paper_grid_before_dispatch(tmp_path, bad):
    cfg = grid_config(tmp_path)
    dev, problem = cfg.development, cfg.workflow.paper
    root = tmp_path / "original"
    manifest = root / "benchmark.json"
    if bad == "source":
        dev.benchmark_grid = None
    elif bad == "hash":
        problem.benchmark_grid_sha256 = "0" * 64
    elif bad == "score":
        problem.reported_value = 0.45
    elif bad == "table":
        problem.table = "Alternate"
    elif bad == "seed":
        dev.seeds = [11]
    elif bad == "analysis":
        dev.settings["problem_type"] = "regression"
    elif bad in {"answers", "public"}:
        next((root / "left" / bad).iterdir()).write_text("tampered")
    elif bad in {"duplicate", "unknown", "all", "seeds-only"}:
        value = json.loads(manifest.read_bytes())
        value["subset"] = {"unknown": ["other"], "duplicate": ["left", "left"]}.get(bad, ["left", "right"])
        value["subset_seeds"] = [11] if bad == "seeds-only" else [11, 19]
        manifest.write_bytes(canonical(value))
        problem.benchmark_grid_sha256 = dev.benchmark_grid.manifest_sha256 = file_hash(manifest)
    elif bad == "linked":
        source = root / "left" / "answers" / "labels.csv"
        source.unlink()
        source.symlink_to(root / "right" / "answers" / "labels.csv")
    else:
        cfg.native.private_dir = root / "left" / "answers"
    with pytest.raises(ValueError):
        require_paper_grid(cfg)


def single_cell_grid(tmp_path, rows):
    cfg = grid_config(tmp_path)
    file = tmp_path / "original" / "benchmark.json"
    value = json.loads(file.read_bytes())
    value["cells"] = value["cells"][:1]
    cfg.development.seeds = value["seeds"] = [11]
    value["analysis_sha256"] = analysis_sha256(cfg.development)
    value["subset_rows"] = rows
    from scientisttwo.store import digest
    value["subset_rows_sha256"] = digest(canonical(rows))
    file.write_bytes(canonical(value))
    cfg.workflow.paper.benchmark_grid_sha256 = cfg.development.benchmark_grid.manifest_sha256 = file_hash(file)
    return cfg


def test_single_cell_only_uses_declared_test_rows_for_subset(tmp_path, monkeypatch):
    cfg = single_cell_grid(tmp_path, [1])
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        subset = store.json(store.get("prepared/subset"))
        full = store.json(store.get("prepared/full"))
        assert (Path(subset["public"]) / "left/test.csv").read_text() == "ID,X\n4,blue-left\n"
        assert subset["cells"]["left"]["labels"] == [1]
        assert full["cells"]["left"]["labels"] == [0, 1]
        assert full["files"]["left/train.csv"] == subset["files"]["left/train.csv"]
        assert full["files"]["left/test.csv"]["sha256"] == file_hash(tmp_path / "original/left/public/test.csv")
        assert runner.execute("bad-full-predictions-on-subset", runner.adapter.baseline(), "subset").status == "invalid"
        assert runner.execute("full", runner.adapter.baseline(), "full").status == "success"
        assert audit_live(store.root)["status"] == "pass"


@pytest.mark.parametrize("rows", [[], [2], [0, 1], [-1], [1, 1], [1, 0]])
def test_row_subset_cannot_replace_the_full_benchmark(tmp_path, rows):
    cfg = single_cell_grid(tmp_path, rows)
    with pytest.raises(ValueError):
        load_development(cfg.native, cfg.development)


def test_hash_change_and_missing_grid_do_not_promote_a_development_split(tmp_path, monkeypatch):
    cfg = grid_config(tmp_path)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        full = runner.execute("valid", runner.adapter.baseline())
        assert published_comparison(cfg, full, None)["improved"]
        forged = full.model_copy(update={"benchmark_grid_sha256": None})
        assert not published_comparison(cfg, forged, None)["valid"]
        assert not published_comparison(cfg, full.model_copy(update={"protocol_ref": "other"}), None)["valid"]
        cfg.development.benchmark_grid = None
        cfg.workflow.paper.benchmark_grid_sha256 = None
        cfg.model = "scripted-fixture-v1"
        assert not published_comparison(cfg, full, None)["valid"]
        with pytest.raises(ValueError, match="benchmark_grid"):
            runner.preflight()


def test_single_cell_row_hash_cannot_be_substituted(tmp_path):
    cfg = single_cell_grid(tmp_path, [0])
    file = tmp_path / "original" / "benchmark.json"
    raw = json.loads(file.read_bytes())
    raw["subset_rows"] = [1]
    file.write_bytes(canonical(raw))
    cfg.workflow.paper.benchmark_grid_sha256 = cfg.development.benchmark_grid.manifest_sha256 = file_hash(file)
    with pytest.raises(ValueError, match="row subset"):
        require_paper_grid(cfg)


@pytest.mark.container
def test_grid_docker(tmp_path):
    """Use a prebuilt local image and the real runner. No network or inference."""
    import os
    from types import SimpleNamespace
    import time
    from scientisttwo.process import run_process
    from scientisttwo.research import paper_tools
    from scientisttwo.research.agent_execution import ExecutionReceipt, _Execution, _feedback, dispatch
    from scientisttwo.store import digest

    image = os.getenv("SCIENTISTTWO_WORKSPACE_IMAGE")
    if not image:
        pytest.skip("Set SCIENTISTTWO_WORKSPACE_IMAGE to a prebuilt Python image")
    cfg = grid_config(tmp_path)
    cfg.native = grid_workspace(cfg)
    cfg.native.image = image
    cfg.native.context = os.getenv("SCIENTISTTWO_TEST_CONTEXT")
    adapter = load_development(cfg.native, cfg.development)
    with closing(Store(tmp_path / "run")) as store:
        store.set("live_spec_ref", store.put_json(cfg))
        store.set("live_adapter_identity", adapter.identity())
        runner = DevelopmentRunner(store, cfg, adapter, Budget(store, cfg))
        runner.preflight()
        controller = SimpleNamespace(store=store, runner=runner)
        candidate = adapter.baseline()
        for phase in ("subset", "rebuttal", "full"):
            additional = phase == "rebuttal"
            key = "method/0/rebuttal/0/0/experiment/review-set/cell-right" if additional else phase
            seeds = [33] if additional else adapter.grid.phase_seeds(phase)
            task = {"key": key, "phase": phase, "seeds": seeds,
                    "candidate_sha256": digest(canonical(candidate)), "coder_turn": 2, "origin": None}
            action = _Execution(controller, task, candidate)
            replies = []
            for attempt in range(2):
                folder = tmp_path / f"mcp-{phase}-{attempt}"
                folder.mkdir()
                deadline = time.time() + runner.budget.remaining()
                argv = paper_tools.prepare(
                    folder, ["-"], {"experiment": task}, ExecutionReceipt.model_json_schema(),
                    execution_deadline=deadline,
                )
                options = {k.split("=")[0].split(".")[-1]: json.loads(k.split("=", 1)[1])
                           for k in argv if k.startswith("mcp_servers.scientisttwo.")}
                assert options["enabled_tools"] == ["run_experiment"]
                message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "run_experiment", "arguments": {}}}
                process, trace, waited = dispatch(
                    action, folder, run_process, [options["command"], *options["args"]], 30,
                    request_id=f"{phase}-{attempt}", expires_at=deadline, stdin=json.dumps(message) + "\n",
                )
                assert not action.error and process.code == 0, (action.error, process.stderr)
                reply = json.loads(process.stdout)["result"]
                assert not reply["isError"], reply
                feedback = json.loads(reply["content"][0]["text"])
                assert trace["feedback_sha256"] == digest(canonical(feedback))
                assert (waited > 0) if attempt == 0 else (waited == 0)
                replies.append(feedback)
            result = runner.execute(key, candidate, phase, seeds=seeds)
            assert result.status == "success", feedback
            assert replies[0] == replies[1] == _feedback(store, result)
            assert result.value == 1.0
            assert len(result.metric_rows) == (4 if phase == "full" else 1)
            if additional:
                assert result.metric_rows == [{"cell": "right", "seed": 33, "metrics": {"accuracy": 1.0}}]
            for i, group in enumerate(result.log_refs):
                record = store.json(group)
                assert all("--network=none" in store.json(c["receipt_ref"])["argv"] for c in record["cells"])
                assert feedback["execution_logs"][i]["tail"].count("complete seed") == len(record["cells"])
        assert published_comparison(cfg, result, None)["improved"]
        assert len(runner.budget.summary()) == 3 and not store.get("live_final")
        audit = audit_live(store.root)
        assert audit["status"] == "pass" and audit["verification"]["complete"], audit["errors"]
        assert len(audit["verification"]["host_metric_recomputations"]) == 4
