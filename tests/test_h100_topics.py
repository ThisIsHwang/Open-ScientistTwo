"""Verify the offline catalog, frozen budgets and isolation from Appendix A.1."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from scientisttwo.live.models import LiveSpec
from scientisttwo.research.cli import app as workflow
from scientisttwo.research.h100 import IDS, get_topic, topics
from scientisttwo.research.paper_audit import summarize
from scientisttwo.research.policy import PaperProblem, benchmark_titles
from test_paperorchestra_pdf import IMAGE
from test_paperorchestra_research_workflow import cli_creation


def test_h100_export_and_published_values(tmp_path):
    folder = tmp_path / "topics"
    args = ["h100", "--output", str(folder)]
    result = CliRunner().invoke(workflow, args)
    assert result.exit_code == 0, (result.output, result.exception)
    overview = json.loads(result.output)
    assert not overview["execution_authorized"] and overview["live_model_calls"] == 0
    assert overview["n_planned"] == len(list(folder.glob("*.json"))) == 10
    assert set(IDS) == set(overview["topics"])
    assert len({t.title for t in topics().values()}) == 10
    assert not set(IDS).intersection(benchmark_titles())
    for identifier in IDS:
        plan = overview["topics"][identifier]
        problem = PaperProblem.model_validate_json((folder / f"{identifier}.json").read_text())
        assert problem.benchmark_id == identifier
        assert plan["code"] in problem.problem and plan["question_ko"] in problem.problem
        assert all(name in problem.problem for name in plan["search_space"])
        if "emnlp" in identifier:
            assert "-MAIN" in plan["session"] and "range=" in plan["oral_program"]
            assert "2026.emnlp-main" in problem.url
        else:
            assert "neurips.cc/virtual/2026/oral/" in plan["oral_program"]
        for key in ("title", "url", "table", "direction", "metric", "reported_value"):
            data = problem.model_dump()
            data[key] = 0.1 if key == "reported_value" else "changed"
            with pytest.raises(ValidationError):
                PaperProblem.model_validate(data)
    assert CliRunner().invoke(workflow, args).exit_code == 2
    assert CliRunner().invoke(workflow, ["h100", "h100-naacl26-01"]).exit_code == 2
    assert CliRunner().invoke(workflow, ["h100", "h100-emnlp26-06"]).exit_code == 2


def test_h100_paper_coverage_keeps_the_original_denominator():
    rows = [{"input_id": key, "outcome": "no_successful_idea"} for key in IDS]
    partial = summarize(rows[:6])
    assert partial["n_planned"] == 10 and partial["success_percent"] is None
    assert partial["by_venue"]["emnlp26"] == {"planned": 5, "supplied": 5, "successful": 0}
    assert partial["by_venue"]["neurips26"]["supplied"] == 1
    assert summarize(rows)["success_percent"] == 0
    original = {"input_id": next(iter(benchmark_titles())), "outcome": "incomplete"}
    assert summarize([original])["n_planned"] == 107
    with pytest.raises(ValueError, match="separately"):
        summarize(rows + [original])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + rows[:1])


def _inputs(tmp_path, monkeypatch, identifier):
    app, args, output, _ = cli_creation(tmp_path, monkeypatch)
    native, dev = Path(args[1]), tmp_path / "development.json"
    data = json.loads(native.read_text())
    topic = get_topic(identifier)
    data.update(metric=topic.metric, direction=topic.direction)
    data["resources"]["gpus"] = "device=3"
    data["resources"]["seconds"] = 1800
    native.write_text(json.dumps(data))
    dev.write_text(json.dumps({"adapter": "staged-fixture"}))
    args = args[: args.index("--max-calls")] + [
        "--compiler-image",
        IMAGE,
        "--h100-topic",
        identifier,
    ]
    return app, args, output, native, dev


@pytest.mark.parametrize("identifier", IDS)
def test_h100_preset_reaches_live_manifest(tmp_path, monkeypatch, identifier):
    app, args, output, native, dev = _inputs(tmp_path, monkeypatch, identifier)
    before = (native.read_bytes(), dev.read_bytes())
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    cfg = LiveSpec.model_validate_json(output.read_text())
    topic = get_topic(identifier)
    assert (native.read_bytes(), dev.read_bytes()) == before
    assert cfg.workflow.paper.benchmark_id == identifier
    assert cfg.workflow.paper.search_provider == "openalex_s2"
    assert cfg.workflow.literature["providers"] == ["openalex_s2"]
    assert cfg.search_rounds == 4 and cfg.success_target == 4
    assert cfg.provider.kind == "codex" and cfg.provider.reasoning_effort == "max"
    assert cfg.native.resources.gpus == "device=3"
    assert cfg.native.resources.seconds == topic.hours_per_seed * 3600 > 1800
    assert cfg.native.resources.grading_seconds == 7200
    assert cfg.development.seeds == topic.seeds
    assert cfg.campaign_seconds == topic.campaign_days * 86400
    assert cfg.max_experiments == 480 and cfg.max_calls == 1200
    assert cfg.call_seconds == 1800 and cfg.token_stop_threshold == 16_000_000
    if topic.guardrails:
        assert cfg.development.metric_specs.keys() == topic.guardrails.keys()
        altered = cfg.model_dump()
        altered["development"]["metric_specs"] = {}
        with pytest.raises(ValidationError, match="constraint"):
            LiveSpec.model_validate(altered)


def test_h100_explicit_limits_and_gpu_binding(tmp_path, monkeypatch):
    app, args, output, native, _ = _inputs(tmp_path, monkeypatch, "h100-neurips26-01")
    data = json.loads(native.read_text())
    for selector in [None, "all", "device=0,1"]:
        data["resources"]["gpus"] = selector
        native.write_text(json.dumps(data))
        result = CliRunner().invoke(app, args)
        assert "one allocated GPU" in str(result.exception)
        assert not output.exists()
    data["resources"].update(gpus="device=2", seconds=90000)
    native.write_text(json.dumps(data))
    args += [
        "--seconds",
        "600",
        "--max-calls",
        "5",
        "--call-seconds",
        "12",
        "--max-experiments",
        "1",
        "--token-stop-threshold",
        "123456",
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    cfg = LiveSpec.model_validate_json(output.read_text())
    assert cfg.max_calls == 5 and cfg.campaign_seconds == 600
    assert cfg.max_experiments == 1 and cfg.token_stop_threshold == 123456
    assert cfg.call_seconds == 12 and cfg.native.resources.seconds == 90000


@pytest.mark.parametrize(("budget", "expected"), [(None, 14400), (3600, 3600)])
def test_h100_timeout_reaches_candidate_executor(tmp_path, monkeypatch, budget, expected):
    from scientisttwo.live.adapters import load_development
    from scientisttwo.live.runtime import Budget, DevelopmentRunner
    from scientisttwo.store import Store
    from test_benchmark_grid import GridTransport, grid_config

    app, args, output, _, _ = _inputs(tmp_path, monkeypatch, "h100-neurips26-01")
    if budget:
        args += ["--seconds", str(budget)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    preset = LiveSpec.model_validate_json(output.read_text())
    # Exercise the live scheduler with the CLI's exact GPU and timeout settings
    # on the offline grid. Each cell runs under the same campaign deadline.
    root = tmp_path / "fixture"
    root.mkdir()
    cfg = grid_config(root)
    cfg.native.resources = preset.native.resources
    cfg.campaign_seconds = preset.campaign_seconds
    adapter = load_development(cfg.native, cfg.development)
    transport = GridTransport()
    calls = []

    def capture(argv, timeout, **options):
        if "run" in argv and any(":/workspace:rw" in item for item in argv):
            calls.append((argv, timeout))
        return transport(argv, timeout, **options)

    store = Store(tmp_path / "timeout")
    try:
        runner = DevelopmentRunner(store, cfg, adapter, Budget(store, cfg), executor=capture)
        runner.preflight()
        observation = runner.execute("experiment", adapter.baseline())
        assert observation.status == "success", observation.reason
        assert len(calls) == len(adapter.grid.cells) * len(cfg.development.seeds)
        for command, seconds in calls:
            assert "device=3" in " ".join(command)
            assert expected - 30 < seconds <= expected
    finally:
        store.close()
