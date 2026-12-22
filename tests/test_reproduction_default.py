"""Normal entry points must produce the full, immutable research workflow."""
import json

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from scientisttwo.live.models import LiveSpec
from test_paperorchestra_research_workflow import cli_creation
from test_scientisttwo_v1 import IMAGE, PROBLEM


def prepare(tmp_path, monkeypatch):
    app, args, output, _ = cli_creation(tmp_path, monkeypatch)
    i = args.index("--model")
    del args[i:i+2]
    args.extend(["--compiler-image", IMAGE, "--token-stop-threshold", "5000000"])
    return app, args, output


def test_default_study(tmp_path, monkeypatch):
    app, args, output = prepare(tmp_path, monkeypatch)
    source = tmp_path / "problem.json"
    missing = CliRunner().invoke(app, args)
    assert missing.exit_code and "problem.json" in missing.output and not output.exists()
    source.write_text(PROBLEM.model_dump_json())
    dev = tmp_path / "development.json"
    data = json.loads(dev.read_text())
    data.pop("epsilon", None)
    dev.write_text(json.dumps(data))
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.exception or result.output
    config = LiveSpec.model_validate_json(output.read_text())
    assert (config.model, config.provider.reasoning_effort) == ("gpt-6.3-astra", "max")
    assert config.workflow.paper == PROBLEM and config.call_seconds == 1800
    assert config.max_experiments == 180 and config.development.epsilon == 0
    assert config.workflow.writer_backend == "paperorchestra" and config.workflow.require_pdf
    assert config.workflow.version == 2 and config.agent_output_retries == 3
    assert config.workflow.paperorchestra_max_calls is None
    assert config.workflow.paperorchestra_reflections == 3
    assert config.workflow.paperorchestra_plotting == "paperbanana"
    assert config.workflow.paperorchestra_discovery == "outline"
    assert config.workflow.writing_refinements == 0
    for name, value in [
        ("paperorchestra_reflections", 1), ("paperorchestra_plotting", "supplied"),
        ("paperorchestra_literature", "frozen"), ("paperorchestra_discovery", "legacy"),
        ("writing_refinements", 1), ("paperorchestra_max_calls", 54), ("novelty_attempts", 2),
    ]:
        altered = config.model_dump()
        altered["workflow"][name] = value
        with pytest.raises(ValidationError):
            LiveSpec.model_validate(altered)


@pytest.mark.parametrize("flag", ["--mode", "--writer-backend", "--workflow-profile",
                                  "--paperorchestra-literature"])
def test_no_research_shortcut(tmp_path, monkeypatch, flag):
    app, args, output = prepare(tmp_path, monkeypatch)
    (tmp_path / "problem.json").write_text(PROBLEM.model_dump_json())
    assert CliRunner().invoke(app, [*args, flag, "other"]).exit_code == 2
    assert not output.exists()


def test_short_run_defaults_to_study_and_forwards_no_permissions(tmp_path, monkeypatch):
    from scientisttwo.cli import app
    from scientisttwo.live import cli

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["run"]).exit_code == 2
    assert not (tmp_path / "runs").exists()
    (tmp_path / "study.json").write_text('{"native": {}}')
    calls = []
    monkeypatch.setattr(cli, "run", lambda *args: calls.append(args))
    result = runner.invoke(app, ["run"])
    assert result.exit_code == 0, result.exception or result.output
    assert calls[0][0].name == "study.json" and calls[0][2:] == (False, False)


def test_only_subset_reproduced_and_distinct_published_target(tmp_path):
    from test_scientisttwo_v1 import make, verify_paper

    controller, store, _ = make(tmp_path, publication=0.75)
    try:
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        assert set(controller.baselines) == {"subset"}
        assert not store.get("baseline-attempt/baseline/full")
        assert not store.get("request/baseline/full/rules")
        report = verify_paper(store, controller.config)[0]
        assert not store.get("live_frozen") and not store.get("live_final")
        score = store.get("paper/result")["best"]["result"]["value"]
        assert report["gain_percent"] == pytest.approx(100 * (0.75 - score) / 0.75)
        assert report["gain_source"] == "synthetic"
    finally:
        store.close()


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 4, -1])
def test_freeze_output_corrections_limit(tmp_path, monkeypatch, limit):
    app, args, output = prepare(tmp_path, monkeypatch)
    (tmp_path / "problem.json").write_text(PROBLEM.model_dump_json())
    result = CliRunner().invoke(app, [*args, "--agent-output-retries", str(limit)])
    if limit < 0 or limit > 3:
        assert result.exit_code == 2 and not output.exists()
        return
    assert result.exit_code == 0, result.exception
    assert LiveSpec.model_validate_json(output.read_text()).agent_output_retries == limit
