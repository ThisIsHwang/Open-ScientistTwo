"""No provider, Docker daemon or subject-specific data needed to inspect checkpoints."""
from contextlib import closing
import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from scientisttwo.research.live_pilot_cli import locked_store
from scientisttwo.revision import cli, workflow
from scientisttwo.revision.ledger import Ledger
from scientisttwo.store import Store
from test_existing_revision import project as project


@pytest.fixture
def inspect(project, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected external call")

    for attr in ("check_allowance", "require_search_credentials", "run_process", "Worker"):
        monkeypatch.setattr(cli, attr, forbidden)
    output = tmp_path / "results"

    def invoke(command="status", *options):
        return CliRunner().invoke(cli.app, [command, str(project.root / "project.json"),
                                            str(output), *options])
    return output, invoke


def test_status_and_resume_cannot_initialize_a_new_project(inspect):
    output, invoke = inspect
    assert invoke().exit_code == 2
    assert invoke("resume", "--allow-live", "--allow-experiments", "--allow-literature-network").exit_code == 2
    assert not output.exists()


def test_inspect_does_not_reserve_operations_or_reset_deadline(project, inspect, monkeypatch):
    output, invoke = inspect
    with locked_store(output) as store:
        workflow.bind(store, project, False)
        assert json.loads(invoke().stdout) == {"state": "busy", "action": "wait"}
        assert invoke("resume", "--allow-live", "--allow-experiments", "--allow-literature-network").exit_code == 2
        ledger = Ledger(store, project.config, SimpleNamespace(synthetic=True))
        ledger.budget.remaining()
        deadline = store.get("live_deadline")
    report = json.loads(invoke().stdout)
    assert report["action"] == "resume" and report["deadline"] == deadline
    assert report["operations"] == {"model": 0, "experiment": 0}
    monkeypatch.setattr("scientisttwo.revision.recovery.sources", lambda: {"test": "changed"})
    assert json.loads(invoke().stdout)["action"] == "review_source_change"
    assert invoke("resume").exit_code == 2
    with closing(Store(output)) as store:
        assert store.get("live_deadline") == deadline
        assert not store.db.execute("SELECT * FROM live_operations").fetchall()
        store.set("live_deadline", 1)
    assert json.loads(invoke().stdout)["state"] == "budget_reached"
    assert not (output / "status.json").exists()


@pytest.mark.parametrize("kind", ["model", "search", "changed_inputs"])
def test_blocked_recovery_never_dispatches_or_echoes_payloads(project, inspect, kind):
    output, invoke = inspect
    with closing(Store(output)) as store:
        workflow.bind(store, project, False)
        if kind == "search":
            with closing(Store(output / "round-000" / "search")) as cache:
                cache.set("research/literature/request/opaque", {"started": "private text"})
        elif kind == "model":
            ledger = Ledger(store, project.config, SimpleNamespace(synthetic=True))
            ledger.budget.reserve("model/unresolved/0", "model", {"input": "private text"})
        else:
            (project.data / "example.py").write_text("private text")
    result = invoke()
    assert result.exit_code == 2 and "private text" not in result.output
    assert json.loads(result.stdout)["state"] == "blocked"
    if kind != "changed_inputs":
        assert json.loads(result.stdout)["reason"] == "unknown_completion"
    assert invoke("resume", "--allow-live", "--allow-experiments", "--allow-literature-network",
                  "--resume-with-fix").exit_code != 0



def test_resume_requires_explicit_review_of_source_change_and_keeps_original_clock(
        inspect, project, monkeypatch):
    output, invoke = inspect
    with locked_store(output) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace(synthetic=True))
        ledger.budget.remaining()
        deadline = store.get("live_deadline")
        old_versions = store.get("revision/versions")

    changed = {"test-source": "updated"}
    monkeypatch.setattr(workflow, "sources", lambda: changed)
    monkeypatch.setattr("scientisttwo.revision.recovery.sources", lambda: changed)
    flags = ["--allow-live", "--allow-experiments", "--allow-literature-network"]
    assert invoke("resume", *flags).exit_code == 2
    with closing(Store(output)) as store:
        assert store.get("revision/versions") == old_versions

    checks = []
    monkeypatch.setattr(cli, "run_process", lambda *_: SimpleNamespace(code=0, stdout="ChatGPT", stderr=""))
    monkeypatch.setattr(cli, "require_search_credentials", lambda provider: checks.append(provider))
    monkeypatch.setattr(cli, "check_allowance", lambda: checks.append("quota"))
    monkeypatch.setattr(cli, "Worker", lambda _: SimpleNamespace(check=lambda: checks.append("worker")))
    monkeypatch.setattr(cli, "CodexBackend", lambda *a, **kw: SimpleNamespace())

    def continue_run(store, inputs, backend, worker, *, resume_with_fix):
        workflow.bind(store, inputs, resume_with_fix)
        versions = store.get("revision/versions")
        assert versions[:-1] == old_versions and store.json(versions[-1]) == changed
        assert store.get("live_deadline") == deadline
        checks.append("resumed")

    monkeypatch.setattr(cli, "run", continue_run)
    result = invoke("resume", *flags, "--resume-with-fix")
    assert result.exit_code == 0, result.output
    assert checks == ["openalex_s2", "quota", "worker", "resumed"]


def test_retry_requires_exact_timeout_and_local_confirmation(inspect, project, monkeypatch):
    from scientisttwo.research.paper import MetaVerdict
    from scientisttwo.store import digest

    output, invoke = inspect
    key = "model/test/0"
    with locked_store(output) as store:
        workflow.bind(store, project, False)
        ledger = Ledger(store, project.config, SimpleNamespace(synthetic=True))
        request = dict(model=project.config.model, role="paper_meta", inputs={}, schema=MetaVerdict.model_json_schema())
        ledger.budget.reserve(key, "model", request)
        store.set("request/" + key, store.put_json(request))
        ledger.budget.finish(key, "failed", dict(retry=False, usage=None, reason_sha256=digest(
            b"Codex invocation timed out. Response discarded.")), project.config.model_seconds)
    report = json.loads(invoke().stdout)
    assert report["operation"] == key and report["action"] == "confirm_local_termination"
    flags = ["--allow-live", "--allow-experiments", "--allow-literature-network"]
    assert invoke("resume", *flags).exit_code == 2
    assert invoke("resume", *flags, "--retry-terminated-timeout", "other").exit_code == 2
    monkeypatch.setattr(cli, "run_process", lambda *_: SimpleNamespace(code=0, stdout="ChatGPT", stderr=""))
    monkeypatch.setattr(cli, "require_search_credentials", lambda *_: None)
    monkeypatch.setattr(cli, "check_allowance", lambda: None)
    monkeypatch.setattr(cli, "Worker", lambda _: SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(cli, "CodexBackend", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(cli, "run", lambda *a, **kw: None)
    result = invoke("resume", *flags, "--retry-terminated-timeout", key)
    assert result.exit_code == 0, result.output
    report = json.loads(invoke().stdout)
    assert report["action"] == "resume" and report["failed_operations"] == report["unknown_usage"] == 1


def test_corrections_require_exact_explicit_resume_and_sealed_audit(inspect, project, monkeypatch):
    output, invoke = inspect
    with locked_store(output) as store:
        workflow.bind(store, project, False)
    flags = ["--allow-live", "--allow-experiments", "--cached-literature-only", "--resume-with-fix"]
    additional = ["--continue-corrections", "--correction-token-threshold", "10000000"]
    for options in (flags + additional[1:], flags + additional, flags[:-1] + additional,
                    flags + additional + ["--strengthen-evidence"], flags + ["--allow-literature-network"]):
        assert invoke("resume", *options).exit_code == 2
    observed = []
    monkeypatch.setattr(cli, "inspect_run", lambda *a: dict(state="retained_incumbent", result_stands=False,
                                                          legacy_correction=True, source_changed=True))
    monkeypatch.setattr(cli, "run_process", lambda *_: SimpleNamespace(code=0, stdout="ChatGPT", stderr=""))
    monkeypatch.setattr(cli, "Worker", lambda _: SimpleNamespace(check=lambda: None))
    monkeypatch.setattr(cli, "CodexBackend", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(cli, "run", lambda s, i, b, w, **kw: observed.append((b.cached_literature_only, kw)))
    assert invoke("resume", *flags, *additional).exit_code == 0
    assert observed == [(True, dict(resume_with_fix=True, continue_edits=True, correction_threshold=10_000_000))]
