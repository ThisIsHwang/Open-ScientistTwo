"""Exercise the real review schedule and the revision loop without paid services."""
from contextlib import closing
import json

import pytest
from typer.testing import CliRunner

from scientisttwo.backends import BackendError
from scientisttwo.models import AgentResult
from scientisttwo.process import ProcessResult
from scientisttwo.revision import workflow
from scientisttwo.revision.cli import app
from scientisttwo.revision.ledger import Ledger
from scientisttwo.revision.project import Inputs, Project
from scientisttwo.revision.sandbox import Worker
from scientisttwo.revision.stages import Program, Revision, apply_edits
from scientisttwo.store import IntegrityError, Store, digest
from test_scientisttwo_v1 import make, transport


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "source"
    data = root / "materials"
    data.mkdir(parents=True)
    (data / "example.py").write_text("x = 1")
    (root / "paper").mkdir()
    (root / "paper/manuscript.tex").write_text(
        "\\documentclass{article}\n\\title{Fixture}\n\\begin{document}\n"
        "\\begin{abstract}An example.\\end{abstract}\nInitial missing evidence.\n\\end{document}\n"
    )
    path = root / "project.json"
    path.write_text(json.dumps(dict(
        title="Fixture", cutoff_date="2026-09-17", author_guidelines="Synthetic only",
        tex_image="sha256:" + "1" * 64, python_image="sha256:" + "2" * 64,
        campaign_seconds=1200, max_calls=65, token_stop_threshold=9000000, max_experiments=4)))
    return Inputs(path)


def test_no_live_without_opt_ins_and_no_paths_outside_catalog(project, tmp_path):
    runner = CliRunner()
    path = str(project.root / "project.json")
    check = runner.invoke(app, ["check", path])
    assert check.exit_code == 0
    policy = json.loads(check.stdout)
    assert (policy["writer"], policy["writer_effort"]) == ("gpt-6.3-astra", "high")
    assert runner.invoke(app, ["until-accept", path, str(tmp_path / "out")]).exit_code != 0
    assert not (tmp_path / "out").exists()
    assert project.excerpts(["../project.json", "/tmp/test"]) == {}
    (project.data / "alias").symlink_to(path)
    with pytest.raises(ValueError):
        project.check()


def revision(start=5, end=5, text="An actual new empirical result with limitations, comparing both groups."):
    return dict(edits=[dict(start_line=start, end_line=end, replacement=text)],
                evidence_used=["round-000/task-1"], response_to_review="Full correction")


@pytest.mark.parametrize("proposal", [
    revision(1, 2), revision(5, 6, r"\input{secret}"), revision(5, 99),
    revision(text="Initial missing evidence. % No change"), dict(revision(), evidence_used=["bogus"]),
])
def test_invalid_edits_are_not_scored(project, proposal):
    with pytest.raises(ValueError):
        apply_edits(project.tex, Revision.model_validate(proposal), [{"id": "round-000/task-1", "valid": True}])


def test_experiment_sandbox_never_uses_host_code(project, monkeypatch):
    def fake(argv, timeout, *, stdin, **kwargs):
        assert "--network=none" in argv and "--read-only" in argv and "--pull=never" in argv
        assert "65534:65534" in argv and "--cap-drop=ALL" in argv
        assert argv[argv.index("--mount") + 1].endswith("dst=/src,readonly")
        assert argv[-5:] == ["python", project.config.python_image, "-I", "-B", "-"]
        assert stdin == "synthetic" and stdin not in argv
        return ProcessResult(0, '{"results":[1],"checks":["OK"]}', "", .01)
    monkeypatch.setattr("scientisttwo.revision.sandbox.run_process", fake)
    assert Worker(project).experiment("synthetic", 5)["ok"]


def test_real_review_repair_revision_rereview_and_replay(project, tmp_path, monkeypatch):
    original, fixture, _ = make(tmp_path)
    old_job = Project.job
    monkeypatch.setattr(Project, "job", lambda self, tex: old_job(self, tex).model_copy(
        update={"search_provider": "vertex_google"}))
    monkeypatch.setattr(workflow, "guarded_transport", transport)
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda delay: None)
    calls, experiments = [], []

    class Backend:
        synthetic = True

        def invoke(self, role, inputs, schema):
            calls.append(role)
            model = project.config.model
            status = json.loads((store.root / "status.json").read_text())
            request = store.json(store.get("request/" + status["operation"]))
            effort = "high" if role == "draft_enhancer" else "max"
            assert request["reasoning_effort"] == status["effort"] == effort
            if role == "paper_meta":
                assert calls.count("peer_review") == 2
                payload = dict(decision="Accept", reason="Fixture")
            elif role == "rebuttal_planner":
                payload = dict(tasks=[dict(question="Which?", design="Test", files=["example.py"])],
                               limitations="No external data")
            elif role == "rebuttal_coder":
                payload = dict(code="# Fixture, do not run: " + str(len(experiments)),
                               rationale="Synthetic", additional_files=[])
            elif role == "paper_rules":
                payload = dict(supported=True, reason="OK", corrections=[])
            elif role == "paper_alignment":
                payload = dict(supported=True, reason="OK", corrections=[], other_numbers=[], score_claims=[
                    dict(observation_id="round-000/task-1", metric="/results/0", field="aggregate",
                         percent=False, positions=[0])])
            elif role == "experiment_critic":
                payload = dict(valid=True, explanation="test only")
            elif role == "draft_enhancer":
                model = "gpt-6.3-astra"
                assert inputs["evidence"][0]["measured"]["results"] == [5]
                payload = revision(text="Across the complete sample we measured an outcome of 5 units.")
            else:
                payload = original.backend.responder(role, inputs)
                if role == "peer_review":
                    payload["score"] = 6 if calls.count(role) == 1 else 8
            assert request["model"] == status["model"] == model
            return AgentResult(payload=schema.model_validate(payload).model_dump(mode="json"),
                               model=model, backend="fixture", synthetic=True, usage={"input_tokens": 2})

    class FakeWorker:
        inputs = project
        def compile(self, tex, seconds):
            return b"%PDF-" + tex.encode()

        def experiment(self, code, seconds):
            experiments.append(code)
            return dict(ok=len(experiments) > 1, output={"results": [5]}, source=digest(code.encode()))

    try:
        with closing(Store(tmp_path / "revision")) as store:
            scores = workflow.run(store, project, Backend(), FakeWorker())
            assert [s["score"] for s in scores] == [6, 8]
            assert len(experiments) == 3 and calls.count("peer_review") == 2
            assert sum(role.startswith("peer_") for role in calls) == 40
            assert calls.count("draft_enhancer") == 1 and calls.count("paper_meta") == 1
            assert [s["meta"] for s in scores] == [None, "Accept"]
            assert store.json(store.get("revision/result"))["outcome"] == "meta_accepted"
            assert calls.count("paper_rules") == calls.count("paper_alignment") == 1
            assert calls.index("paper_rules") < calls.index("experiment_critic")
            assert calls.index("paper_meta") < calls.index("paper_alignment")
            report = store.json(store.get("revision/coe"))
            assert not report["result_stands"] and "numerical_auditor" not in calls
            assert report["coe_checks"] == dict(score_verification="pass", specification_compliance="pass",
                                                reference_verification="unverified", method_code_alignment="pass")
            count = len(calls)
            path = store.root / "scores.json"
            saved = path.read_bytes()
            assert scores == workflow.run(store, project, Backend(), FakeWorker())
            assert path.read_bytes() == saved
            path.write_text("[]")
            with pytest.raises(IntegrityError, match="Score history"):
                workflow.run(store, project, Backend(), FakeWorker())
            assert path.read_text() == "[]"
            path.write_bytes(saved)
            assert len(calls) == count and len(experiments) == 3
            project.identity["threshold"] = 4
            with pytest.raises(IntegrityError, match="changed"):
                workflow.run(store, project, Backend(), FakeWorker())
    finally:
        fixture.close()


def test_replay_accepts_historical_nonwriter_only_with_unchanged_effort(project, tmp_path):
    class Backend:
        synthetic = True

    with closing(Store(tmp_path / "legacy")) as store:
        ledger = Ledger(store, project.config, Backend())
        ledger.replay = True
        operation = "model/code/0"
        original = dict(role="rebuttal_coder", inputs={}, schema=Program.model_json_schema(),
                        model=project.config.model)
        program = Program(code="# Historical fixture only", rationale="Test", additional_files=[])
        result = AgentResult(payload=program.model_dump(), model=project.config.model,
                             backend="fixture", synthetic=True, usage={"input_tokens": 2})
        store.set("request/" + operation, store.put_json(original))
        ledger.budget.reserve(operation, "model", original)
        ledger.budget.finish(operation, "success", result, 0, 2)
        assert ledger.ask("code", "rebuttal_coder", {}, Program) == program
        store.set("request/" + operation, store.put_json(dict(original, reasoning_effort="high")))
        with pytest.raises(IntegrityError, match="changed"):
            ledger.ask("code", "rebuttal_coder", {}, Program)


def test_confirmed_failure_is_retried_but_unknown_completion_is_not(project, tmp_path, monkeypatch):
    class Backend:
        synthetic = True
        count = 0

        def invoke(self, role, inputs, schema):
            self.count += 1
            if self.count == 1:
                raise BackendError("Codex reported a failed turn")
            raise KeyboardInterrupt

    monkeypatch.setattr("scientisttwo.revision.ledger.time.sleep", lambda _: None)
    with closing(Store(tmp_path / "claims")) as store:
        backend = Backend()
        ledger = Ledger(store, project.config, backend)
        with pytest.raises(KeyboardInterrupt):
            ledger.ask("a", "rebuttal_coder", {}, Program)
        with pytest.raises(IntegrityError, match="Unknown completion"):
            ledger.ask("a", "rebuttal_coder", {}, Program)
        assert backend.count == 2


@pytest.mark.parametrize("warn_through,passes,success", [(0, 2, True), (2, 3, True), (3, 3, False)])
def test_review_line_numbers_must_settle_before_returning_pdf(tmp_path, warn_through, passes, success):
    """Exercise the worker shell loop with an offline TeX stand-in."""
    import subprocess

    from scientisttwo.revision.sandbox import COMPILE

    # Keep every test write in tmp_path. No host TeX installation is required.
    commands = r"""
xelatex() {
    echo x >> calls
    : > manuscript.log
    if [ "$pass" -le "$warn_through" ]; then
        echo 'Package lineno Warning: Line number reference failed, re-run to get it right.' > manuscript.log
    fi
}
pdfinfo() { echo 'Pages: 1'; }
base64() { echo 'result'; }
"""
    script = COMPILE.replace("cp -R /src/. .", ":").replace("/tmp/build-log", "build-log")
    result = subprocess.run(["sh", "-c", f"warn_through={warn_through}\n" + commands + script],
                            cwd=tmp_path, input="", capture_output=True, text=True)
    assert (result.returncode == 0) == success
    assert ("result" in result.stdout) == success
    assert len((tmp_path / "calls").read_text().splitlines()) == passes


@pytest.mark.parametrize("cap, remaining, expected", [
    (None, 17120.5, 17120.5), (300, 17120.5, 300), (300, 135.5, 135.5)
])
def test_experiment_uses_remaining_campaign_time(project, tmp_path, monkeypatch, cap, remaining, expected):
    path = project.root / "project.json"
    values = dict(json.loads(path.read_text()), campaign_seconds=21600)
    if cap is not None:
        values["experiment_seconds"] = cap
    path.write_text(json.dumps(values))
    inputs = Inputs(path)
    assert inputs.config.experiment_seconds == (cap or 21600)
    with closing(Store(tmp_path / "run")) as store:
        workflow.bind(store, inputs, False)
        ledger = Ledger(store, inputs.config, Worker(inputs))
        monkeypatch.setattr(ledger.budget, "remaining", lambda: remaining)

        def run(code, seconds):
            assert seconds == expected
            return dict(source=digest(code.encode()), ok=True, output={"results": [1]})

        worker = Worker(inputs)
        monkeypatch.setattr(worker, "experiment", run)
        assert ledger.experiment("coe/replay/t", worker, "print(1)", {})["ok"]


def test_preserve_legacy_implicit_experiment_limit(project, tmp_path):
    path = project.root / "project.json"
    original = json.loads(path.read_text())
    root = tmp_path / "old"
    path.write_text(json.dumps(dict(original, experiment_seconds=900)))
    old = Inputs(path)
    with closing(Store(root)) as store:
        workflow.bind(store, old, False)
    path.write_text(json.dumps(original))
    assert Inputs(path, campaign=root, historical=True).identity == old.identity
    assert Inputs(path).config.experiment_seconds == original["campaign_seconds"]
    path.write_text(json.dumps(dict(original, experiment_seconds=650)))
    assert Inputs(path, campaign=root).config.experiment_seconds == 650
