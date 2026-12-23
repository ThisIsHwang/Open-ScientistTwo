"""A recorded failure and its repair survive process restarts in existing-paper mode."""

from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import stages, workflow
from scientisttwo.revision.ledger import Ledger
from scientisttwo.revision.project import Project
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project_fixture, revision
from test_scientisttwo_v1 import make, transport

project = project_fixture


@pytest.fixture
def campaign(project, tmp_path, monkeypatch):
    controller, fixture, _ = make(tmp_path)
    job = Project.job
    monkeypatch.setattr(Project, "job", lambda self, tex: job(self, tex).model_copy(
        update={"search_provider": "vertex_google"}))
    monkeypatch.setattr(workflow, "guarded_transport", transport)
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    state = SimpleNamespace(root=tmp_path / "revision", project=project, stop=None,
                            issue=None, calls=[], dispatches=[], compiles=[], experiments=[],
                            peer_scores=[6, 8])
    first = state.root / "round-000"
    publish = stages.publish
    status = Ledger.status

    def interrupt_after_publish(path, content):
        publish(path, content)
        if path == state.stop:
            state.stop = None
            raise KeyboardInterrupt

    def track_status(self, stage, **fields):
        if stage in {"model", "experiment"}:
            state.dispatches.append(fields.get("role", stage))
        status(self, stage, **fields)

    monkeypatch.setattr(stages, "publish", interrupt_after_publish)
    monkeypatch.setattr(workflow, "publish", interrupt_after_publish)
    monkeypatch.setattr(Ledger, "status", track_status)

    class Backend:
        synthetic = True

        def invoke(self, role, inputs, schema):
            state.calls.append(role)
            if role == "paper_meta":
                payload = dict(decision="Accept", reason="Synthetic limitation")
            elif role == "rebuttal_planner":
                payload = dict(tasks=[dict(question="Compare the groups?", design="Check the totals",
                                           files=["example.py"])], limitations="Synthetic fixture")
            elif role == "rebuttal_coder":
                if state.experiments:
                    index = len(state.experiments) - 1
                    receipt = json.loads((first / f"task-1-attempt-{index}.json").read_text())
                    previous = dict(code=state.experiments[index], execution=receipt)
                    if receipt["ok"]:
                        previous["critique"] = "Missing denominator"
                    assert inputs["previous"] == previous
                payload = dict(code=f"# Synthetic comparison attempt {len(state.experiments)}",
                               rationale="Compare groups", additional_files=[])
            elif role == "experiment_critic":
                assert inputs["execution"]["ok"] and inputs["execution"]["output"]["results"] == [5]
                if state.issue == "critique":
                    payload = dict(valid=False, explanation="Missing denominator")
                else:
                    payload = dict(valid=True, explanation="Only the fixture was measured")
            elif role == "draft_enhancer":
                assert state.calls.count("experiment_critic") == 1
                evidence, = inputs["evidence"]
                assert evidence["valid"] and evidence["measured"]["results"] == [5]
                assert evidence["source"] == digest(state.experiments[1].encode())
                if state.issue and state.calls.count(role) == 1:
                    payload = (revision(end=500) if state.issue == "edit" else
                               revision(text="This example has an invalid reference to a table "
                                             "summarizing both groups in the supplementary experiment."))
                else:
                    if state.issue:
                        assert inputs["previous_attempt"] == json.loads((first / "edit-error-0.json").read_text())
                    payload = revision()
            else:
                payload = controller.backend.responder(role, inputs)
                if role == "peer_review":
                    payload["score"] = state.peer_scores[state.calls.count(role) - 1]
            return AgentResult(payload=schema.model_validate(payload).model_dump(mode="json"),
                               model=project.config.model, backend="fixture", synthetic=True,
                               usage={"input_tokens": 2})

    class Worker:
        def compile(self, tex, seconds):
            assert tex not in state.compiles, "A completed compiler attempt was repeated"
            state.compiles.append(tex)
            if "invalid reference" in tex:
                raise ValueError("Undefined table reference")
            return b"%PDF-" + tex.encode()

        def experiment(self, code, seconds):
            assert code not in state.experiments
            state.calls.append("experiment")
            state.experiments.append(code)
            receipt = dict(source=digest(code.encode()), timeout=False, truncated=False)
            if len(state.experiments) == 1:
                return dict(receipt, ok=False, code=1, stderr="AssertionError: group totals disagree")
            return dict(receipt, ok=True, code=0, stderr="", output={"results": [5], "checks": ["totals"]})

    def run():
        with closing(Store(state.root)) as store:
            return workflow.run_schedule(store, project, Backend(), Worker())

    state.run = run
    try:
        yield state
    finally:
        fixture.close()


def test_resume_after_review_before_meta_reuses_frozen_search(campaign, monkeypatch):
    c = campaign
    c.peer_scores = [8]
    c.stop = c.root / "round-000/scholarpeer.json"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    assert c.calls[-1] == "peer_review" and len(c.calls) == 20

    def forbidden(*args, **kwargs):
        pytest.fail("A frozen review triggered another literature search")

    monkeypatch.setattr(workflow, "guarded_transport", forbidden)
    c.stop = c.root / "round-000/review.json"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    assert c.calls[20:] == ["paper_meta"]
    assert c.dispatches == c.calls


def test_unvalidated_experiments_cannot_advance_to_editing_or_rescoring(campaign):
    c = campaign
    c.issue = "critique"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="No successful supplementary experiment"):
            c.run()
        assert len(c.experiments) == 4
        assert c.calls.count("experiment_critic") == 3
        assert c.calls.count("peer_review") == 1 and "paper_meta" not in c.calls
        assert "draft_enhancer" not in c.calls
        assert c.dispatches == c.calls
        from scientisttwo.revision.recovery import inspect_run
        report = inspect_run(c.project, c.root)
        assert (report["state"], report["action"]) == ("evidence_exhausted", "inspect_evidence")
        assert report["phase"] == "round-000" and report["unverified_tasks"] == 1
    (c.root / "round-000/evidence.json").write_text("[]")
    with pytest.raises(IntegrityError, match="Invalid rejected evidence"):
        inspect_run(c.project, c.root)


@pytest.mark.parametrize("issue", ["edit", "compile"])
def test_resume_after_experiment_and_edit_failures(campaign, issue):
    c = campaign
    c.issue = issue
    first = c.root / "round-000"
    c.stop = first / "task-1-attempt-0.json"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    assert c.calls[-1] == "experiment" and "experiment_critic" not in c.calls
    with closing(Store(c.root)) as store:
        failed = store.db.execute("SELECT * FROM live_operations WHERE kind='experiment'").fetchone()
        assert failed["status"] == "failed"
        assert store.json(failed["result_ref"])["stderr"] == "AssertionError: group totals disagree"
        deadline = store.get("live_deadline")

    c.stop = first / "edit-error-0.json"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    assert c.calls[-4:] == ["rebuttal_coder", "experiment", "experiment_critic", "draft_enhancer"]
    assert c.calls.count("peer_review") == 1 and "paper_meta" not in c.calls
    scores = c.run()
    assert [(s["score"], s["meta"]) for s in scores] == [(6, None), (8, "Accept")]
    assert c.calls.count("peer_review") == 2 and c.calls.count("paper_meta") == 1
    assert sum(role.startswith("peer_") for role in c.calls) == 40
    assert len(c.experiments) == 2 and len(c.compiles) == (3 if issue == "compile" else 2)
    assert c.dispatches == c.calls
    dispatched = c.calls.copy()
    assert c.run() == scores
    assert c.dispatches == c.calls == dispatched
    with closing(Store(c.root)) as store:
        assert store.get("live_deadline") == deadline
        assert store.db.execute("SELECT count(*) FROM live_operations").fetchone()[0] == len(dispatched)


@pytest.mark.parametrize("changed", ["published_review", "verdict", "evidence", "compiled_pdf"])
def test_resume_rejects_swapped_revision_inputs_before_new_review(campaign, changed):
    c = campaign
    c.stop = c.root / "round-001" / "manuscript.pdf"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    dispatched = c.calls.copy()
    assert dispatched.count("peer_review") == 1
    with closing(Store(c.root)) as store:
        if changed in {"published_review", "verdict"}:
            record = store.json(store.get("round-000/verdict"))
            record["review"]["summary"] = "An unrelated evaluation"
            if changed == "published_review":
                (c.root / "round-000/review.json").write_bytes(canonical(record))
            else:
                store.set("round-000/verdict", store.put_json(record))
        elif changed == "evidence":
            checkpoint = store.json(store.get("round-000/revision"))
            evidence = store.json(checkpoint["evidence"])
            evidence[0]["measured"]["results"] = [999]
            checkpoint["evidence"] = store.put_json(evidence)
            store.set("round-000/revision", store.put_json(checkpoint))
        else:
            original = store.get("compiled/" + digest(c.project.tex.encode()))
            revised = "compiled/" + digest((c.root / "round-001/manuscript.tex").read_bytes())
            assert original and store.get(revised) and store.get(revised) != original
            store.set(revised, original)
        assert not store.verify()  # The content-addressed payloads themselves remain intact.
    with pytest.raises(IntegrityError):
        c.run()
    assert c.dispatches == c.calls == dispatched
