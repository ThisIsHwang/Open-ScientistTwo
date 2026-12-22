"""Exercise the ScholarPeer, experiment, attribution and meta gates together, offline."""
from contextlib import closing
import json
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import workflow
from scientisttwo.revision.project import Project
from scientisttwo.revision.recovery import inspect_run
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project  # noqa: F401
from test_scientisttwo_v1 import make, transport


@pytest.fixture
def cycle(project, tmp_path, monkeypatch):
    original, handle, _ = make(tmp_path)
    job = Project.job
    monkeypatch.setattr(Project, "job", lambda self, tex: job(self, tex).model_copy(
        update={"search_provider": "vertex_google"}))
    monkeypatch.setattr(workflow, "guarded_transport", transport)
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    root = tmp_path / "existing"
    p = project.paper / "manuscript.tex"
    p.write_text(p.read_text().replace("Initial missing evidence.", "We measure error in meters."))
    project = type(project)(project.root / "project.json")
    project.config.max_calls = project.identity["config"]["max_calls"] = 160
    ctx = SimpleNamespace(root=root, calls=[], executions=[], scores=[8, 8], metas=["Refine", "Accept"],
                          gain=1, authorizations=[], project=project, stop=None)

    class Backend:
        synthetic = True

        def invoke(self, role, inputs, schema):
            ctx.calls.append(role)
            if role == "paper_meta":
                assert len(ctx.calls) > 1 and ctx.calls[-2] == "peer_review"
                payload = dict(decision=ctx.metas[ctx.calls.count(role) - 1], reason="Check the scale")
            elif role == "method_disposition":
                assert inputs["meta_review"]["decision"] == "Refine"
                payload = dict(proposal=dict(
                    incumbent="Original", hypothesis="Test normalized estimates",
                    modification="Normalize input", metric="error", metric_excerpt="error in meters",
                    direction="minimize", unit="meters", protocol="all units", n=9,
                    components=["normalization"], files=[getattr(ctx, "file", "example.py")]), limitations="Synthetic")
            elif role == "full_set_engineer":
                payload = dict(code="def evaluate(method, omit): pass", rationale="test", additional_files=[])
            elif role == "ablation_planner":
                payload = dict(removals=[dict(component="normalization", rationale="Remove scaling")])
            elif role == "ablation_critic":
                payload = dict(decision="Good", reason="Effect", supporting_control_ids=inputs["eligible_controls"])
            elif role == "result_comparison":
                payload = dict(decision="Good", reason="Fixture votes yes even on ties")
            elif role == "rebuttal_planner":
                if ctx.authorizations and ctx.authorizations[0][0].endswith("/method/comparison"):
                    promoted = inputs["previous_experiments"][0]
                    assert promoted["implementation"] in ctx.executions[0]
                    assert promoted["measured"]["results"]["revised"]["value"] == 5
                payload = dict(tasks=[dict(question="Which?", design="Test", files=["example.py"])],
                               limitations="No external data")
            elif role == "rebuttal_coder":
                payload = dict(code="# test experiment number " + str(ctx.calls.count(role)),
                               rationale="Test", additional_files=[])
            elif role == "experiment_critic":
                payload = dict(valid=True, explanation="Checked")
            elif role == "draft_enhancer":
                ctx.authorizations.append([ev["id"] for ev in inputs["evidence"]])
                changed = "/method/" in ctx.authorizations[-1][0]
                assert ("Redraft affected portions" in inputs["instruction"]) == changed
                n = ctx.calls.count(role)
                text = "We measure error in meters. " + (
                    "Measured outcomes with fixed uncertainty and test controls. " * n)
                payload = dict(edits=[dict(start_line=5, end_line=5, replacement=text)],
                               evidence_used=ctx.authorizations[-1], response_to_review="Update")
            else:
                payload = original.backend.responder(role, inputs)
                if role == "peer_review":
                    payload["score"] = ctx.scores[ctx.calls.count(role) - 1]
            return AgentResult(model=project.config.model, backend="fixture", synthetic=True,
                               payload=schema.model_validate(payload).model_dump(mode="json"),
                               usage={"input_tokens": 2})

    class Worker:
        def compile(self, tex, seconds):
            return b"%PDF-" + tex.encode()

        def experiment(self, code, seconds):
            assert code not in ctx.executions
            ctx.executions.append(code)
            if "def evaluate" in code:
                arm = "ablated" if "ablated" in code else "incumbent"
                output = dict(results={name: dict(
                    metric="error", unit="meters", n=9, diagnostics={}, units_sha256="a" * 64,
                    value=5 if name == "revised" else 5 + ctx.gain) for name in [arm, "revised"]},
                    checks={name: {"passed": True} for name in [arm, "revised"]})
            else:
                output = dict(results=[1], checks=[True])
            return dict(ok=True, output=output, source=digest(code.encode()))

    def run(upgrade=False):
        with closing(Store(root)) as store:
            return workflow.run_schedule(store, project, Backend(), Worker(), resume_with_fix=upgrade)

    publish = workflow.publish

    def interrupt(path, content):
        publish(path, content)
        if path == ctx.stop:
            ctx.stop = None
            raise KeyboardInterrupt

    monkeypatch.setattr(workflow, "publish", interrupt)
    ctx.run = run
    try:
        yield ctx
    finally:
        handle.close()


@pytest.mark.parametrize("last,outcome", [("Accept", "meta_accepted"), ("Refine", "refinement_limit")])
def test_eight_refine_runs_real_comparison_ablation_and_fresh_peer_cycle(cycle, last, outcome):
    c = cycle
    c.metas[-1] = last
    c.stop = c.root / "round-000/method-checkpoint.json"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    assert c.calls[-1] == "ablation_critic"
    assert inspect_run(c.project, c.root)["state"] == "stopped"
    assert not (c.root / "result.json").exists()
    scores = c.run()
    assert [s["method_round"] for s in scores] == [0, 1]
    assert [s["meta"] for s in scores] == c.metas
    assert [s["score"] for s in scores] == c.scores
    assert len(c.executions) == 2
    assert c.authorizations == [["round-000/method/comparison", "round-000/method/ablation"]]
    assert c.calls.count("method_disposition") == 1 and c.calls.count("peer_review") == 2
    assert inspect_run(c.project, c.root)["state"] == outcome
    assert json.loads((c.root / "result.json").read_text())["outcome"] == outcome
    before = c.calls.copy()
    assert c.run() == scores and c.calls == before


def test_method_tie_preserves_incumbent_and_cannot_become_accept(cycle):
    c = cycle
    c.gain = 0
    c.scores = [9]
    scores = c.run()
    assert [(s["score"], s["meta"]) for s in scores] == [(9, "Refine")]
    assert inspect_run(c.project, c.root)["state"] == "retained_incumbent"
    assert len(c.executions) == 1 and not c.authorizations
    assert not (c.root / "round-001").exists()
    assert c.run() == scores
    assert c.calls.count("method_disposition") == 1
    with closing(Store(c.root)) as store:
        result = store.json(store.get("revision/result"))
        result["outcome"] = "meta_accepted"
        store.set("revision/result", store.put_json(result))
        (c.root / "result.json").write_bytes(canonical(result))
    with pytest.raises(IntegrityError, match="conflicts with the meta-review"):
        inspect_run(c.project, c.root)


def test_rebuttal_after_promotion_receives_the_verified_implementation(cycle):
    c = cycle
    c.scores = [8, 6, 8]
    scores = c.run()
    assert [s["peer_round"] for s in scores] == [0, 0, 1]
    assert [s["meta"] for s in scores] == ["Refine", None, "Accept"]
    assert len(c.executions) == 3
    assert c.run() == scores


def test_two_rebuttals_exhaust_peer_budget_then_meta_and_new_cycle(cycle):
    c = cycle
    c.scores = [6, 7, 7, 8]
    scores = c.run()
    assert [s["meta"] for s in scores] == [None, None, "Refine", "Accept"]
    assert [s["peer_round"] for s in scores] == [0, 1, 2, 0]
    assert c.calls.count("rebuttal_planner") == 2 and c.calls.count("paper_meta") == 2
    assert len(c.executions) == 4 and len(c.authorizations) == 3
    assert c.run() == scores


def test_method_parent_or_result_swap_blocks_further_dispatch(cycle):
    c = cycle
    c.stop = c.root / "round-001/manuscript.tex"
    with pytest.raises(KeyboardInterrupt):
        c.run()
    before = c.calls.copy()
    with closing(Store(c.root)) as store:
        decision = store.json(store.get("round-000/method"))
        decision["evidence"][0]["measured"]["results"]["revised"]["value"] = -1
        store.set("round-000/method", store.put_json(decision))
    with pytest.raises(IntegrityError, match="Method comparison changed"):
        c.run()
    assert c.calls == before


def test_explicit_v1_upgrade_reuses_early_meta_rebuttal_and_original_deadline(cycle, monkeypatch):
    c = cycle
    c.scores = [6, 8]
    # Recreate v1's persisted prefix with a meta-review before the first rebuttal.
    with monkeypatch.context() as m:
        submit = workflow.review_submission
        def legacy(*args, **kw):
            return submit(*args, **dict(kw, historical_meta=True))
        m.setattr(workflow, "review_submission", legacy)
        c.stop = c.root / "round-001/manuscript.tex"
        with pytest.raises(KeyboardInterrupt):
            c.run()
    with closing(Store(c.root)) as store:
        prior = store.json(store.get("revision/versions")[0])
        del prior["revision/refinement.py"]
        store.set("revision/versions", [store.put_json(prior)])
        with store.db:
            store.db.execute("DELETE FROM metadata WHERE key='revision/schedule'")
        deadline = store.get("live_deadline")
        previous = store.get("round-000/verdict")
    before = c.calls.copy()
    with pytest.raises(IntegrityError, match="Source changed"):
        c.run()
    scores = c.run(upgrade=True)
    assert [s["meta"] for s in scores] == ["Refine", "Accept"]
    assert [s["meta_for_decision"] for s in scores] == [False, True]
    assert c.calls[:len(before)] == before and len(c.calls) == len(before) + 21
    assert c.calls.count("peer_review") == c.calls.count("paper_meta") == 2
    assert len(c.executions) == 1
    with closing(Store(c.root)) as store:
        assert store.get("live_deadline") == deadline
        assert store.get("round-000/verdict") == previous
        assert store.json(store.get("revision/schedule"))["prior_rebuttals"] == ["round-000"]
        assert canonical(store.json(previous)) == (c.root / "round-000/review.json").read_bytes()


def test_path_recovery_does_not_replan_or_rescore(cycle):
    from scientisttwo.revision.paths import authorize_resolution

    c = cycle
    c.file = "example.py is missing"
    c.run()
    original = (c.root / "result.json").read_bytes()
    assert inspect_run(c.project, c.root)["state"] == "retained_incumbent"
    assert not c.executions
    with closing(Store(c.root)) as store:
        authorize_resolution(store, c.project)
        with pytest.raises(IntegrityError):
            authorize_resolution(store, c.project)
    scores = c.run()
    assert len(scores) == 2 and c.calls.count("method_disposition") == 1
    assert len(c.executions) == 2
    assert inspect_run(c.project, c.root)["state"] == "meta_accepted"
    assert (c.root / "result.json").read_bytes() == original
    assert (c.root / "result-resolved.json").exists()
    before = c.calls[:]
    assert c.run() == scores and before == c.calls
    (c.root / "result.json").write_bytes(b"changed")
    with pytest.raises(IntegrityError):
        inspect_run(c.project, c.root)


@pytest.mark.parametrize("bad", ["missing.py", "other.py missing", "example.py or missing.py",
                                  "example.py", "../example.py missing"])
def test_refuse_new_or_unverified_paths(bad):
    from scientisttwo.revision.paths import resolve

    with pytest.raises(IntegrityError):
        resolve([bad], {"example.py": "hash"})
