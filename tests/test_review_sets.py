"""Rebuttal-only splits use real grid validation, scoring, provenance and replay."""

from contextlib import closing
import json
import shutil

import pytest
from pydantic import ValidationError

from scientisttwo.benchmarks.files import file_hash
from scientisttwo.integrations.paperorchestra.writer_context import build_writer_context
from scientisttwo.live.audit import audit_live
from scientisttwo.live.benchmark_grid import require_paper_grid
from scientisttwo.live.review_sets import arm_keys, selected_set
from scientisttwo.live.supplementary import (
    Concern,
    PaperSupplementaryPlans,
    SupplementaryPlan,
    negotiate,
)
from scientisttwo.research.contracts import (
    GridReviewerTasks,
    TypedReviewerTasks,
    paper_supplementary_schema,
)
from scientisttwo.research.score_replay import matches
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_benchmark_grid import grid_config, runner_for


def fixture(tmp_path, **changes):
    cfg = grid_config(tmp_path)
    root = tmp_path / "original"
    manifest = root / "benchmark.json"
    data = json.loads(manifest.read_bytes())
    shutil.copytree(root / "left", root / "extra")
    test = root / "extra/public/test.csv"
    test.write_text(test.read_text().replace("left", "held-out"))
    cell = dict(data["cells"][0], id="extra", dataset="external", split="new")
    cell["public"] = {**cell["public"], "test.csv": file_hash(test)}
    group = dict(id="external", description="Other source", data_source="fixture", cells=[cell])
    data["review_sets"] = [{**group, **changes}]
    manifest.write_bytes(canonical(data))
    cfg.development.benchmark_grid.manifest_sha256 = file_hash(manifest)
    cfg.workflow.paper.benchmark_grid_sha256 = file_hash(manifest)
    return cfg


def test_review_data_separate_from_primary_and_replayable(tmp_path, monkeypatch):
    cfg = fixture(tmp_path)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        candidate = runner.adapter.baseline()
        catalog = runner.adapter.grid.review_catalog()
        assert set(catalog) == {"cell-left", "cell-right", "external"}
        assert "labels.csv" not in json.dumps(catalog)
        original = runner.execute("primary", candidate)
        main = store.get("prepared/full")
        assert set(store.json(main)["cells"]) == {"left", "right"}
        base = "method/0/rebuttal/0/matched/1/review-set/"
        result = runner.execute(base + "external", candidate, "rebuttal", seeds=[33])
        assert result.status == "success", result.reason
        assert runner.raw_executor.calls[-1] == ("extra", 33)
        assert result.metric_rows == [{"cell": "extra", "seed": 33, "metrics": {"accuracy": 0.5}}]
        protocol = store.json(result.protocol_ref)
        assert protocol["benchmark_grid"]["review_set"]["id"] == "external"
        assert store.get("prepared/full") == main
        assert runner.execute(base + "external", candidate, "rebuttal", seeds=[33]) == result
        assert len(runner.raw_executor.calls) == 5
        other = runner.execute(base + "cell-left", candidate, "rebuttal", seeds=[33])
        assert other.value == 1 and other.protocol_hash != result.protocol_hash
        assert runner.execute("primary", candidate) == original
        ledger = {
            "includes_final": False,
            "observations": {
                o.id: dict(
                    observation_ref=store.put_json(o),
                    phase=o.phase,
                    protocol_ref=o.protocol_ref,
                    protocol_hash=o.protocol_hash,
                    code_ref=o.code_ref,
                    source_tree_ref=o.source_tree_ref,
                )
                for o in (original, result)
            },
        }
        context = build_writer_context(store, ledger)
        assert context["protocols"][result.id]["review_set"]["id"] == "external"
        assert "review_set" not in context["protocols"][original.id]
        assert "labels.csv" not in json.dumps(context)
        replay = runner.execute(
            "paper-recheck/" + digest(canonical(result)), candidate, "rebuttal", seeds=[33]
        )
        assert matches(cfg, result, replay, protocol=protocol)
        assert not matches(cfg, result, replay, protocol=store.json(other.protocol_ref))
        audit = audit_live(store.root)
        assert audit["status"] == "pass", audit["errors"]
        with pytest.raises(IntegrityError):
            runner.execute(base + "external", candidate, "full")
        with pytest.raises(ValueError, match="Unknown"):
            runner.execute(base + "absent", candidate, "rebuttal", seeds=[33])
        (tmp_path / "original/extra/answers/labels.csv").write_text("tampered")
        assert audit_live(store.root)["status"] == "fail"


def test_planner_selection_negotiation_and_matching(tmp_path, monkeypatch):
    cfg = fixture(tmp_path)
    catalog = require_paper_grid(cfg).review_catalog()
    with closing(Store(tmp_path / "run")) as store:
        candidate = runner_for(store, cfg, monkeypatch).adapter.baseline()
        schema = paper_supplementary_schema(cfg.workflow, review_sets=catalog)
        assert schema is GridReviewerTasks
        for archived in [TypedReviewerTasks, GridReviewerTasks]:
            assert (
                paper_supplementary_schema(
                    cfg.workflow, recorded_schema=archived.model_json_schema(), review_sets=catalog
                )
                is archived
            )
        task = dict(
            id="holdout",
            concern_ids=["c"],
            purpose="test",
            seed_count=1,
            execution_kind="repeat",
            diagnostics=[dict(kind="metric", metric="accuracy")],
        )
        plan = schema.model_validate({"plans": [dict(task, review_set="external")]}).plans[0]
        params = plan.model_dump(exclude={"change_plan"})
        experiment = SupplementaryPlan(**params, candidate=candidate, changed_file=None)
        concern = Concern(id="c", review_key="review", text="evaluate transfer")

        def admit(item):
            request = PaperSupplementaryPlans(plans=[item], unaddressed_concerns=[])
            return negotiate(request, [concern], [33], ["accuracy"], review_sets=catalog).decisions[
                0
            ]

        assert admit(experiment).status == "accepted"
        assert admit(experiment.model_copy(update={"review_set": "absent"})).status == "unfulfilled"
        assert (
            admit(experiment.model_copy(update={"evaluation_split": "final"})).status
            == "unfulfilled"
        )
        for name in ["../private", "a/b", ""]:
            with pytest.raises(ValidationError):
                schema.model_validate({"plans": [dict(task, review_set=name)]})
        key = "method/0/rebuttal/1"
        pair = experiment.model_copy(
            update={"execution_kind": "paired_control", "changed_file": "train.py"}
        )
        matched, control = arm_keys(key, 2, pair)
        assert matched == arm_keys(key, 4, experiment)[0]
        assert matched != arm_keys(key, 2, pair.model_copy(update={"review_set": None}))[0]
        assert selected_set(control, "rebuttal") == selected_set(matched, "rebuttal") == "external"


def test_reserved_review_set_prefix(tmp_path):
    cfg = fixture(tmp_path, id="cell-x")
    with pytest.raises(ValueError, match="reserved"):
        require_paper_grid(cfg)


def test_planner_compiles_external_repeat_and_uses_exact_seeds(tmp_path, monkeypatch):
    from test_scientisttwo_v1 import make

    cfg = fixture(tmp_path)
    catalog = require_paper_grid(cfg).review_catalog()
    ctrl, store, _ = make(tmp_path / "planner", rebuttal=True)
    try:
        key = "method/0/rebuttal/0"
        best = {
            "candidate": {
                "command": ["python", "train.py"],
                "description": "Frozen",
                "files": [{"path": "train.py", "content": "pass"}],
            }
        }
        parent = {
            "files": best["candidate"]["files"],
            "new_files": [],
            "command": ["python", "train.py"],
            "parent_source_ref": "artifacts/" + "a" * 64 + ".json",
        }
        monkeypatch.setattr(ctrl, "parent_input", lambda _: (None, None, None, parent))
        calls = []

        def respond(role, inputs):
            calls.append(role)
            if role == "rebuttal_planner":
                assert inputs["action_contract"]["review_sets"] == catalog
                return dict(
                    plans=[
                        dict(
                            id="external-test",
                            concern_ids=["question"],
                            purpose="Transfer",
                            seed_count=1,
                            execution_kind="repeat",
                            review_set="external",
                            diagnostics=[
                                {
                                    "kind": "metric",
                                    "metric": inputs["action_contract"]["metrics"][0],
                                }
                            ],
                        )
                    ]
                )
            assert inputs["review_evaluation"] == catalog["external"]
            assert inputs["supplementary_plan"]["review_set"] == "external"
            return dict(
                action="ReuseSnapshot",
                parent_source_ref=parent["parent_source_ref"],
                command=parent["command"],
                seeds=[123],
                description="Same frozen snapshot",
            )

        ctrl.backend.responder = respond

        def plan():
            contract = {**ctrl.supplementary_contract([123]), "review_sets": catalog}
            return ctrl.research_supplementary_plans(
                key,
                best,
                dict(
                    action_contract=contract,
                    concerns=[dict(id="question", review_key=key, text="Independent transfer?")],
                ),
                [123],
                contract["metrics"],
            )

        result = plan()
        assert result.plans[0].review_set == "external"
        assert plan() == result
        assert calls == ["rebuttal_planner", "rebuttal_coder"]
    finally:
        store.close()


def test_csv_balanced_accuracy_as_declared_secondary_metric(tmp_path, monkeypatch):
    import numpy as np

    cfg = fixture(tmp_path)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, cfg, monkeypatch)
        scorer = runner.adapter.cell_adapter
        y, pred = np.array([0, 0, 0, 1]), np.array([[0], [0], [0], [0]])
        assert scorer._score("balanced_accuracy", y, pred, [0, 1]) == 0.5
        with pytest.raises(ValueError, match="every class"):
            scorer._score("balanced_accuracy", y[:3], pred[:3], [0, 1])
