"""Scale-up uses screened agent-editable code, never the evaluator or tuning recipe."""
from contextlib import closing

import pytest

from scientisttwo.live.models import Candidate, Observation, SourceFile
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.research.audit import _ReplayStore, _handoffs
from scientisttwo.research.stages import scaling_contract
from test_live_development import body_proposal, csv_setup, vector_body_setup
from test_prepared_command_contract import TASKS, contract_fixture
from test_scientisttwo_v1 import make


@pytest.mark.parametrize("task", TASKS)
def test_prepared_scaling_paths_never_include_fixed_code_or_hyperparameters(tmp_path, task):
    adapter, _ = contract_fixture(tmp_path, task)
    contract = adapter.context()
    paths = set(contract["scaling_paths"])
    assert paths and paths <= set(adapter.editable_paths())
    if adapter.family:
        fixed = contract["execution_contract"]["read_only_sources"]
        assert not paths.intersection(fixed)
        assert paths <= {"model.py", "transforms.py", "baselines.py", "processors.py"}
    else:
        assert paths == {"train.py"}


def test_csv_scaling_only_exposes_training_code(tmp_path):
    _, _, adapter = csv_setup(tmp_path)
    assert adapter.context()["scaling_paths"] == ["train.py"]
    assert not set(adapter.prediction_artifacts({})).intersection(adapter.context()["scaling_paths"])


def test_scaling_contract_uses_active_entrypoint_and_frozen_edit_scope(tmp_path):
    _, _, adapter = csv_setup(tmp_path)
    entry = "nested/fit_candidate.py"
    parent = Candidate(
        files=[SourceFile(path=p, content="pass") for p in (entry, "auxiliary.py")],
        command=["python", entry, "--helper", "auxiliary.py"], description="Renamed training source",
    )
    contract, allowed = scaling_contract(adapter, parent, {"editable_paths": [entry, "auxiliary.py"]})
    assert contract["scaling_paths"] == allowed == [entry]
    assert scaling_contract(adapter, parent, {"editable_paths": ["auxiliary.py"]})[1] == []


def test_prepared_scaling_uses_declared_modules_and_respects_recipe_only_adapters(tmp_path):
    adapter, _ = contract_fixture(tmp_path, "cifar10")
    adapter.recipe = adapter.recipe.model_copy(update={"editable_files": ["training_config.json"]})
    assert adapter.context()["scaling_paths"] == []
    adapter.recipe = adapter.recipe.model_copy(update={"editable_files": ["layers/custom.py", "train.py"]})
    adapter.editable_paths = lambda: ["layers/custom.py", "train.py"]
    module = tmp_path / "reference/layers/custom.py"
    module.parent.mkdir()
    module.write_text("pass\n")
    # The fixed worker remains read-only even with an inconsistent edit declaration.
    assert adapter.context()["scaling_paths"] == ["layers/custom.py"]


def test_body_only_proposals_validate_after_materialization_through_scaling(tmp_path):
    controller, store, _ = make(tmp_path / "campaign")
    with closing(store):
        adapter = controller.adapter = controller.runner.adapter = vector_body_setup(tmp_path / "vector")
        baseline = body_proposal("return features_batch")
        seed = body_proposal("return features_batch.copy()")
        scaled = "return features_batch.copy(order='C')"

        def respond(role, inputs):
            if role == "baseline_coder":
                return baseline.model_dump()
            assert role == "full_set_coder"
            assert inputs["scaling_paths"] == ["train.py"]
            entry, = inputs["parent"]["files"]
            assert entry["content"] == seed.files[0].content
            assert "unchanged timing placeholder" in entry["materialized_content"]
            return {
                "action": "ScalingPatch", "reason": "Keep the copy contiguous.",
                "change_plan": {"changed_files": ["train.py"], "reason": "Layout only"},
                "patch": {
                    "parent_source_ref": inputs["parent"]["parent_source_ref"],
                    "description": "Contiguous full-scale copy",
                    "edits": [{"path": "train.py", "before": entry["content"], "after": scaled,
                               "reason": "Control memory layout"}],
                },
            }

        controller.backend.responder = respond
        assert controller.research_baseline() == baseline

        def measured(name, proposal, phase="subset"):
            _, code_ref = controller.runner.materialize("development/" + name, proposal)
            row = store.db.execute("SELECT output_ref FROM calls WHERE key=?",
                                   ("materialization/development/" + name,)).fetchone()
            result = Observation(id=name, phase=phase, status="success", metric="process_seconds",
                value=1.0, values=[1.0], prediction_refs=["synthetic"], protocol_hash="synthetic",
                code_ref=code_ref, source_tree_ref=store.json(row[0])["source_tree_ref"])
            store.cache("development/" + name, {"candidate": proposal.model_dump(), "protocol": "synthetic"}, result)
            return result

        controller.baselines["subset"] = measured("baseline/subset", baseline)
        controller.validate_seed_implementation(seed)
        with pytest.raises(AgentOutputError, match="Implement the seed"):
            controller.validate_seed_implementation(baseline)
        trial = {"id": "search/0/0/subset/0", "candidate": seed.model_dump(),
                 "result": measured("search/0/0/subset/0", seed).model_dump(),
                 "idea": {"source_ids": ["task"]}, "decision": {"decision": "Good"}}
        child, revised, plan = controller.research_handoff("search/0/0/full-handoff", trial)
        assert revised is None and plan.changed_files == ["train.py"]
        assert child.command == seed.command and child.files[0].content == scaled
        assert adapter.materialize(child).files[0].content == adapter.materialize(seed).files[0].content.replace(
            seed.files[0].content, scaled
        )
        measured("search/0/0/full/0", child, phase="full")
        with closing(_ReplayStore(tmp_path / "replay", store)) as replay:
            handoff, = _handoffs(store, replay, adapter)
        assert handoff["status"] == "pass" and handoff["full_execution"] == "recorded"
