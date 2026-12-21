"""Exercise real search transitions and offline audits with synthetic external I/O."""

from contextlib import closing

import pytest
from pydantic import ValidationError

from scientisttwo.live.benchmark_grid import require_paper_grid
from scientisttwo.live.evaluation import compare_observations
from scientisttwo.live.models import DevelopmentSpec, Observation, PaperLimitationAssessment
from scientisttwo.research.literature import SeedNoveltyAssessment
from scientisttwo.research.paper import published_comparison
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.research.policy import PaperProblem
from scientisttwo.store import IntegrityError
from test_benchmark_grid import grid_config
from test_research_workflow import with_offset
from test_scientisttwo_v1 import PROBLEM, make


@pytest.fixture(autouse=True)
def instant_transport(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)


@pytest.mark.parametrize("field", ["title", "problem", "table", "metric"])
def test_frozen_scientific_fields_must_be_nonblank(field):
    with pytest.raises(ValidationError, match="nonblank"):
        PaperProblem.model_validate({**PROBLEM.model_dump(), field: "  "})


def test_rejects_blank_findings_and_nonnumeric_novelty_scores():
    with pytest.raises(ValidationError, match="blank"):
        PaperLimitationAssessment(limitations=["  "], relevant=True, reason="Unusable")
    for invalid in (True, "5"):
        with pytest.raises(ValidationError):
            SeedNoveltyAssessment(
                score=invalid, overlap="Some", distinction="Different protocol", confidence=1,
                seed_decision="Accept", feedback="Try this",
            )


def test_same_controller_resumes_with_only_chronological_sources(tmp_path, monkeypatch):
    controller, store, roles = make(tmp_path, reject=True)
    ask = controller.ask

    def interrupt(key, *args, **kwargs):
        if key == "evolve/1":
            raise KeyboardInterrupt
        return ask(key, *args, **kwargs)

    with closing(store):
        with monkeypatch.context() as context:
            context.setattr(controller, "ask", interrupt)
            with pytest.raises(KeyboardInterrupt):
                controller.run()
        deadline = store.get("live_deadline")
        before = len(roles)
        requests = {row[0]: store.get(row[0]) for row in store.db.execute(
            "SELECT key FROM metadata WHERE key LIKE 'raw_request/%' OR key LIKE 'request/%'")}
        initial = store.json(requests["request/limitations/0"])["inputs"]["sources"]
        assert len(controller.sources) > len(initial)
        assert controller.run()["outcome"] == "no_successful_idea"
        assert roles[before] == "evolve"
        assert roles.count("baseline_coder") == 1 and roles.count("novelty_checker") == 6
        assert roles.count("evolve") == 4 and roles.count("implement") == 10
        assert all(store.get(key) == ref for key, ref in requests.items())
        assert store.get("live_deadline") == deadline
        assert verify_paper(store, controller.config)[0]["full_good"] == 0
        store.cache("live-agent/search/5/0/implement", {}, {})
        with pytest.raises(IntegrityError, match="search agent invocation"):
            verify_paper(store, controller.config)


def test_initial_agents_receive_the_frozen_target_and_handle_blank_evolution(tmp_path):
    controller, store, roles = make(tmp_path, reject=True, publication=0)
    controller.config.agent_output_retries = 1
    respond = controller.backend.responder
    problem = controller.experiment_problem()
    observed = set()
    required = {"limitations", "verify_limitations", "initial_idea", "additional_idea",
                "baseline_coder", "evolve"}

    def scripted(role, inputs):
        if role in required:
            observed.add(role)
            original, = (s.copy() for s in inputs["sources"] if s["id"] == "original-paper")
            original.pop("id")
            original["problem"] = original.pop("text")
            assert original == problem
        result = respond(role, inputs)
        if role == "evolve" and roles.count("evolve") == 1:
            result["idea"]["hypothesis"] = "   "
        return result

    controller.backend.responder = scripted
    with closing(store):
        assert controller.run()["outcome"] == "no_successful_idea"
        assert observed == required
        assert roles.count("evolve") == 5 and roles.count("implement") == 10
        assert all(t["idea"]["hypothesis"].strip() for t in controller.trials)
        assert verify_paper(store, controller.config)


def test_negative_outcome_verifies_measurements_and_baseline_phase_set(tmp_path):
    controller, store, _ = make(tmp_path, reject=True, relative_guardrail=True)
    with closing(store):
        assert controller.run()["outcome"] == "no_successful_idea"
        assert verify_paper(store, controller.config)
        baseline = store.json(store.get("paper/baseline"))
        measured = baseline["reproduced"]
        measured["subset"]["value"] += 1
        store.set("paper/baseline", store.put_json(baseline))
        with pytest.raises(IntegrityError, match="altered measured reference"):
            verify_paper(store, controller.config)
        measured.pop("full")
        store.set("paper/baseline", store.put_json(baseline))
        with pytest.raises(IntegrityError, match="baseline phases"):
            verify_paper(store, controller.config)


def test_audit_recomputes_critic_comparisons_even_without_promotion(tmp_path):
    controller, store, _ = make(tmp_path, reject=True)
    actual = controller.comparison

    def wrong_delta(result, reference):
        comparison = actual(result, reference)
        if result.id == "search/0/0/subset/0":
            comparison["delta"] += 1
        return comparison

    controller.comparison = wrong_delta
    with closing(store):
        assert controller.run()["outcome"] == "no_successful_idea"
        with pytest.raises(IntegrityError, match="critic comparison"):
            verify_paper(store, controller.config)


@pytest.mark.parametrize("boundary", ["baseline", "second_repair", "handoff"])
def test_search_cannot_spend_on_code_without_budget_for_its_evaluation(tmp_path, boundary):
    controller, store, roles = make(tmp_path, reject=True)
    # Two limitation calls, six seeds with independent assessments, then
    # baseline + rules and one screen + one repair (three calls each).
    if boundary == "handoff":
        controller.config.max_experiments = 3
    else:
        controller.config.max_calls = controller.closing_calls() + (14 if boundary == "baseline" else 22)
    respond = controller.backend.responder

    def scripted(role, inputs):
        if role == "subset_engineer":
            roles.append(role)
            offset = 0.4 if roles.count(role) == 1 else 0.3
            return {**with_offset(inputs["candidate"], offset).model_dump(),
                    "revised_hypothesis": f"Reduce the offset to {offset}."}
        response = respond(role, inputs)
        if role == "subset_critic":
            response["decision"] = (
                "Good" if boundary == "handoff" and roles.count(role) == 2 else "Engineer"
            )
        return response

    controller.backend.responder = scripted
    with closing(store):
        state = controller.run()
        assert state["outcome"] == "budget_exhausted", state
        assert roles.count("baseline_coder") == (0 if boundary == "baseline" else 1)
        assert roles.count("subset_engineer") == (0 if boundary == "baseline" else 1)
        assert "full_set_coder" not in roles
        charges = controller.budget.summary()
        assert controller.run()["outcome"] == "budget_exhausted"
        assert controller.budget.summary() == charges


@pytest.mark.parametrize("direction,better", [("minimize", -2), ("maximize", 2)])
def test_custom_primary_direction_zero_target_ties_and_missing_secondary(tmp_path, direction, better):
    controller, store, _ = make(tmp_path)
    with closing(store):
        spec = controller.config
        primary = "mean signed residual"
        spec.workflow.paper = spec.workflow.paper.model_copy(
            update={"metric": primary, "direction": direction, "reported_value": 0.0})
        spec.development = DevelopmentSpec(metric=primary, direction=direction, epsilon=0,
                                           metric_specs={"cost": {"direction": "minimize"}})
        controller.adapter.compare = lambda *_: pytest.fail("pilot override applied to paper metric")

        def observation(value, *, missing=False):
            scores = {primary: value, **({} if missing else {"cost": 5})}
            return Observation(
                id="synthetic", phase="full", status="success", code_ref="fixture",
                protocol_hash="same", prediction_refs=["fixture"], metric=primary, value=value,
                values=[value], metrics=scores, metric_values={k: [v] for k, v in scores.items()},
            )

        for value, missing, improved in [(better, False, True), (0, False, False),
                                         (-better, False, False), (better, True, False)]:
            result = observation(value, missing=missing)
            local = compare_observations(spec, result, observation(0))
            assert controller.comparison(result, observation(0)) == local
            published = published_comparison(spec, result, None, synthetic=True)
            for comparison in (local, published):
                assert comparison["valid"] is not missing
                assert comparison["improved"] is improved


def test_benchmark_aggregation_rejects_invalid_cells_before_averaging(tmp_path):
    config = grid_config(tmp_path, weighted=True)
    grid = require_paper_grid(config)
    dev = DevelopmentSpec(metric="error", direction="minimize",
                          metric_specs={"coverage": {"direction": "maximize"}})
    first = {"error": 0, "coverage": 1}
    second = {"error": 1, "coverage": 0}
    assert grid.combine("full", dev, [first, second]) == {"error": .75, "coverage": .25}
    for invalid in ({"error": 1}, {**second, "extra": 0}, {**second, "coverage": False},
                    {**second, "error": None}, {**second, "error": 10 ** 400}):
        with pytest.raises(ValueError):
            grid.combine("full", dev, [first, invalid])
