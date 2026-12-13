"""Synthetic paper-flow tests using actual controller, writer, storage and fake external I/O."""

import json
import re

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from scientisttwo.live.models import LiveSpec
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.paper_audit import HeldOutReview, collect, summarize, verify_paper
from scientisttwo.research.policy import benchmark_titles
from scientisttwo.store import IntegrityError
from scientisttwo.research.literature import HTTPResponse
from scientisttwo.research.manuscript import _bib_key
from scientisttwo.research.policy import PAPER_PROFILE, PaperProblem, profile_updates
from test_paperorchestra_pdf import IMAGE
from test_paperorchestra_research_workflow import WorkflowContainerTransport, cli_creation
from test_research_workflow import campaign


PROBLEM = PaperProblem(
    title="Controlled feature experiments",
    url="https://arxiv.org/abs/2301.01234",
    problem="Recover the original held-out offset task and improve prediction.",
    table="Synthetic Table 1",
    metric="mse",
    direction="minimize",
    reported_value=1.0,
)

IDS = ["2301.01234", "2302.01235", "2303.01236"]
FEED = (
    '<feed xmlns="http://www.w3.org/2005/Atom">'
    + "".join(
        f"<entry><id>http://arxiv.org/abs/{v}v1</id><title>Example {v}</title>"
        f"<summary>Verified fixture text {v}</summary></entry>"
        for v in IDS
    )
    + "</feed>"
).encode()


def transport(url, **kwargs):
    if "google.serper.dev" in url:
        return HTTPResponse(
            200,
            json.dumps({"organic": [{"link": "https://arxiv.org/abs/" + v} for v in IDS]}).encode(),
        )
    assert url.startswith("https://export.arxiv.org/")
    return HTTPResponse(200, FEED)


def make(tmp_path, *, reject=False, reject_controls=False, rebuttal=False, publication=1.0):
    original, store, runner, agents, scientific = campaign(
        tmp_path, reject=reject, reject_controls=reject_controls, rebuttal=rebuttal
    )
    values = original.config.model_dump()
    changes = profile_updates(
        PAPER_PROFILE, problem=PROBLEM.model_copy(update={"reported_value": publication})
    )
    workflow = changes.pop("workflow").model_dump()
    workflow.update(
        writer_backend="paperorchestra", compiler_image=IMAGE, paperorchestra_max_calls=12
    )
    values.update(
        **changes,
        workflow=workflow,
        token_stop_threshold=8_000_000,
        max_calls=500,
        max_experiments=120,
    )
    config = LiveSpec.model_validate(values)
    runner.config = runner.budget.config = config
    runner.raw_executor = WorkflowContainerTransport(scientific)
    fallback = agents.responder
    roles = []

    def scripted(role, inputs):
        roles.append(role)
        if role == "evolve":
            return {
                "idea": {
                    "title": f"Evolution {roles.count(role)}",
                    "hypothesis": "Reduce offset",
                    "novelty_score": 0,
                    "novelty_scope": "fixture",
                    "source_ids": ["task"],
                },
                "change_plan": {"changed_files": ["custom.py"], "reason": "Synthetic test"},
            }
        if role in ("paper_query", "peer_expand", "peer_scout"):
            return {"query": "synthetic offset tests"}
        if role == "novelty_checker":
            assert len(inputs["literature"]["sources"]) == 2
            return {**fallback(role, inputs), "status": "verified_scope"}
        if role in ("paper_rules", "paper_alignment"):
            return {"supported": True, "reason": "Synthetic check", "corrections": []}
        if role == "control_reviewer" and not reject_controls:
            return {
                "decision": "Accept",
                "reason": "Matched synthetic offset control",
                "confounds": [],
            }
        if role == "paper_attribution":
            return {
                "decision": "Good",
                "reason": "Synthetic matched loss",
                "supporting_control_ids": list(inputs["eligible_controls"]),
            }
        if role == "peer_summary":
            return {
                "claims": ["synthetic observation"],
                "experiments": "fixture",
                "method": "offset",
                "subdomain_query": "synthetic offset tests",
            }
        if role == "peer_questions":
            return dict.fromkeys(
                ("novelty", "validity", "comparisons", "reproducibility"), "Evidence?"
            )
        if role in ("peer_literature", "peer_history", "peer_baselines", "peer_answers"):
            return {"analysis": "Synthetic analysis", "source_ids": [inputs["papers"][0]["id"]]}
        if role == "selection_review":
            best = min(inputs["candidates"], key=lambda t: t["result"]["value"])
            return {"selected_id": best["id"], "reason": "Lowest MSE", "limitations": []}
        if role == "paper_meta":
            return {"decision": "Accept", "reason": "Scripted verdict"}
        if role == "paper_tables":
            return {
                "metric": "mse",
                "baseline": 1.0,
                "proposed": store.get("live_best")["result"]["value"],
                "table_evidence": inputs["latex"].split("longtable}")[1],
            }
        if role == "paperorchestra_model":
            value = fallback(role, inputs)
            value["output"] = re.sub(
                r"\\nocite\{[^}]+\}",
                lambda m: r"\cite{" + _bib_key("arxiv:" + IDS[0]) + "}",
                value["output"],
            )
            return value
        return fallback(role, inputs)

    agents.responder = scripted
    instance = ResearchController(
        store,
        config,
        original.adapter,
        agents,
        runner,
        budget=runner.budget,
        allow_network_literature=True,
        literature_transport=transport,
    )
    return instance, store, roles


def test_cli_and_immutable_protocol(tmp_path, monkeypatch):
    app, args, output, _ = cli_creation(tmp_path, monkeypatch)
    problem = tmp_path / "problem.json"
    problem.write_text(PROBLEM.model_dump_json())
    result = CliRunner().invoke(
        app,
        args
        + [
            "--paper-problem",
            str(problem),
            "--compiler-image",
            IMAGE,
            "--token-stop-threshold",
            "9000000",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    cfg = LiveSpec.model_validate_json(output.read_text())
    assert cfg.provider.kind == "codex" and cfg.provider.reasoning_effort == "max"
    assert cfg.workflow.profile == PAPER_PROFILE and cfg.workflow.seed_ideas == 6
    assert cfg.workflow.require_pdf and cfg.workflow.writer_backend == "paperorchestra"
    for name, value in [("search_rounds", 3), ("review_rounds", 0), ("mode", "smoke")]:
        with pytest.raises(ValidationError):
            LiveSpec.model_validate({**cfg.model_dump(), name: value})


def test_all_bad_stops_after_initial_and_four_evolutions(tmp_path):
    c, store, roles = make(tmp_path, reject=True)
    try:
        state = c.run()
        assert state["outcome"] == "no_successful_idea", state
        assert roles.count("evolve") == 4 and roles.count("implement") == 10
        assert store.get("paper/successes") == []
        assert verify_paper(store, c.config)[0]["full_good"] == 0
        assert len(store.json(store.get("paper/round/4"))["previous_trials"]) == 8
        assert not store.get("live_frozen") and not store.get("research_manuscript")
        assert not {"paperorchestra_model", "paper_meta", "scientific_review"} & set(roles)
        before = len(roles)
        assert c.run() == state and len(roles) == before
    finally:
        store.close()


def test_published_value_blocks_reproduced_only_gain(tmp_path):
    c, store, roles = make(tmp_path, publication=0.01)
    try:
        state = c.run()
        assert state["outcome"] == "no_successful_idea", state
        assert roles.count("full_set_coder") == 10
        assert not store.get("research_manuscript")
    finally:
        store.close()


def test_no_executed_control_cannot_establish_contribution(tmp_path):
    c, store, roles = make(tmp_path, reject_controls=True)
    try:
        state = c.run()
        assert state["outcome"] == "unsupported_contribution", state
        assert len(store.get("paper/successes")) == 4
        assert "paperorchestra_model" not in roles
    finally:
        store.close()


def test_scientisttwo_end_to_end(tmp_path):
    c, store, roles = make(tmp_path, rebuttal=True)
    try:
        state = c.run()
        assert state["outcome"] == "development_improvement", state
        assert roles.count("peer_summary") == 2 and roles.count("peer_answers") == 8
        assert roles.count("paper_tables") == 10 and roles.count("rebuttal_planner") == 1
        assert roles.count("paper_meta") == 1 and "meta" not in roles
        assert store.json(store.get("paper/table_summary"))["gain_percent"] == 93.75
        proof = store.json(store.get("paper/current_integrity"))
        assert len(proof["reexecuted"]) >= 5
        assert proof["citations"]["cited_count"] == 1 and proof["alignment"]["supported"]
        assert store.get("live_final") and not store.verify()
        assert verify_paper(store, c.config)[0]["gain_percent"] == 93.75
        from scientisttwo.research.audit import _literature, _ReplayStore, _selection

        replay = _ReplayStore(tmp_path / "audit", store)
        try:
            assert _literature(store, replay)
            assert _selection(store, c.config, c.adapter)
        finally:
            replay.close()
        before = len(roles)
        assert c.run() == state and len(roles) == before
    finally:
        store.close()


def test_registry_coverage_and_heldout_separation():
    rows = [{"input_id": k, "outcome": "no_successful_idea"} for k in benchmark_titles()]
    assert len(rows) == 107
    result = summarize(rows[:2])
    assert result["success_percent"] is None and len(result["missing"]) == 105
    rows[0].update(
        outcome="development_improvement", gain_percent=12.0, internal_score=8, pdf_sha256="a" * 64
    )
    held = HeldOutReview(
        benchmark_id=rows[0]["input_id"],
        pdf_sha256="a" * 64,
        score=6.5,
        accepted=True,
        reviewer="Stanford Agentic Reviewer",
    )
    result = summarize(rows, [held])
    assert result["success_percent"] == pytest.approx(100 / 107)
    assert result["successful_only"]["mean_gain_percent"] == 12
    assert result["held_out"]["average"] == 6.5
    with pytest.raises(ValueError, match="unbound"):
        summarize(rows, [held.model_copy(update={"pdf_sha256": "f" * 64})])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + [rows[1]])
    with pytest.raises(ValidationError):
        PaperProblem.model_validate({**PROBLEM.model_dump(), "benchmark_id": "iclr26-05"})


def test_paper_requires_verified_search_and_rejects_fake_benchmark(tmp_path):
    c, store, roles = make(tmp_path)
    try:
        c.allow_network_literature = False
        assert c.run()["outcome"] == "paper_evidence_incomplete"
        assert not roles
        with pytest.raises((ValueError, IntegrityError)):
            collect(store.root)
    finally:
        store.close()


def test_interrupt_at_round_boundary_does_not_repeat_work(tmp_path, monkeypatch):
    c, store, roles = make(tmp_path, reject=True)
    original = c.ask

    def interrupt(key, *args, **kwargs):
        if key == "evolve/3":
            raise KeyboardInterrupt
        return original(key, *args, **kwargs)

    try:
        monkeypatch.setattr(c, "ask", interrupt)
        with pytest.raises(KeyboardInterrupt):
            c.run()
        assert store.get("live_state")["status"] == "interrupted"
        before = len(roles)
        deadline = store.get("live_deadline")
        resume = ResearchController(
            store,
            c.config,
            c.adapter,
            c.backend,
            c.runner,
            budget=c.budget,
            allow_network_literature=True,
            literature_transport=transport,
        )
        state = resume.run()
        assert state["outcome"] == "no_successful_idea", state
        assert roles[before] == "evolve"
        assert roles.count("evolve") == 4 and roles.count("implement") == 10
        assert store.get("live_deadline") == deadline
    finally:
        store.close()


def test_substantive_revision_repeats_ablation_and_review(tmp_path):
    c, store, roles = make(tmp_path)
    previous = c.backend.responder

    def revise(role, inputs):
        result = previous(role, inputs)
        if role == "paper_meta" and roles.count("paper_meta") == 1:
            result["decision"] = "Refine"
        if role == "implement" and "parent" in inputs and "paper_meta" in roles:
            edit = result["edits"][0]
            edit["after"] = edit["after"].replace("OFFSET = 0.25", "OFFSET = 0.125")
        return result

    c.backend.responder = revise
    try:
        state = c.run()
        assert state["outcome"] == "development_improvement", state
        assert roles.count("paper_meta") == roles.count("ablation_planner") == 2
        assert roles.count("peer_summary") == 2
        assert store.get("live_frozen")["best"]["id"] == "meta/0"
        assert verify_paper(store, c.config)[0]["gain_percent"] == 98.4375
    finally:
        store.close()
