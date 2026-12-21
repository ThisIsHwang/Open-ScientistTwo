"""Synthetic paper-flow tests using actual controller, writer, storage and fake external I/O."""

import hashlib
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
    review_cutoff="2026-09-17",
)

IDS = ["2301.01234", "2302.01235", "2303.01236"]
FEED = (
    '<feed xmlns="http://www.w3.org/2005/Atom">'
    + "".join(
        f"<entry><id>http://arxiv.org/abs/{v}v1</id><title>Example {v}</title>"
        "<published>2023-04-10T00:00:00Z</published>"
        f"<summary>Verified fixture text {v}</summary></entry>"
        for v in IDS
    )
    + "</feed>"
).encode()


@pytest.fixture(autouse=True)
def instant_synthetic_transport(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)


def transport(url, **kwargs):
    if (
        any(domain in url for domain in ("google.serper.dev", "aiplatform.googleapis.com"))
        and "&page=" in url
        and "synthetic+offset+tests" not in url
    ):
        prefix = hashlib.sha256(url.encode()).hexdigest()[:16]
        return HTTPResponse(
            200,
            json.dumps(
                {
                    "organic": [
                        {
                            "title": f"Original synthetic study {prefix} {i}",
                            "link": f"https://proceedings.neurips.cc/paper_files/paper/2024/hash/{prefix}{i}-Abstract.html",
                            "snippet": f"Abstract and results for fixture {i}.",
                        }
                        for i in range(10)
                    ]
                }
            ).encode(),
        )
    if any(domain in url for domain in ("google.serper.dev", "aiplatform.googleapis.com")):
        return HTTPResponse(
            200,
            json.dumps({"organic": [{"link": "https://arxiv.org/abs/" + v} for v in IDS]}).encode(),
        )
    assert url.startswith("https://export.arxiv.org/")
    return HTTPResponse(200, FEED)


def fixture_alignment(inputs):
    """Identify measured cells in the synthetic writer's declared table format."""
    from scientisttwo.research.score_claims import occurrences

    latex = inputs["authoritative_manuscript"]["latex"]
    best = inputs["implementation"]["trial_id"]
    claims, misc = [], []
    for i, span in enumerate(occurrences(latex)):
        prefix = latex[latex.rfind("\n", 0, span["start"]) + 1:span["start"]]
        subject, field = None, "aggregate"
        if prefix.startswith("Selected full measurement &"):
            subject = best
        elif prefix.startswith("Reproduced subset baseline &"):
            subject = "baseline/subset"
        elif prefix.startswith("Reproduced full baseline &"):
            subject = "baseline/full"
        elif row := re.match(r"\\nolinkurl\{([^}]+)\} & mse & (.*)$", prefix):
            if not row[2]:
                subject = row[1]
            elif row[2].endswith(": "):
                subject, field = row[1], "seed:" + str(row[2].count(": ") - 1)
        if subject:
            claims.append(dict(observation_id=subject, metric="mse", field=field, percent=False, positions=[i]))
        elif prefix.startswith("Published target &"):
            misc.append(dict(positions=[i], observation_ids=[], kind="external", reason="Published comparison"))
        else:
            misc.append(dict(positions=[i], observation_ids=[], kind="identifier", reason="Trial or seed ID"))
    return dict(score_claims=claims, other_numbers=misc)


def make(
    tmp_path,
    *,
    reject=False,
    reject_controls=False,
    rebuttal=False,
    publication=1.0,
    provider="vertex_google",
    relative_guardrail=False,
):
    original, store, runner, agents, scientific = campaign(
        tmp_path, reject=reject, reject_controls=reject_controls, rebuttal=rebuttal
    )
    values = original.config.model_dump()
    changes = profile_updates(
        PAPER_PROFILE,
        problem=PROBLEM.model_copy(
            update={"reported_value": publication, "search_provider": provider}
        ),
    )
    workflow = changes.pop("workflow").model_dump()
    workflow.update(
        writer_backend="paperorchestra", compiler_image=IMAGE
    )
    values.update(
        **changes,
        workflow=workflow,
        token_stop_threshold=8_000_000,
        max_calls=500,
        max_experiments=120,
    )
    if relative_guardrail:
        values["development"]["metric_specs"] = {"mse": {"direction": "minimize", "max_degradation": 0.0}}
    config = LiveSpec.model_validate(values)
    runner.config = runner.budget.config = config
    runner.raw_executor = WorkflowContainerTransport(scientific)
    fallback = agents.responder
    roles = []

    def scripted(role, inputs):
        roles.append(role)
        if role in {"subset_critic", "full_set_critic"}:
            return fallback("critic", inputs)
        if role in ("initial_idea", "additional_idea"):
            seed = fallback(role, inputs)
            seed["hypothesis"] = f"Synthetic offset mechanism {inputs['index']}"
            seed.update(novelty_score=None, novelty_scope="not_assessed",
                        public_query="synthetic offset tests")
            return seed
        if role == "full_set_engineer":
            source = next(item["content"] for item in inputs["parent"]["files"] if item["path"] == "custom.py")
            offset = "0.125" if "meta" in inputs["feedback"] else "0.25"
            return {
                "idea": {
                    "title": "Revised offset",
                    "hypothesis": f"An offset of {offset} reduces synthetic prediction error",
                    "novelty_score": None,
                    "novelty_scope": "not_assessed",
                    "source_ids": ["task"],
                    "evidence_ids": [inputs["incumbent"]["id"]],
                },
                "change_plan": {"changed_files": ["custom.py"], "reason": "Reduce offset"},
                "patch": {
                    "parent_source_ref": inputs["parent"]["parent_source_ref"],
                    "description": "Reduce synthetic offset",
                    "edits": [{"path": "custom.py", "before": source,
                               "after": re.sub(r"OFFSET = [^\n]+", f"OFFSET = {offset}", source),
                               "reason": "Address the critique"}],
                },
            }
        if role == "result_comparison":
            return {"decision": "Good", "reason": "Fixture comparison"}
        if role == "full_set_coder":
            value = fallback(role, inputs)
            idea = value.get("idea") or value.get("revised_idea")
            if idea:
                idea.update(novelty_score=None, novelty_scope="not_assessed")
            return value
        if role == "evolve":
            return {
                "idea": {
                    "title": f"Evolution {roles.count(role)}",
                    "hypothesis": ("Reduce offset" if roles.count(role) == 1
                                   else f"Test alternative offset {roles.count(role)}"),
                    "novelty_score": None,
                    "novelty_scope": "not_assessed",
                    "source_ids": ["task"],
                },
                "change_plan": {"changed_files": ["custom.py"], "reason": "Synthetic test"},
            }
        if role == "novelty_checker":
            assert len(inputs["literature"]["sources"]) == 2
            result = {**fallback(role, inputs), "status": "verified_scope"}
            if "other_seeds" in inputs:
                result.update(score=5, seed_decision="Accept", feedback="Synthetic distinct seed")
            return result
        if role == "ablation_planner":
            # This fixture models a clean, matched offset removal. The generic
            # fixture deliberately returns a confounded design for other tests.
            result = fallback(role, inputs)
            for plan in result["plans"]:
                plan["known_confounds"] = []
                plan["design_review"] = {
                    "decision": "Reject" if reject_controls else "Accept",
                    "reason": "Synthetic design check",
                    "confounds": [],
                }
            return result
        if role == "paper_references":
            return {"supported": True, "reason": "Synthetic search check", "corrections": [],
                    "checked_keys": inputs["cited_keys"]}
        if role in ("paper_rules", "paper_alignment"):
            result = {"supported": True, "reason": "Synthetic check", "corrections": []}
            if role == "paper_alignment":
                result.update(fixture_alignment(inputs))
            if "ablation" in inputs:
                if reject_controls:
                    result.update(supported=False, reason="Synthetic task violation")
                result["control_review"] = {
                    "decision": "Accept",
                    "reason": "Matched synthetic offset control",
                    "confounds": [],
                }
            return result
        if role == "paper_attribution":
            return {
                "decision": "Good",
                "reason": "Synthetic matched loss",
                "supporting_control_ids": list(inputs["eligible_controls"]),
            }
        if role.startswith("peer_"):
            assert inputs["published_prompt"]["section"].startswith("G.")
            found = inputs.get("search_results", [])
            if role == "peer_summary":
                return {
                    "summary": "A synthetic review.",
                    "claims": ["offset", "scale"],
                    "queries": [f"offset topic {i}" for i in range(5)],
                    "baseline_queries": ["offset benchmark"],
                }
            if role in ("peer_literature", "peer_expand"):
                result = {
                    "references": [
                        {
                            "source_id": r["id"],
                            "title": r["title"],
                            "venue_year": r["venue"] + " " + r["published"][:4],
                            "authors": "Synthetic",
                            "is_foundational": True,
                            "is_sota_candidate": False,
                            "is_dataset_paper": False,
                            "is_survey_paper": False,
                            "core_method": "offset",
                            "datasets_and_performance": "Synthetic",
                            "known_limitations": "unknown",
                        }
                        for r in found[: 30 if role == "peer_literature" else 1]
                    ],
                    "next_queries": ["offset gap " + str(roles.count("peer_expand") % 3)],
                }
                if role == "peer_literature":
                    result["domain_analysis"] = {
                        "broad_domain": "ML",
                        "specific_subfield": "offset",
                        "primary_datasets_commonly_used": ["suite"],
                        "standard_metrics_used": ["mse"],
                    }
                return result
            if role == "peer_historian":
                return {"narrative": "History, open problems and significance."}
            if role == "peer_scout":
                return {"missing_baselines": [], "missing_datasets": []}
            if role == "peer_novelty_questions":
                return {
                    "questions": [
                        {
                            "claim": text,
                            "question": f"Is {text} new?",
                            "query": f"related work {text}",
                        }
                        for text in ["offset", "scale"]
                    ]
                }
            if role == "peer_other_questions":
                return {"questions": [f"How valid is check {i}?" for i in range(8)]}
            if role == "peer_novelty_answer":
                return {
                    "answer": "Some overlap.",
                    "novelty": "medium",
                    "significance": "low",
                    "no_significant_prior_art": False,
                    "supporting_papers": [
                        {"source_id": r["id"], "key_findings": "offset"} for r in found[:2]
                    ],
                }
            if role == "peer_other_answer":
                assert "search_results" not in inputs
                return {"answer": "Synthetic manuscript check"}
            if role == "peer_review":
                assert "ledger" not in inputs and "scientific_history" not in inputs
                raw = fallback(
                    "scientific_review", {"supplementary_coverage": roles.count(role) > 1}
                )
                return {
                    **{k: raw[k] for k in ("summary", "score", "score_scale", "concerns")},
                    "strengths": ["reproducible"],
                    "weaknesses": ["synthetic"],
                    "questions": ["More tests?"],
                    "limitations_and_ethics": "Fixture only.",
                }
            raise AssertionError(role)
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
            "60000000",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    cfg = LiveSpec.model_validate_json(output.read_text())
    assert cfg.token_stop_threshold == 60_000_000
    assert cfg.provider.kind == "codex" and cfg.provider.reasoning_effort == "max"
    assert cfg.workflow.profile == PAPER_PROFILE and cfg.workflow.seed_ideas == 6
    assert cfg.workflow.paperorchestra_literature == "hybrid"
    assert cfg.workflow.require_pdf and cfg.workflow.writer_backend == "paperorchestra"
    for name, value in [("search_rounds", 3), ("review_rounds", 0), ("mode", "smoke"),
                        ("token_stop_threshold", 60_000_001)]:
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
        assert not {
            "paperorchestra_model",
            "paper_meta",
            "scientific_review",
            "peer_summary",
        } & set(roles)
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


def test_no_compliant_control_cannot_establish_contribution(tmp_path):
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
        attempt = next(store.root.glob("paperorchestra/*/attempt-0001"))
        report = json.loads((attempt / "runtime-report.json").read_bytes())
        assert report["stages"][:3] == [
            "official_outline_agent", "official_hybrid_literature_agent", "official_section_writing_agent"
        ]
        assert report["completed_calls"] == 23
        assert report["literature"]["cited"] == report["literature"]["registry"]
        calls = [json.loads(p.read_bytes()) for p in sorted((attempt / "model_calls").glob("*.json"))]
        assert [c["role"] for c in calls[:3]] == ["outline", "literature_review", "section_writing"]
        assert "Verified fixture text" in calls[1]["prompt"]
        assert "Scripted introduction" in calls[2]["prompt"]
        assert "Scripted related work" in calls[2]["prompt"]
        assert "No independently verified abstract" not in calls[2]["prompt"]
        assert "Introduction here." not in calls[2]["prompt"]
        assert roles.count("peer_summary") == roles.count("peer_review") == 2
        assert roles.count("peer_novelty_answer") == 4 and roles.count("peer_other_answer") == 16
        assert roles.count("peer_expand") == 6
        transcript = store.json(store.get("paper/current_peer"))
        assert len(transcript["calls"]) == 20 and len(transcript["qa"]) == 10
        assert transcript["initial_references"] == 30 and transcript["expanded_references"] == 33
        assert roles.count("paper_tables") == 0 and roles.count("rebuttal_planner") == 1
        assert roles.count("paper_meta") == 1 and "meta" not in roles
        assert store.get("paper/table_summary") is None
        assert not store.get("live_frozen") and not store.get("live_final")
        assert not store.get("paper/score_replay") and "paperorchestra_bindings" not in roles
        assert roles.index("paper_meta") < roles.index("paper_references") < roles.index("paper_alignment")
        assert not store.db.execute("select 1 from live_operations where key like 'final/%'").fetchone()
        assert verify_paper(store, c.config)[0]["posthoc_score_verification"] == "not_run"
        from scientisttwo.research.posthoc import verify_scores
        calls = list(roles)
        verify_scores(c)
        assert roles == calls
        replay = store.json(store.get("paper/score_replay"))
        assert replay["integrity_ref"] == store.get("paper/current_integrity")
        assert store.get("paper/result")["best"]["id"] in replay["checks"]
        assert len(replay["checks"]) == store.db.execute(
            "SELECT count(*) FROM live_operations WHERE key LIKE 'experiment/paper-recheck/%'"
        ).fetchone()[0]
        proof = store.json(store.get("paper/current_integrity"))
        assert len(proof["observed"]) >= 5
        assert proof["citations"]["cited_count"] == 1 and proof["alignment"]["supported"]
        assert not store.get("live_final") and not store.verify()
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
        transcript["qa"][0]["answer"] = "Replaced after grading"
        altered = store.put_json(transcript)
        store.set("paper/current_peer", altered)
        store.set("paper/peer/" + transcript["key"], altered)
        with pytest.raises(IntegrityError, match="ScholarPeer evidence"):
            verify_paper(store, c.config)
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
    rows[0]["gain_percent"] = None
    zero = summarize(rows)
    assert (zero["successes"], zero["failures"]) == (1, 106)
    assert zero["successful_only"]["mean_gain_percent"] is None
    assert zero["successful_only"]["mean_internal_score"] == 8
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


@pytest.mark.parametrize("rejection", [None, "guardrails", "comparison", "rules", "attribution"])
def test_substantive_revision_repeats_ablation_and_review(tmp_path, rejection):
    c, store, roles = make(tmp_path, relative_guardrail=True)
    compare = c.comparison

    def check_original(result, reference):
        outcome = compare(result, reference)
        if (rejection == "guardrails" and result.id == "meta/0"
                and reference.id == c.baselines["full"].id):
            outcome.update(valid=False, improved=False)
        return outcome

    c.comparison = check_original
    previous = c.backend.responder

    def revise(role, inputs):
        result = previous(role, inputs)
        if role == "paper_meta" and roles.count("paper_meta") == 1:
            result["decision"] = "Refine"
        if role == "full_set_engineer":
            assert inputs["feedback"]["meta"]["reason"] == "Scripted verdict"
            assert inputs["feedback"]["evidence"]
        if role == "result_comparison" and rejection == "comparison":
            assert inputs["comparison"]["improved"]
            result.update(decision="Bad", reason="Methodology objection")
        if role == "paper_rules" and rejection == "rules" and inputs["result"]["id"] == "meta/0":
            result.update(supported=False, reason="Invalid method")
        if role == "paper_attribution" and roles.count(role) == 2 and rejection == "attribution":
            result.update(decision="Reject", supporting_control_ids=[])
        return result

    c.backend.responder = revise
    try:
        state = c.run()
        assert state["outcome"] == "development_improvement", state
        assert roles.count("full_set_engineer") == 1
        assert roles.count("result_comparison") == (0 if rejection == "rules" else 1)
        assert "refine" not in roles and not store.get("request/meta/0/implement")
        if rejection == "guardrails":
            # The injected failure above disagrees with the raw measurements.
            # The controller keeps the incumbent and replay must detect the drift.
            assert store.get("paper/result")["best"]["id"] != "meta/0"
            assert roles.count("ablation_planner") == roles.count("paper_meta") == 1
            with pytest.raises(IntegrityError, match="comparison differs from measured results"):
                verify_paper(store, c.config)
            return
        report = verify_paper(store, c.config)[0]
        assert report["full_set_refinements"] == 1
        if rejection:
            assert store.get("paper/result")["best"]["id"] != "meta/0"
            assert roles.count("ablation_planner") == (2 if rejection == "attribution" else 1)
            assert roles.count("peer_summary") == 1
            assert report["gain_percent"] == 93.75
            return
        assert roles.count("paper_meta") == roles.count("ablation_planner") == 2
        assert roles.count("peer_summary") == 2
        assert store.get("paper/result")["best"]["id"] == "meta/0"
        assert report["gain_percent"] == 98.4375
    finally:
        store.close()
