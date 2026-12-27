"""Paper mode uses the exact reviewed draft, full review and approved experiments."""

import json

import pytest
from pydantic import ValidationError

from scientisttwo.live.models import Candidate
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.live.parent_audit import audit_parent_edits
from scientisttwo.live.supplementary import PaperSupplementaryPlans, SupplementaryNegotiation
from scientisttwo.research.contracts import PaperSupplementaryDesigns, ReviewerTasks, SupplementaryDesigns
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.research.score_replay import reported_observations
from scientisttwo.store import IntegrityError
from test_scientisttwo_v1 import make


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, roles = make(tmp_path, rebuttal=True)
    try:
        yield controller, store, roles
    finally:
        store.close()


def test_billed_planner_replays_original_schema_and_inputs_without_redispatch(campaign, monkeypatch):
    controller, store, _ = campaign
    key = "method/0/rebuttal/0"
    best = {"candidate": {"command": ["python", "train.py"], "description": "Fixture",
                          "files": [{"path": "train.py", "content": "pass"}]}}
    parent = {"files": best["candidate"]["files"], "new_files": []}
    monkeypatch.setattr(controller, "parent_input", lambda _: (None, None, None, parent))
    calls = []

    def respond(role, inputs):
        calls.append(role)
        assert "metric_diagnostic_example" not in inputs["action_contract"]
        assert "concern_coverage" not in inputs["action_contract"]
        assert "Omit detail and parameters" not in inputs["instruction"]
        return {"plans": [], "unaddressed_concerns": []}

    def request(seeds):
        contract = controller.supplementary_contract(seeds)
        inputs = {"concerns": [], "action_contract": contract}
        return controller.research_supplementary_plans(key, best, inputs, seeds, contract["metrics"])

    controller.backend.responder = respond
    with monkeypatch.context() as patch:
        patch.setattr("scientisttwo.research.contracts.paper_supplementary_schema",
                      lambda *args, **kwargs: ReviewerTasks)
        original = request([11])
    raw = store.get("raw_request/" + key + "/plans")
    assert store.json(raw)["schema"] == ReviewerTasks.model_json_schema()
    assert request([11]) == original
    with pytest.raises(IntegrityError, match="raw request changed"):
        request([12])
    assert calls == ["rebuttal_planner"]


def test_full_feedback_multifile_execution_and_draft_enhancer(campaign):
    controller, store, _ = campaign
    scripted = controller.backend.responder
    planner, writer, screens = [], [], []

    def respond(role, inputs):
        if role == "rebuttal_planner":
            planner.append(inputs)
            output = scripted(role, inputs)
            output["plans"][0]["change_plan"]["changed_files"].append("train.py")
            return output
        if role == "rebuttal_coder":
            # One synthetic feature control changes both training and prediction.
            edits = []
            for file in inputs["parent"]["files"]:
                before = file["content"]
                after = before.replace("rcond=None", "rcond=0.001").replace(
                    "values, np.ones", "values * 0.5, np.ones"
                )
                edits.append(dict(path=file["path"], before=before, after=after, reason="Scale"))
            return dict(
                parent_source_ref=inputs["parent"]["parent_source_ref"],
                edits=edits,
                description="Synthetic multi-file control",
            )
        if role == "paperorchestra_model":
            writer.append(inputs)
        if role == "paper_rules" and inputs["purpose"] == "rebuttal":
            screens.append(inputs["result"]["id"])
        return scripted(role, inputs)

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert len(planner) == 1
    assert planner[0]["action_contract"]["editable_existing_files"] == ["custom.py", "train.py"]
    assert planner[0]["action_contract"]["metric_diagnostic_example"] == {
        "kind": "metric", "metric": "mse"
    }
    assert "Omit detail and parameters for metrics" in planner[0]["instruction"]
    assert "intersection must be empty" in planner[0]["action_contract"]["concern_coverage"]
    peer_ref = store.get("paper/peer/method/0/review/0")
    verdict = store.json(peer_ref)["review"]
    assert verdict["questions"] == ["More tests?"]
    assert planner[0]["feedback"]["scientific_review"] == verdict
    assert planner[0]["feedback"]["scholarpeer_ref"] == peer_ref
    assert screens == ["method/0/rebuttal/0/matched/2", "method/0/rebuttal/0/0/control"]

    edits = []
    for inputs in writer:
        role = inputs["upstream_role"]
        enhanced = inputs["scripted_previous_latex"] is not None and role in {
            "content_refinement",
            "format_revision",
        }
        assert inputs.get("paper_draft_enhancement", False) is enhanced
        if enhanced and role == "content_refinement" and "peer_rebuttal" in inputs["prompt"]:
            payload = inputs["prompt"].split(
                "--- FROZEN SCIENTISTTWO MANUSCRIPT REVISION REQUEST ---\n"
            )[1]
            revision = json.JSONDecoder().raw_decode(payload)[0]["manuscript_revision"]
            feedback = revision["feedback"]
            assert feedback["scientific_review"] == verdict
            assert feedback["scholarpeer_ref"] == peer_ref
            assert feedback["supplementary_coverage"][0]["observation_ids"] == screens
            bundle = store.json(store.json(peer_ref)["bundle_ref"])
            assert revision["previous_draft"]["manuscript_ref"] == bundle["manuscript_ref"]
            edits.append(role)
    assert edits and any(i["upstream_role"] == "peer_review" for i in writer)
    key = "method/0/rebuttal/0"
    plans = PaperSupplementaryPlans.model_validate(
        store.json(store.get("research-supplementary-plan/" + key))
    )
    record = store.json(store.get("supplementary/" + key))
    decision = SupplementaryNegotiation.model_validate(record["negotiation"]).decisions[0]
    assert decision.status == "accepted" and decision.plan == plans.plans[0]
    assert decision.plan.changed_files == ["custom.py", "train.py"]
    assert any(
        set(item["changed_paths"]) == {"custom.py", "train.py"}
        for item in audit_parent_edits(store, controller.adapter)
    )
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2

    # An extra undeclared edit or missing declared edit must fail before execution.
    original = Candidate.model_validate(store.get("live_best")["candidate"])
    partial = decision.plan.candidate.model_copy(deep=True)
    for source in partial.files:
        if source.path == "train.py":
            source.content = next(f.content for f in original.files if f.path == source.path)
    with pytest.raises(AgentOutputError, match="declared existing"):
        controller.validate_control(
            original, decision.plan.model_copy(update={"candidate": partial}), allow_repeat=True
        )


@pytest.mark.parametrize("arm,supported", [("matched/2", False), ("0/control", False), ("0/control", True)])
def test_rebuttal_rule_violation_excludes_pair_and_preserves_review(campaign, arm, supported):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    target = "method/0/rebuttal/0/" + arm
    verdict = dict(supported=supported, reason="Synthetic specification violation",
                   corrections=["Restore the frozen data split."] if supported else [])

    def reject(role, inputs):
        if role == "paper_rules" and inputs["result"]["id"] == target:
            return verdict
        return scripted(role, inputs)

    controller.backend.responder = reject
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert store.json(store.get("paper/rules/" + target))["decision"] == verdict
    assert roles.count("peer_review") == 2 and store.get("paper/result")
    for row in controller.supplementary_coverage():
        assert not row["observation_ids"] and row["status"] == "unfulfilled"
        assert any(target in reason for reason in row["reasons"])
    ledger = store.json(store.json(store.get("research_manuscript_bundle"))["ledger_ref"])
    assert not any(oid.startswith("method/0/rebuttal/0/") for oid in ledger["observations"])
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2


@pytest.mark.parametrize("arm", ["matched/2", "0/control"])
def test_review_questions_and_weaknesses_can_authorize_independent_work(campaign, arm):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    key = "method/0/rebuttal/0"
    rejected = key + "/" + arm
    seeds = 1 if arm == "matched/2" else 2
    retained = f"{key}/matched/{seeds}"
    question = "Can you run a paired component removal?"
    weakness = "Missing a fresh-seed repetition."
    editorial = "Could the motivation be clearer?"
    ids, revisions, screened = {}, [], []

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "peer_review" and output["score"] < 8:
            output.update(concerns=[], questions=[question, editorial],
                          weaknesses=[weakness, question])
        if role == "rebuttal_planner":
            assert not inputs["feedback"]["scientific_review"]["concerns"]
            ids.update({item["text"]: item["id"] for item in inputs["concerns"]})
            assert set(ids) == {question, editorial, weakness}
            assert ids[question].startswith("_question_") and ids[weakness].startswith("_weakness_")
            assert set(inputs["reference_contract"]["concern_ids"]) == set(ids.values())
            paired = dict(output["plans"][0], concern_ids=[ids[question]])
            repeat = dict(paired, id="fresh", execution_kind="repeat", change_plan=None,
                          concern_ids=[ids[weakness]], seed_count=seeds)
            output.update(plans=[paired, repeat], unaddressed_concerns=[
                {"concern_ids": [ids[editorial]], "reason": "Textual clarification only."}
            ])
        if role == "paper_rules" and inputs["purpose"] == "rebuttal":
            screened.append(inputs["result"]["id"])
            if inputs["result"]["id"] == rejected:
                output.update(supported=False, reason="Synthetic violation.")
        if role == "paperorchestra_model" and inputs.get("paper_draft_enhancement"):
            marker = "--- FROZEN SCIENTISTTWO MANUSCRIPT REVISION REQUEST ---\n"
            if marker in inputs["prompt"]:
                payload = json.JSONDecoder().raw_decode(inputs["prompt"].split(marker)[1])[0]
                revisions.append(payload["manuscript_revision"]["feedback"])
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("peer_review") == 2 and roles.count("rebuttal_coder") == 2
    assert screened.count(retained) == screened.count(rejected) == 1
    if arm == "matched/2":
        assert key + "/0/control" not in screened
    coverage = {v["concern_id"]: v for v in controller.supplementary_coverage()}
    assert coverage[ids[question]]["status"] == "unfulfilled"
    assert coverage[ids[question]]["observation_ids"] == []
    assert coverage[ids[weakness]]["observation_ids"] == [retained]
    assert coverage[ids[weakness]]["status"] == "executed"
    assert coverage[ids[editorial]]["reasons"] == ["Textual clarification only."]
    assert coverage[ids[editorial]]["status"] == "unfulfilled"
    failure, = revisions[0]["supplementary_failures"]
    assert failure["id"] == rejected and failure["status"] == "specification_rejected"
    assert set(failure) == {"id", "status", "reason"}
    ledger = store.json(store.json(store.get("research_manuscript_bundle"))["ledger_ref"])
    assert {oid for oid in ledger["observations"] if oid.startswith(key + "/")} == {retained}
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
    record = store.json(store.get("supplementary/" + key))
    assert record["screen_rejections"] == {rejected: store.get("paper/rules/" + rejected)}
    assert not record["executions"][0]["completed_diagnostics"]
    del record["screen_rejections"]
    store.set("supplementary/" + key, store.put_json(record))
    with pytest.raises(IntegrityError, match="specification exclusions"):
        verify_paper(store, controller.config)


def test_rebuttal_rejects_misbound_peer_feedback(campaign, monkeypatch):
    controller, store, roles = campaign
    original = controller.review_draft

    def corrupt(*args, **kwargs):
        review = original(*args, **kwargs)
        report = store.json(store.get("paper/current_peer"))
        report["review"]["questions"] = ["Substituted after reviewer approval"]
        ref = store.put_json(report)
        store.set("paper/current_peer", ref)
        store.set("paper/peer/" + report["key"], ref)
        return review

    monkeypatch.setattr(controller, "review_draft", corrupt)
    with pytest.raises(IntegrityError, match="ScholarPeer rebuttal feedback"):
        controller.run()
    assert "rebuttal_planner" not in roles


def test_multifile_scope_is_paper_only_and_never_allowed_for_repeats():
    plan = dict(
        id="paired1",
        purpose="One matched component",
        concern_ids=["Q1"],
        execution_kind="paired_control",
        seed_count=1,
        diagnostics=[{"kind": "metric", "metric": "mse"}],
        change_plan=dict(changed_files=["custom.py", "train.py"], reason="Feature scaling"),
    )
    assert PaperSupplementaryDesigns(plans=[plan]).plans[0].change_plan.changed_files == [
        "custom.py",
        "train.py",
    ]
    with pytest.raises(ValidationError, match="one declared component file"):
        SupplementaryDesigns(plans=[plan])
    with pytest.raises(ValidationError, match="reuse the frozen method"):
        PaperSupplementaryDesigns(plans=[dict(plan, execution_kind="repeat")])


def test_exhausted_controls_do_not_block_independent_tasks(campaign):
    controller, store, _ = campaign
    controller.config.agent_output_retries = 1
    scripted = controller.backend.responder
    key = "method/0/rebuttal/0"
    ids = ["paired", "multifile", "repeat", "retained"]
    attempts = []

    def respond(role, inputs):
        if role == "rebuttal_coder":
            name = inputs["supplementary_plan"]["id"]
            attempts.append(name)
            if name in ("paired", "multifile"):
                return dict(
                    parent_source_ref=inputs["parent"]["parent_source_ref"],
                    edits=[dict(path=path, before="missing anchor", after="replacement",
                                reason="Synthetic control")
                           for path in inputs["change_plan"]["changed_files"]],
                    description="Invalid edit",
                )
        output = scripted(role, inputs)
        if role == "peer_review" and output["score"] < 8:
            output.update(questions=[f"Check {name}." for name in ids], concerns=[], weaknesses=[])
        if role == "rebuttal_planner":
            template = output["plans"][0]
            plans = [dict(template, id=name, concern_ids=[item["id"]])
                     for name, item in zip(ids, inputs["concerns"], strict=True)]
            plans[1]["change_plan"] = dict(template["change_plan"],
                                           changed_files=["custom.py", "train.py"])
            for plan in plans[2:]:
                plan.update(execution_kind="repeat", change_plan=None)
            output.update(plans=plans, unaddressed_concerns=[])
        if role == "rebuttal_coder" and inputs["supplementary_plan"]["id"] == "repeat":
            output["seeds"] = [999]
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert attempts == ["paired", "paired", "multifile", "multifile", "repeat", "repeat", "retained"]
    record = store.json(store.get("supplementary/" + key))
    decisions = record["negotiation"]["decisions"]
    for i, row in enumerate(decisions[:3]):
        assert row["status"] == "unfulfilled" and row["required_evaluations"] == 0
        assert row["plan"]["coding_failure_ref"] == store.get(
            f"agent-output/{key}/{i}/code/output-correction/1")
        assert record["coverage"][i]["observation_ids"] == []
    retained, = record["executions"]
    assert retained["plan_id"] == "retained" and retained["observation_ids"] == [key + "/matched/2"]
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
    # A final rejection alone cannot authorize skipping a task.
    store.set(f"agent-output/{key}/2/code", store.get(f"agent-output/{key}/0/code"))
    with pytest.raises(IntegrityError, match="Rebuttal rejection"):
        verify_paper(store, controller.config)


def test_uncommitted_coding_error_still_blocks_the_batch(campaign, monkeypatch):
    controller, store, _ = campaign
    implement = controller.implement_change

    def reject(key, role, *args, **kwargs):
        if role == "rebuttal_coder":
            raise AgentOutputError("No committed response")
        return implement(key, role, *args, **kwargs)

    monkeypatch.setattr(controller, "implement_change", reject)
    assert controller.run()["outcome"] == "invalid_agent_output"
    assert not store.get("supplementary/method/0/rebuttal/0")


@pytest.mark.parametrize("mode", ["success", "coding_failure", "screen_rejection", "protected"])
def test_independent_reviewer_experiment_has_its_own_checked_measurement(campaign, mode):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    key = "method/0/rebuttal/0"
    identifier = key + "/0/experiment"
    question = "How stable are predictions under an independent offset perturbation?"
    screens = []

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "peer_review" and inputs and output["score"] < 8:
            output.update(questions=[question], weaknesses=[], concerns=[])
        if role == "rebuttal_planner":
            assert "reviewer_experiment" in inputs["action_contract"]["execution_kinds"]
            plan = output["plans"][0]
            plan.update(execution_kind="reviewer_experiment", purpose=question,
                        evaluation_split="final" if mode == "protected" else "development")
            plan["change_plan"]["reason"] = "Vary the fitted offset for the sensitivity check"
        if role == "rebuttal_coder":
            assert inputs["reviewer_requests"][0]["text"] == question
            assert inputs["supplementary_plan"]["execution_kind"] == "reviewer_experiment"
            edit, = output["edits"]
            edit["after"] = edit["after"].replace("OFFSET = 0.9", "OFFSET = 0.64")
            if mode == "coding_failure":
                edit["before"] = "anchor absent from supplied source"
        if role == "paper_rules" and inputs["purpose"] == "rebuttal":
            screens.append(inputs["result"]["id"])
            if mode == "screen_rejection":
                output.update(supported=False, reason="Synthetic rule violation.")
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("peer_review") == 2
    record = store.json(store.get("supplementary/" + key))
    coverage, = record["coverage"]
    assert not store.get("request/" + key + "/matched/2/rules")
    assert screens == ([identifier] if mode in {"success", "screen_rejection"} else [])
    if mode == "coding_failure":
        assert roles.count("rebuttal_coder") == controller.config.agent_output_retries + 1
        assert record["negotiation"]["decisions"][0]["plan"]["coding_failure_ref"]
        assert not record["executions"]
    if mode == "protected":
        assert "rebuttal_coder" not in roles and not record["executions"]
    if mode == "success":
        run, = record["executions"]
        assert run["observation_ids"] == [identifier] and run["status"] == "success"
        assert run["seeds"] == store.get("supplementary-seeds/" + key)[:2]
        assert coverage["status"] == "executed" and coverage["observation_ids"] == [identifier]
        block = store.json(store.get(f"research-admission/{key}/execution"))
        assert block["required_experiments"] == 1
    else:
        assert coverage["status"] == "unfulfilled" and not coverage["observation_ids"]
    integrity = store.json(store.get("paper/current_integrity"))
    assert (identifier in reported_observations(store, integrity)) is (mode == "success")
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
    if mode == "success":
        matrix = store.json(store.get("research-supplementary-plan/" + key))
        matrix["plans"][0]["candidate"] = store.get("live_best")["candidate"]
        record["negotiation"]["decisions"][0]["plan"]["candidate"] = matrix["plans"][0]["candidate"]
        store.set("supplementary/" + key, store.put_json(record))
        store.set("research-supplementary-plan/" + key, store.put_json(matrix))
        with pytest.raises(IntegrityError, match="different implementation"):
            verify_paper(store, controller.config)


def test_second_rebuttal_preserves_both_rounds_for_a_recurring_concern(campaign):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    reviews, questions = [], []

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "peer_review":
            if len(reviews) == 1:
                output = {**reviews[0], "questions": ["Repeat again on fresh seeds?"]}
            reviews.append(output)
        if role == "rebuttal_planner":
            questions.append(inputs["feedback"]["scientific_review"]["questions"])
            output["plans"][0].update(execution_kind="repeat", change_plan=None)
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert questions == [["More tests?"], ["Repeat again on fresh seeds?"]]
    assert roles.count("peer_review") == 3 and roles.count("rebuttal_coder") == 2
    for index in range(2):
        key = f"method/0/rebuttal/{index}"
        request = store.json(store.get(f"request/{key}/0/code"))
        assert request["role"] == "rebuttal_coder"
        decision = store.json(store.get("supplementary/" + key))["negotiation"]["decisions"][0]
        assert request["inputs"]["accepted_seeds"] == decision["accepted_seeds"]
        assert request["inputs"]["parent"]["command"] == decision["plan"]["candidate"]["command"]
    meta = store.json(store.get("request/method/0/meta"))["inputs"]
    assert meta["scholarpeer_ref"] == store.get("paper/peer/method/0/review/2")
    assert meta["review"] == store.json(meta["scholarpeer_ref"])["review"]
    history = controller.supplementary_context()
    assert len(history) == 2
    first, second = (entry["coverage"][0] for entry in history)
    assert first["concern_id"] == second["concern_id"]
    assert first["observation_ids"] != second["observation_ids"]
    for row in (first, second):
        assert store.get("paper/rules/" + row["observation_ids"][0])
    responses = store.json(store.get("research_manuscript"))["concern_responses"]
    assert len(responses) == 4  # one typed ID, two distinct questions and a recurring weakness
    assert responses[0]["experiment_ids"] == first["observation_ids"] + second["observation_ids"]
    assert history[0]["coverage"][1]["concern_id"] != history[1]["coverage"][1]["concern_id"]
    assert history[0]["coverage"][2]["concern_id"] == history[1]["coverage"][2]["concern_id"]
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 3


@pytest.mark.parametrize("supported", [False, True])
def test_integrity_repair_preserves_reviewer_questions_and_rebuttal_evidence(campaign, supported):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    repairs = []

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "paper_alignment" and roles.count(role) == 1:
            output.update(supported=supported, corrections=["Clarify how the control was run."])
        if role == "paperorchestra_model" and inputs.get("paper_draft_enhancement"):
            marker = "--- FROZEN SCIENTISTTWO MANUSCRIPT REVISION REQUEST ---\n"
            if marker in inputs["prompt"]:
                payload = json.JSONDecoder().raw_decode(inputs["prompt"].split(marker)[1])[0]
                revision = payload.get("manuscript_revision", {})
                if revision.get("kind") == "integrity_correction":
                    repairs.append(revision["feedback"])
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert repairs
    for feedback in repairs:
        # The final editor sees the already reviewed TeX and the corrections.
        # The review transcript remains attached to its original manuscript.
        assert store.get("paper/peer/method/0/review/0")
        assert store.json(store.get("supplementary/method/0/rebuttal/0"))["coverage"][0]["observation_ids"]
        assert feedback["alignment"]["supported"] is supported
        assert feedback["alignment"]["corrections"] == ["Clarify how the control was run."]
    assert roles.count("peer_review") == 2 and roles.count("rebuttal_coder") == 1
    assert roles.count("paper_alignment") == 2
    assert roles.index("paper_alignment") > roles.index("paper_meta")
    proof = store.json(store.get("paper/current_integrity"))
    assert proof["reviewed_bundle_ref"] == store.json(store.get("paper/current_peer"))["bundle_ref"]
    assert proof["bundle_ref"] == store.get("research_final_bundle")
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
    proof = store.json(store.get("paper/current_integrity"))
    assert proof["alignment"]["supported"] and not proof["alignment"]["corrections"]
    proof["alignment"]["corrections"] = ["The correction remains unresolved."]
    store.set("paper/current_integrity", store.put_json(proof))
    with pytest.raises(IntegrityError, match="alignment or mechanical"):
        verify_paper(store, controller.config)


def test_unresolved_final_alignment_retains_review_but_cannot_certify_result(campaign):
    controller, store, roles = campaign
    scripted = controller.backend.responder

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "paper_alignment":
            output.update(supported=True, corrections=["Remove the unimplemented method step."])
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["status"] == "blocked" and state["outcome"] == "paper_evidence_incomplete"
    assert roles.count("paper_alignment") == 4
    assert roles.count("paper_references") == 4
    assert roles.index("peer_summary") < roles.index("paper_meta") < roles.index("paper_alignment")
    assert store.get("paper/current_submission") and not store.get("paper/result")
    assert not store.get("paper/current_integrity") and not store.get("live_frozen")


def test_rebuttal_repeat_rejects_a_changed_command(campaign):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    failures = []

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "rebuttal_planner":
            output["plans"][0].update(execution_kind="repeat", change_plan=None)
        if role == "rebuttal_coder":
            output["command"] = ["python", "other.py"]
        if role == "paperorchestra_model" and inputs.get("paper_draft_enhancement"):
            marker = "--- FROZEN SCIENTISTTWO MANUSCRIPT REVISION REQUEST ---\n"
            payload, _ = json.JSONDecoder().raw_decode(inputs["prompt"].split(marker, 1)[1])
            failures.extend(payload["manuscript_revision"]["feedback"]["supplementary_failures"])
        return output

    controller.backend.responder = respond
    state = controller.run()
    # A changed command cannot execute, even when the only task is rejected.
    # Preserve its failure for the enhancer and the next review.
    key = "method/0/rebuttal/0"
    assert state["outcome"] == "development_improvement", state
    assert roles.count("rebuttal_coder") == controller.config.agent_output_retries + 1
    assert roles.count("peer_review") == 2
    record = store.json(store.get("supplementary/" + key))
    decision, = record["negotiation"]["decisions"]
    assert decision["status"] == "unfulfilled" and decision["required_evaluations"] == 0
    assert decision["plan"]["coding_failure_ref"]
    failure, = failures
    assert failure["id"] == decision["plan"]["id"] and failure["status"] == "coding_failed"
    assert "command" in failure["reason"]
    assert not record["executions"] and not any(c["observation_ids"] for c in record["coverage"])
    assert not any(row["kind"] == "experiment" and key in row["key"]
                   for row in controller.budget.summary())
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2


def test_final_edits_resume_from_last_audited_bundle_and_replay_every_step(campaign):
    from scientisttwo.research.paper import FINAL_STAGES, integrity_stages
    from scientisttwo.live.models import Draft

    controller, store, roles = campaign
    scripted = controller.backend.responder
    draft = controller.draft

    class Interruption(BaseException):
        pass

    def interrupt(key, *args, **kwargs):
        if key == FINAL_STAGES[2]:
            raise Interruption()
        return draft(key, *args, **kwargs)

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "paper_alignment" and roles.count(role) <= 3:
            output.update(supported=False, corrections=[f"Check claim {roles.count(role)}."])
        return output

    controller.backend.responder = respond
    controller.draft = interrupt
    with pytest.raises(Interruption):
        controller.run()
    assert integrity_stages(store) == list(FINAL_STAGES[:2])
    controller.draft = draft
    reviewed = store.json(store.get("paper/current_submission"))["bundle_ref"]
    latest = Draft.model_validate(store.json(store.get("live_draft")))
    controller.paper_final_review(controller.best, controller.downstream_evidence, latest)
    assert roles.count("paper_alignment") == roles.count("paper_references") == 4
    assert roles.count("paper_meta") == roles.count("rebuttal_coder") == 1
    assert integrity_stages(store) == list(FINAL_STAGES)
    from scientisttwo.research.scholarpeer.workflow import _verify_final_handoff
    _verify_final_handoff(store, "method/0/review/1", reviewed)
    store.set("paper/integrity/" + FINAL_STAGES[1], store.get("paper/integrity/" + FINAL_STAGES[0]))
    with pytest.raises(IntegrityError):
        _verify_final_handoff(store, "method/0/review/1", reviewed)


def test_invalid_derivation_is_returned_to_reviewer_before_writer(campaign):
    controller, store, roles = campaign
    scripted = controller.backend.responder
    controller.config.agent_output_retries = 3

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "paper_alignment":
            if roles.count(role) == 1:
                output["other_numbers"][0]["kind"] = "derived"
            else:
                assert "output_correction" in inputs
        return output

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    assert roles.count("paper_alignment") == 2 and roles.count("paper_references") == 1
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2


def test_alignment_receives_verifiable_writer_receipts_and_history(campaign):
    from scientisttwo.research.audit import _agent
    from scientisttwo.research.alignment_evidence import verify_alignment_evidence
    from scientisttwo.research.paper import FINAL_REVIEW
    from scientisttwo.store import canonical, digest

    controller, store, roles = campaign
    assert controller.run()["outcome"] == "development_improvement"
    proof = store.json(store.get("paper/current_integrity"))
    ledger = store.json(proof["ledger_ref"])
    request, _ = _agent(store, FINAL_REVIEW + "/alignment")
    sent = request["inputs"]
    assert sent["evidence_inventory"]["ledger_sha256"] == digest(canonical(ledger))
    assert sent["research_history"] == ledger["research_history"]["entries"]
    context = sent["method_protocol_context"]
    assert context == store.json(ledger["entries"]["method:writer_context"]["evidence_ref"])
    assert not context["includes_final"]
    assert context["execution_and_source"]["observations"]
    verify_alignment_evidence(store, ledger, sent, required=True)
    for key in ("evidence_inventory", "research_history", "method_protocol_context", "evidence_scope"):
        altered = dict(sent)
        del altered[key]
        with pytest.raises(IntegrityError, match="frozen Writer context"):
            verify_alignment_evidence(store, ledger, altered, required=True)
    assert roles.count("paper_alignment") == 1


def test_post_ablation_recovery_runs_meta_then_final_audit_once(campaign, monkeypatch):
    controller, store, roles = campaign
    snapshots = []

    class Boundary(BaseException):
        pass

    def checkpoint(prefix, best, evidence):
        snapshots.append((prefix, best, evidence))
        raise Boundary

    with monkeypatch.context() as patch:
        patch.setattr(controller, "write_review_pipeline", checkpoint)
        with pytest.raises(Boundary):
            controller.run()
    prefix, best, evidence = snapshots[0]
    before = tuple(e.id for e in evidence)
    with pytest.raises(IntegrityError):
        controller.resume_paper_from_evidence(prefix, dict(best, id="other"), evidence)
    state = controller.resume_paper_from_evidence(prefix, best, evidence)
    assert state["status"] == "complete"
    assert tuple(e.id for e in evidence) == before
    assert roles.index("paper_meta") < roles.index("paper_alignment")
    result = store.get("paper/result")
    assert result["bundle_ref"] == store.get("research_final_bundle")
    assert result["integrity_ref"] == store.get("paper/current_integrity")
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
    with pytest.raises(IntegrityError):
        controller.resume_paper_from_evidence(prefix, best, evidence)
    assert roles.count("paper_meta") == 1
