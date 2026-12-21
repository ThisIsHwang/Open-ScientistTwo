"""Independent reviewers can reuse local IDs without overwriting other objections."""

from copy import deepcopy
import json

import pytest

from scientisttwo.process import ProcessResult
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.research.scholarpeer.workflow import verify_reviews
from scientisttwo.store import IntegrityError, canonical, digest
from test_scientisttwo_v1 import make


def test_peer_collisions_keep_distinct_rebuttal_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, roles = make(tmp_path, rebuttal=True)
    scripted = controller.backend.responder
    original, plans = [], []

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "peer_review":
            # Exercise collisions between reviewer-assigned IDs in isolation.
            output.update(questions=[], weaknesses=[])
            if len(original) == 1:
                output = deepcopy(original[0])
                output["concerns"][0]["text"] = "Recheck sensitivity on another seed."
            elif not original:
                output["concerns"][0]["id"] = "R1"
                output["concerns"][0]["severity"] = "blocking"
            original.append(deepcopy(output))
        if role == "rebuttal_planner":
            concern = inputs["feedback"]["scientific_review"]["concerns"][0]
            assert inputs["concerns"][0]["id"] == concern["id"]
            assert inputs["concerns"][0]["text"] == concern["text"]
            plans.append(concern)
            output["plans"][0].update(execution_kind="repeat", change_plan=None)
        return output

    controller.backend.responder = respond
    try:
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        assert controller.config.workflow.paperorchestra_max_calls is None
        assert controller.writing_calls() == 3  # outline, literature, sections
        assert controller.closing_calls() == controller.writing_calls() + 23
        assert {"writing_critic", "scientific_review", "meta"}.isdisjoint(roles)
        assert "paperorchestra_bindings" not in roles
        assert roles.count("paper_references") == roles.count("paper_alignment") == 1
        assert roles.index("paper_meta") < roles.index("paper_references")
        assert roles.count("paper_meta") == 1
        assert not store.get("writing-review-for/" + store.get("research_manuscript"))
        assert len(original) == 3 and len(plans) == 2
        assert plans[0]["id"] == "R1" and plans[1]["id"].startswith("peer.")
        assert plans[0]["text"] != plans[1]["text"]
        # An unrelated high-scoring review cannot resolve R1 by omission.
        # The diagnostic gate does not veto the paper's meta-review.
        assert not store.get("research_review_gate")["accepted"]
        coverage = controller.supplementary_coverage()
        assert [c["concern_id"] for c in coverage] == [c["id"] for c in plans]
        assert coverage[0]["observation_ids"] != coverage[1]["observation_ids"]
        assert len(store.json(store.get("research_manuscript"))["concern_responses"]) == 2
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == 3
        key = "paper/peer/method/0/review/1"
        trace = store.json(store.get(key))
        assert trace["original_review"]["concerns"][0]["id"] == "R1"
        assert trace["calls"][-1]["output_sha256"] == digest(canonical(trace["original_review"]))
        trace["review"]["concerns"][0]["id"] = "R1"
        store.set(key, store.put_json(trace))
        with pytest.raises(IntegrityError, match="does not reproduce"):
            verify_reviews(store, controller.config)
    finally:
        store.close()


@pytest.mark.parametrize("case", ["score_only", "declined", "failed_repeat", "partial_pair", "failed_variant"])
def test_rebuttal_limits_reach_enhancer_without_fictitious_results(tmp_path, monkeypatch, case):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, roles = make(tmp_path, rebuttal=True)
    scripted = controller.backend.responder
    execute = controller.runner.execute
    revisions = []
    key = "method/0/rebuttal/0"
    matched = key + "/matched/2"
    control = key + "/0/control"
    variant = key + "/0/experiment"
    failed = {"failed_repeat": matched, "partial_pair": control, "failed_variant": variant}.get(case)

    def run(identifier, *args, **kwargs):
        if identifier != failed:
            return execute(identifier, *args, **kwargs)
        original = controller.runner.raw_executor
        try:

            def fail_training(argv, timeout, **options):
                if "run" in argv:
                    return ProcessResult(1, "", "synthetic failed training", 0.1)
                return original(argv, timeout, **options)

            controller.runner.raw_executor = fail_training
            return execute(identifier, *args, **kwargs)
        finally:
            controller.runner.raw_executor = original

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "rebuttal_planner" and case == "score_only":
            assert not inputs["concerns"] and not inputs["feedback"]["concerns"]
            assert not inputs["feedback"]["scientific_review"]["weaknesses"]
            return {"plans": [], "unaddressed_concerns": []}
        if role == "peer_review" and case == "score_only":
            output.update(concerns=[], questions=[], weaknesses=[])
        if role == "rebuttal_planner":
            plan = output["plans"][0]
            if case == "declined":
                output = {
                    "plans": [],
                    "unaddressed_concerns": [
                        {"concern_ids": plan["concern_ids"], "reason": "Unsupported dataset."}
                    ],
                }
            elif case == "failed_repeat":
                plan.update(execution_kind="repeat", change_plan=None)
            elif case == "failed_variant":
                plan.update(execution_kind="reviewer_experiment", purpose="Independent perturbation")
            elif case == "partial_pair":
                output["plans"].append(
                    dict(plan, id="shared", execution_kind="repeat", change_plan=None)
                )
        if role == "paperorchestra_model" and inputs.get("paper_draft_enhancement"):
            marker = "--- FROZEN SCIENTISTTWO MANUSCRIPT REVISION REQUEST ---\n"
            if marker in inputs["prompt"]:
                payload = json.JSONDecoder().raw_decode(inputs["prompt"].split(marker)[1])[0]
                revisions.append(payload["manuscript_revision"]["feedback"])
        return output

    controller.backend.responder = respond
    monkeypatch.setattr(controller.runner, "execute", run)
    try:
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        assert roles.count("peer_review") == 2 and roles.count("paper_meta") == 1
        assert (
            revisions
            and revisions[0]["supplementary_coverage"] == controller.supplementary_coverage()
        )
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
        bundle = store.json(store.get("research_manuscript_bundle"))
        measured = set(store.json(bundle["ledger_ref"])["observations"])
        expected = {matched} if case == "partial_pair" else set()
        assert measured & {control, matched, variant} == expected
        if not failed:
            assert "rebuttal_coder" not in roles
            assert revisions[0]["supplementary_failures"] == []
        else:
            failure = revisions[0]["supplementary_failures"][0]
            assert failure["id"] == failed and failure["status"] == "execution_failed"
            assert failure["reason"] and "value" not in failure
            assert not store.get("paper/rules/" + failed)
        if case == "score_only":
            assert not controller.supplementary_coverage()
        else:
            row = controller.supplementary_coverage()[0]
            assert row["reasons"]
            assert row["status"] == ("partial" if expected else "unfulfilled")
            assert set(row["observation_ids"]) == expected
        if failed:
            record = store.json(store.get("supplementary/" + key))
            record["executions"][0]["status"] = "success"
            store.set("supplementary/" + key, store.put_json(record))
            with pytest.raises(IntegrityError, match="Supplementary status"):
                verify_reviews(store, controller.config)
    finally:
        store.close()
