"""§3.5 lets the planner derive task count from the review."""

from contextlib import closing
from types import SimpleNamespace

from scientisttwo.live.supplementary import PaperSupplementaryPlans, SupplementaryPlans
from scientisttwo.research.contracts import SupplementaryDesigns, paper_supplementary_schema
from scientisttwo.research.paper_audit import verify_paper
from test_scientisttwo_v1 import make


def test_pilot_and_legacy_manifests_keep_their_three_task_rebuttal_schema():
    legacy = paper_supplementary_schema(SimpleNamespace(version=1))
    current = paper_supplementary_schema(SimpleNamespace(version=2))
    for schema in (SupplementaryDesigns, SupplementaryPlans, legacy):
        assert schema.model_json_schema()["properties"]["plans"]["maxItems"] == 3
    for schema in (current, PaperSupplementaryPlans):
        fields = schema.model_json_schema()["properties"]
        assert "maxItems" not in fields["plans"]
        assert "maxItems" not in fields["unaddressed_concerns"]


def test_four_tasks_and_all_editorial_dispositions_reach_the_revision(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    controller, store, roles = make(tmp_path, rebuttal=True)
    scripted = controller.backend.responder
    checks = []
    offsets = {"control1": "0.55", "control2": "0.65", "control3": "0.75", "control4": "0.85"}
    requests = [f"Compare offset {value} on fresh seeds." for value in offsets.values()]
    editorial = [f"Clarify notation for variable {i}." for i in range(129)]

    def respond(role, inputs):
        output = scripted(role, inputs)
        if role == "peer_review" and output["score"] < 8:
            output.update(questions=requests + editorial, concerns=[], weaknesses=[])
        if role == "rebuttal_planner":
            assert "one-file" not in inputs["instruction"]
            assert "Choose the number of tasks" in inputs["instruction"]
            ids = {item["text"]: item["id"] for item in inputs["concerns"]}
            template = output["plans"][0]
            output.update(
                plans=[
                    dict(template, id=plan, purpose=text, concern_ids=[ids[text]])
                    for plan, text in zip(offsets, requests, strict=True)
                ],
                unaddressed_concerns=[
                    {"concern_ids": [ids[text]], "reason": "Clarification only."}
                    for text in editorial
                ],
            )
        if role == "rebuttal_coder":
            plan = inputs["supplementary_plan"]["id"]
            edit, = output["edits"]
            assert "OFFSET = 0.9" in edit["after"]
            edit["after"] = edit["after"].replace("OFFSET = 0.9", "OFFSET = " + offsets[plan])
        if role == "paper_rules" and inputs["purpose"] == "rebuttal":
            checks.append(inputs["result"]["id"])
        return output

    controller.backend.responder = respond
    with closing(store):
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        assert roles.count("rebuttal_coder") == len(offsets)
        key = "method/0/rebuttal/0"
        assert checks == [key + "/matched/2", *(f"{key}/{i}/control" for i in range(4))]
        block = store.json(store.get(f"research-admission/{key}/execution"))
        assert block["required_model_calls"] == block["required_experiments"] == len(checks)
        record = store.json(store.get("supplementary/" + key))
        assert [row["plan_id"] for row in record["executions"]] == list(offsets)
        assert len(record["negotiation"]["unaddressed_concerns"]) == len(editorial)
        assert [row["status"] for row in record["coverage"]] == (
            ["executed"] * len(requests) + ["unfulfilled"] * len(editorial)
        )
        responses = store.json(store.get("research_manuscript"))["concern_responses"]
        assert {row["concern_id"] for row in responses} == {
            row["concern_id"] for row in record["coverage"]
        }
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == 2
