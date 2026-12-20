"""Reconcile paper search rounds against synthetic executions and critic replies."""

from contextlib import closing

import pytest

from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError
from test_research_workflow import with_offset
from test_scientisttwo_v1 import make


@pytest.fixture(autouse=True)
def instant_transport(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)


def test_fourth_success_on_seed_skips_planned_evolution_and_checks_membership(tmp_path):
    controller, store, _ = make(tmp_path)
    scripted = controller.backend.responder

    def respond(role, inputs):
        value = scripted(role, inputs)
        if role == "critic" and inputs["evidence"]["observation"]["id"] == "search/0/0/full/0":
            value["decision"] = "Bad"
        if role == "paper_attribution":
            value.update(decision="Reject", supporting_control_ids=[])
        return value

    controller.backend.responder = respond
    with closing(store):
        assert controller.run()["outcome"] == "unsupported_contribution"
        winners = store.get("paper/successes")
        assert winners == [
            "search/0/1/full/0",
            "search/1/0/full/0",
            "search/1/1/full/0",
            "search/2/0/full/0",
        ]
        assert not store.get("request/search/2/1/implement")
        assert verify_paper(store, controller.config)[0]["full_good"] == 4

        for wrong in ("search/0/1/subset/0", "search/0/0/full/0", "search/2/1/full/0"):
            store.set("paper/successes", [wrong, *winners[1:]])
            with pytest.raises(IntegrityError, match="invalid full-set successes"):
                verify_paper(store, controller.config)
        store.set("paper/successes", winners)

        original = store.get("paper/round/2")
        plan = store.json(original)
        plan["proposals"].pop()
        store.set("paper/round/2", store.put_json(plan))
        with pytest.raises(IntegrityError, match="round schedule changed"):
            verify_paper(store, controller.config)
        store.set("paper/round/2", original)
        store.set("paper/round/3", original)
        with pytest.raises(IntegrityError, match="unexpected search round"):
            verify_paper(store, controller.config)


def test_repaired_full_success_preserves_hypothesis_until_full_critique(tmp_path):
    controller, store, _ = make(tmp_path)
    scripted = controller.backend.responder

    def respond(role, inputs):
        if role == "engineer":
            return {**with_offset(inputs["candidate"], 0.4).model_dump(),
                    "revised_hypothesis": "Reduce offset to 0.4 to lower error"}
        value = scripted(role, inputs)
        if role == "paper_rules" and inputs["result"]["id"] == "search/0/0/full/0":
            value["supported"] = False
        if role == "critic" and inputs["evidence"]["observation"]["id"] == "search/0/1/full/0":
            value["decision"] = "Engineer"
        if role == "paper_attribution":
            value.update(decision="Reject", supporting_control_ids=[])
        return value

    controller.backend.responder = respond
    with closing(store):
        assert controller.run()["outcome"] == "unsupported_contribution"
        assert store.get("paper/successes")[0] == "search/0/1/full/1"
        assert verify_paper(store, controller.config)[0]["full_good"] == 4
        ref = store.get("paper/protocol")
        protocol = store.json(ref)
        protocol.pop("full_set_handoff")
        store.set("paper/protocol", store.put_json(protocol))
        with pytest.raises(IntegrityError, match="handoff protocol differs"):
            verify_paper(store, controller.config)
        store.set("paper/protocol", ref)
        key = "search/0/1/full/0"
        trial = store.cached("live-trial/" + key, {"key": key})
        assert trial["parents"] == ["search/0/1/subset/0"]
        trial["idea"]["hypothesis"] = "Unscreened replacement"
        store.db.execute("UPDATE calls SET output_ref=? WHERE key=?",
                         (store.put_json(trial), "live-trial/" + key))
        with pytest.raises(IntegrityError, match="scaling handoff changed"):
            verify_paper(store, controller.config)
