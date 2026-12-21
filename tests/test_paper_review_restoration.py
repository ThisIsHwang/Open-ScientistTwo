"""Exercise cumulative feedback and method transitions without live services."""

from contextlib import closing
from copy import deepcopy

import pytest

from scientisttwo.research.controller import ResearchController
from scientisttwo.research.diagnostics import DiagnosticInputs, DiagnosticRequest, run_diagnostic
from scientisttwo.research.manuscript import build_evidence_ledger
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.research.scholarpeer.workflow import cumulative_coverage
from scientisttwo.research.score_replay import reported_observations
from scientisttwo.store import Store
from test_research_diagnostics import observation
from test_scientisttwo_v1 import make


@pytest.fixture(autouse=True)
def instant_transport(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)


@pytest.mark.parametrize("figure", [False, True])
def test_diagnostic_table_and_figure_replay_only_their_source_observations(tmp_path, figure, monkeypatch):
    with closing(Store(tmp_path / "diagnostics")) as store:
        best, _ = observation(store, "best")
        other, _ = observation(store, "not-reported")
        left, left_ref = observation(store, "matched")
        right, right_ref = observation(store, "paired", (.7, .8, .9))
        diagnostic = run_diagnostic(
            store,
            DiagnosticRequest(id="paired", kind="paired_differences", metric="accuracy",
                              expected_seeds=[0, 1, 2]),
            DiagnosticInputs(observation_refs=[left_ref, right_ref], declared_kinds=["paired_differences"]),
        )
        assert diagnostic.status == "success"
        ledger = build_evidence_ledger(store, [best, other, left, right], diagnostics=[diagnostic])
        table, = [k for k, v in ledger["tables"].items() if v.get("kind") == "diagnostic"]
        if figure:
            ledger["figures"]["plot"] = {"table_id": table}
        manuscript = {
            "claims": [], "concern_responses": [],
            "table_ids": [] if figure else [table], "figure_ids": ["plot"] if figure else [],
        }
        proof = {
            "candidate_id": best.id, "ledger_ref": store.put_json(ledger),
            "manuscript_ref": store.put_json(manuscript), "observed": list(ledger["observations"]),
            "attribution": store.put_json({"measured_controls": []}),
        }
        # Isolate table dependency traversal from prose and PDF validation.
        # The end-to-end rollback test below also checks the actual writer manifest.
        proof.update(latex_ref=store.put_json("fixture"), pdf_ref=store.put_json("fixture pdf"))
        manifest = {
            "ledger_ref": proof["ledger_ref"], "manuscript_ref": proof["manuscript_ref"],
            "files": {"main.tex": {"ref": proof["latex_ref"]}},
            "writer": {"bindings_ref": store.put_json({"numeric_values": []})},
        }
        store.set("research_manuscript_bundle", store.put_json(
            {**proof, "manifest_ref": store.put_json(manifest)}
        ))
        monkeypatch.setattr(
            "scientisttwo.integrations.paperorchestra.manuscript_binding.verify_bound_manifest",
            lambda _store, _manifest: None,
        )
        assert reported_observations(store, proof) == ["best", "matched", "paired"]


def test_repeated_concern_retains_measurements_after_unfulfilled_followup(tmp_path):
    controller, store, roles = make(tmp_path, rebuttal=True)
    scripted = controller.backend.responder
    reviews = []

    def respond(role, inputs):
        reply = scripted(role, inputs)
        if role == "peer_review":
            if len(reviews) == 1:
                reply = deepcopy(reviews[0])
            reply.update(questions=[], weaknesses=[])
            reviews.append(deepcopy(reply))
        if role == "rebuttal_planner":
            if roles.count(role) == 2:
                return {"plans": [], "unaddressed_concerns": [{
                    "concern_ids": [inputs["concerns"][0]["id"]],
                    "reason": "No further repetitions are feasible.",
                }]}
            reply["plans"][0].update(execution_kind="repeat", change_plan=None)
        return reply

    controller.backend.responder = respond
    with closing(store):
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        first, last = [record["coverage"][0] for record in controller.supplementary_context()]
        assert first["status"] == "executed" and last["status"] == "unfulfilled"
        (merged,) = controller.supplementary_coverage()
        assert merged["status"] == "partial"
        assert merged["observation_ids"] == first["observation_ids"]
        assert merged["reasons"] == last["reasons"]
        # Reversing which round succeeded must not promote partial results.
        assert cumulative_coverage([last, first])[0]["status"] == "partial"
        (response,) = store.json(store.get("research_manuscript"))["concern_responses"]
        assert response["status"] == "limited"
        assert response["experiment_ids"] == ["method/0/rebuttal/0/matched/2"]
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == 3


@pytest.mark.parametrize("rollback", [False, True])
def test_meta_change_restores_only_the_retained_methods_review_state(tmp_path, monkeypatch, rollback):
    controller, store, roles = make(tmp_path, rebuttal=True)
    scripted = controller.backend.responder
    monkeypatch.setattr(controller.adapter, "diagnostic_capabilities", lambda: ["paired_differences"],
                        raising=False)

    def respond(role, inputs):
        reply = scripted(role, inputs)
        if role == "peer_review":
            reply.update(questions=[], weaknesses=[])
        if role == "rebuttal_planner":
            reply["plans"][0]["diagnostics"].append({"kind": "paired_differences", "metric": "mse"})
        if role == "paper_meta" and roles.count(role) == 1:
            reply["decision"] = "Refine"
        if rollback and role == "paper_attribution" and roles.count(role) == 2:
            reply.update(decision="Reject", supporting_control_ids=[])
        return reply

    def inspect(current):
        assert [r.score for r in current.scientific_reviews] == ([7, 8] if rollback else [8])
        assert len(current.supplementary_records) == len(current.research_diagnostics) == int(rollback)
        if rollback:
            assert current.supplementary_coverage()[0]["status"] == "executed"
            assert current.research_diagnostics[0]["request"]["id"].startswith("method/0/rebuttal/")
        return current.supplementary_context(), current.research_diagnostics, current.scientific_reviews

    controller.backend.responder = respond
    with closing(store):
        result = controller.run()
        assert result["outcome"] == "development_improvement", result
        assert (store.get("paper/result")["best"]["id"] != "meta/0") == rollback
        assert len(store.json(store.get("research_manuscript"))["concern_responses"]) == int(rollback)
        assert verify_paper(store, controller.config)[0]["verified_reviews"] == (2 if rollback else 3)
        before = deepcopy(inspect(controller))
        calls = controller.budget.summary()
        assert store.get("supplementary/method/0/rebuttal/0")
        reopened = ResearchController(
            store, controller.config, controller.adapter, controller.backend, controller.runner,
            budget=controller.budget, allow_network_literature=True,
            literature_transport=controller.literature_transport,
        )
        assert inspect(reopened) == before
        assert reopened.run() == result
        assert inspect(reopened) == before
        assert controller.budget.summary() == calls
