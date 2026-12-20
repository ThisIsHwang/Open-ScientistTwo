"""ScientistTwo search diagnostics, alignment inputs and reviewed submission identity."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scientisttwo.live.context import input_characters, present_inputs
from scientisttwo.research.controller import ResearchController
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError
from test_scientisttwo_v1 import make, transport


@pytest.mark.parametrize("role", ["evolve", "selection_review"])
@pytest.mark.parametrize("trials,seeds,limit", [(48, 2, 200000), (5, 7, 24000), (4, 1, 4000)])
def test_search_keeps_initial_and_terminal_diagnostics(role, trials, seeds, limit):
    source = {"diagnostics": [
        {"id": trial, "execution_logs": [
            f"WARNING {trial}:{seed}\n" + "progress\n" * 110 + f"DONE {trial}:{seed}"
            for seed in range(seeds)]} for trial in range(trials)]}
    shown, changes = present_inputs(role, source, history_code_chars=1000, log_tail_chars=4000,
                                    archive_candidate=None, history_prompt_limit=limit)
    assert input_characters(shown) <= limit
    if input_characters(source) <= limit:
        assert shown == source and not changes
    else:
        assert len(changes) == trials * seeds
    for trial, row in enumerate(shown["diagnostics"]):
        for seed, log in enumerate(row["execution_logs"]):
            assert log.startswith(f"WARNING {trial}:{seed}") and log.endswith(f"DONE {trial}:{seed}")
            assert "..." not in source["diagnostics"][trial]["execution_logs"][seed]


@pytest.fixture(autouse=True)
def instant_transport(monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)


@pytest.mark.parametrize("field", ["implementation", "historical_measurements", "evidence"])
def test_alignment_rejects_substitution_before_approval(tmp_path, field):
    controller, store, _ = make(tmp_path)
    ask = controller.ask

    def substitute(key, role, inputs, *args, **options):
        if role == "paper_alignment":
            inputs = deepcopy(inputs)
            if field == "implementation":
                inputs[field]["files"] = [{"path": "unrelated.py", "content": "pass"}]
            else:
                inputs[field].clear()
        return ask(key, role, inputs, *args, **options)

    controller.ask = substitute
    with closing(store), pytest.raises(IntegrityError, match="Alignment request differs"):
        try:
            controller.run()
        finally:
            assert not store.get("paper/current_integrity") and not store.get("live_frozen")


@pytest.mark.parametrize("score", [7.999, 8.0])
def test_reviewed_submission_survives_interruption_and_grading(tmp_path, score):
    controller, store, roles = make(tmp_path, rebuttal=True)
    respond, ask = controller.backend.responder, controller.ask

    def reply(role, inputs):
        result = respond(role, inputs)
        if role == "peer_review":
            result["score"] = score if roles.count(role) == 1 else 8.0
        return result

    def interrupt(key, *args, **kwargs):
        if key == "method/0/meta":
            raise KeyboardInterrupt
        return ask(key, *args, **kwargs)

    controller.backend.responder = reply
    controller.ask = interrupt
    with closing(store):
        with pytest.raises(KeyboardInterrupt):
            controller.run()
        calls = len(roles)
        ref = store.get("research_manuscript_bundle")
        controller = ResearchController(
            store, controller.config, controller.adapter, controller.backend, controller.runner,
            budget=controller.budget, allow_network_literature=True, literature_transport=transport,
        )
        assert controller.run()["outcome"] == "development_improvement"
        assert roles[calls:] == ["paper_meta"]
        assert roles.count("rebuttal_planner") == int(score < 8)
        assert "evidence" not in store.json(store.get("request/method/0/meta"))["inputs"]
        summary = json.loads((store.root / "summary.json").read_bytes())
        bundle = store.json(ref)
        assert summary["research_manuscript"] == {"bundle_ref": ref, **bundle}
        assert summary["final"] == store.get("live_final")
        assert f"[PDF]({bundle['pdf_ref']})" in (store.root / "report.md").read_text()
        assert ref == store.get("research_final_bundle") == store.get("research_manuscript_bundle")
        assert verify_paper(store, controller.config)[0]["pdf_sha256"] == Path(bundle["pdf_ref"]).stem
        store.set("research_final_bundle", store.put_json({"superseded": ref}))
        with pytest.raises(IntegrityError, match="reported submission differs"):
            verify_paper(store, controller.config)
