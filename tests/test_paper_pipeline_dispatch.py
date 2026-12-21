"""Exercise the default two-index pipeline through retries, revisions and final replay."""

from contextlib import closing
import json

from scientisttwo.integrations.paperorchestra import controller_writer as writer, plotting
from scientisttwo.research import diagram, index_transport, literature, paper_tools
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import digest
from test_openalex_s2 import OA, S2, response
from test_paperbanana_writer import APPROVAL, DIAGRAM, INCLUDES, PLOT, png
from test_scientisttwo_v1 import PROBLEM, make


def test_default_dispatch_from_search_through_revised_figures_and_grading(tmp_path, monkeypatch):
    run_writer(tmp_path, monkeypatch, plans=[DIAGRAM, PLOT], includes=INCLUDES, retry=True)


def test_figure_eight_scale_draft_under_campaign_budget(tmp_path, monkeypatch):
    # ScientistTwo p.10 reports nine figures. A pass with these nine, no
    # redraws and three internal reflections needs more than 54 calls.
    plans = [DIAGRAM] + [dict(PLOT, figure_id=f"results{i}") for i in range(8)]
    includes = "".join("\\includegraphics{figures/" + p["figure_id"] + ".png}\n" for p in plans)
    run_writer(tmp_path, monkeypatch, plans=plans, includes=includes, retry=False)


def run_writer(tmp_path, monkeypatch, *, plans, includes, retry):
    monkeypatch.setattr(literature.time, "sleep", lambda _: None)
    controller, store, _ = make(tmp_path, rebuttal=retry, provider=PROBLEM.search_provider)
    original = controller.backend.responder
    images = store.root / "model-ledger/figures"
    images.mkdir(parents=True, exist_ok=True)
    actions = []
    figures = {"figure_plan": "layout", "figure_style": "style", "plot_code": "program",
               "figure_critic": APPROVAL, "figure_caption": "Caption from observations"}

    def send(url, **kwargs):
        if url.startswith(index_transport.OPENALEX):
            key = digest(url.encode())[:12]
            return response(results=[
                dict(OA, doi=f"10.1111/{key}{i}", title=f"Index paper {key}-{i}",
                     primary_location={"source": {"display_name": "ICLR"}}) for i in range(10)])
        assert url.startswith(index_transport.SEMANTIC_SCHOLAR)
        return response(data=[dict(S2, externalIds={"ArXiv": "2301.01234"})])

    def respond(role, inputs):
        if role != "paperorchestra_model":
            return original(role, inputs)
        step = inputs["upstream_role"]
        actions.append(step)
        assert diagram.enabled(role, inputs) == (step == "diagram_render")
        assert paper_tools.enabled(role, inputs) == (
            step == "plot_code" or bool(inputs.get("paper_draft_enhancement")))
        if step in figures:
            return {"output": figures[step]}
        if step == "diagram_render":
            image = png(actions.count(step))
            (images / (digest(image) + ".png")).write_bytes(image)
            return {"output": digest(image)}
        if retry and step == "section_writing" and actions.count(step) == 1:
            return {"output": "Malformed draft after both agents completed"}
        text = original(role, inputs)["output"]
        if step == "outline":
            text = json.dumps(dict(json.loads(text), plotting_plan=plans))
        if step in {"section_writing", "content_refinement"} and includes not in text:
            text = text.replace(r"\end{document}", includes + r"\end{document}")
        return {"output": text}

    controller.literature_transport = send
    controller.backend.responder = respond
    monkeypatch.setattr(plotting, "render_plot", lambda code, **kw: png(100 + actions.count("plot_code")))
    with closing(store):
        state = controller.run()
        assert state["outcome"] == "development_improvement", state
        assert controller.config.workflow.paperorchestra_max_calls is None
        attempts = ["method/0/draft/0"]
        if retry:
            attempts.append("method/0/draft/0/writeup/2")
            assert actions.count("diagram_render") == actions.count("plot_code") == 3
        else:
            assert len(actions) == 68 and actions.count("figure_caption") == 9
            assert actions.count("diagram_render") == 1 and actions.count("plot_code") == 8
        assert actions.count("outline") == actions.count("literature_review") == len(attempts)
        assert actions.count("section_writing") == len(attempts)
        for prefix in attempts:
            plan = store.json(store.get(f"paperorchestra-literature/{prefix}/manuscript"))
            assert plan["provider"] == "openalex_s2"
            assert plan["synthesis"]["call_ref"] and plan["plotting_ref"]
        assert len(writer.verify_writer_tool_routes(store)) == len(actions)
        audit = verify_paper(store, controller.config)[0]
        assert audit["verified_reviews"] == (2 if retry else 1)
        assert audit["posthoc_score_verification"] == "not_run"
        assert audit["verified_score_replays"] == 0
        from scientisttwo.research.posthoc import verify_scores
        assert verify_scores(controller)["verified_score_replays"] > 0
        assert not store.verify()
        count = len(actions)
        assert controller.run() == state and len(actions) == count
