"""Offline PaperOrchestra whole-draft attempts, accounting and restart boundaries."""

import json

import pytest

from scientisttwo.integrations.paperorchestra import controller_writer as bridge
from scientisttwo.integrations.paperorchestra.runtime import WriteupFailure
from scientisttwo.live.output_contracts import AgentOutputError
from scientisttwo.live.runtime import AmbiguousCall, LiveBudgetExhausted
from scientisttwo.process import ProcessResult
from scientisttwo.research.browser_search import BrowserPending
from scientisttwo.research.literature import NetworkDisabledError, RetrievalLimitError
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError
from test_paperbanana_writer import APPROVAL, PLOT, png
from test_scientisttwo_v1 import make


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _delay: None)
    controller, store, _ = make(tmp_path)
    try:
        yield controller
    finally:
        store.close()


def test_bad_outline_and_section_restart_whole_paper_but_keep_all_receipts(campaign, monkeypatch):
    controller, store = campaign, campaign.store
    original = controller.backend.responder
    roles, rendered = [], []
    figures = {"figure_plan": "layout", "figure_style": "style", "plot_code": "program",
               "figure_critic": APPROVAL, "figure_caption": "Synthetic caption"}

    def render(code, **kwargs):
        rendered.append(code)
        return png(len(rendered))

    monkeypatch.setattr("scientisttwo.integrations.paperorchestra.plotting.render_plot", render)

    def respond(role, inputs):
        if role == "paperorchestra_model":
            current = inputs["upstream_role"]
            roles.append(current)
            if (current == "outline" and roles.count(current) == 1
                    or current == "section_writing" and roles.count(current) == 1):
                return {"output": "malformed response"}
            if current in figures:
                return {"output": figures[current]}
            output = original(role, inputs)["output"]
            if current == "outline":
                output = json.dumps(dict(json.loads(output), plotting_plan=[PLOT]))
            if current in {"section_writing", "content_refinement"}:
                output = output.replace(r"\end{document}", "\\includegraphics{figures/results.png}\n\\end{document}")
            return {"output": output}
        return original(role, inputs)

    controller.backend.responder = respond
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    core = [r for r in roles if r not in figures]
    assert core[:7] == ["outline", "outline", "literature_review", "section_writing",
                        "outline", "literature_review", "section_writing"]
    assert rendered == ["program", "program"]
    assert roles.count("outline") == 3
    verified = bridge.verify_writer_tool_routes(store)
    assert len(verified) == len(roles)
    for suffix in ("", "/writeup/2", "/writeup/3"):
        key = "method/0/draft/0" + suffix
        assert store.get("research-admission/" + key + "/writing")
        assert key + "/manuscript/upstream/0001" in verified
    assert verify_paper(store, controller.config)[0]["verified_reviews"] == 1
    with store.db:
        store.db.execute("UPDATE live_operations SET status='running', result_ref=NULL WHERE key=?",
                         ("model/method/0/draft/0/manuscript/upstream/0001/0",))
    with pytest.raises(AmbiguousCall):
        bridge.verify_writer_tool_routes(store)


def test_interruption_and_readmission_do_not_reset_the_three_attempt_limit(campaign, monkeypatch):
    controller, store = campaign, campaign.store
    original, draft = controller.backend.responder, controller.research_draft
    outlines, captured = [], []

    def respond(role, inputs):
        if role == "paperorchestra_model":
            outlines.append(inputs["upstream_role"])
            return {"output": "[]" if len(outlines) == 1 else "{}"}
        return original(role, inputs)

    def capture(*args, **kwargs):
        captured.append((args, kwargs))
        return draft(*args, **kwargs)

    def stop_before_second(key, **kwargs):
        if key.endswith("/writeup/2/writing"):
            raise LiveBudgetExhausted("New draft not admitted")
        return admit(key, **kwargs)

    controller.backend.responder = respond
    admit = controller.admit_block
    monkeypatch.setattr(controller, "admit_block", stop_before_second)
    monkeypatch.setattr(controller, "research_draft", capture)
    assert controller.run()["outcome"] == "budget_exhausted"
    assert outlines == ["outline"]
    monkeypatch.setattr(controller, "admit_block", admit)
    (args, kwargs), = captured
    for _ in range(2):
        with pytest.raises(AgentOutputError, match="after 3 writeup attempts"):
            draft(*args, **kwargs)
        assert outlines == ["outline"] * 3
        assert len(bridge.verify_writer_tool_routes(store)) == 3
    assert not store.get("research_manuscript_bundle")


def test_compiler_rejection_uses_new_namespace_and_keeps_failed_probe(campaign):
    controller, store = campaign, campaign.store
    original = controller.runner.raw_executor.writer
    failed = False

    def reject_once(argv, timeout, **kwargs):
        nonlocal failed
        if "run" in argv and not failed:
            failed = True
            return ProcessResult(65, "", "CompilationFailure: Synthetic broken TeX", 0.1)
        return original(argv, timeout, **kwargs)

    controller.runner.raw_executor.writer = reject_once
    state = controller.run()
    assert state["outcome"] == "development_improvement", state
    keys = bridge.verify_writer_tool_routes(store)
    assert "method/0/draft/0/writeup/2/manuscript/upstream/0001" in keys
    assert "method/0/draft/0/writeup/3/manuscript/upstream/0001" not in keys
    row = store.db.execute("SELECT * FROM live_operations WHERE key=?",
                           ("paperorchestra/method/0/draft/0/manuscript/pdf/0001",)).fetchone()
    assert row["status"] == "failed" and store.json(row["result_ref"])["compilation_failure"]


@pytest.mark.parametrize("error", [
    AmbiguousCall, LiveBudgetExhausted, IntegrityError, BrowserPending, KeyboardInterrupt,
    PermissionError, NetworkDisabledError, RetrievalLimitError, AgentOutputError,
])
def test_non_generation_errors_never_authorize_new_draft(campaign, monkeypatch, error):
    keys = []

    def attempt(key, attempt_key, *args):
        keys.append(attempt_key)
        raise error("stop")

    monkeypatch.setattr(campaign, "_draft_attempt", attempt)
    with pytest.raises(error, match="stop"):
        campaign.research_draft("draft", {}, [])
    assert keys == ["draft"]


def test_peer_revisions_do_not_repeat_initial_paper(campaign, monkeypatch):
    def attempt(*args):
        raise WriteupFailure("invalid figure")

    monkeypatch.setattr(campaign, "_draft_attempt", attempt)
    with pytest.raises(WriteupFailure, match="invalid figure"):
        campaign.research_draft("revision", {}, [], manuscript_revision={"kind": "peer_rebuttal"})


def test_runtime_error_after_accounted_section_restarts_from_outline(campaign, monkeypatch):
    from scientisttwo.integrations.paperorchestra.runtime import RuntimeConfig, _Runtime

    assert RuntimeConfig.from_controller(campaign).max_reflections == RuntimeConfig().max_reflections == 3
    assert RuntimeConfig.from_controller(campaign, max_reflections=1).max_reflections == 1
    saved = _Runtime.call
    sections = []

    def fail_first_section(self, *args, **kwargs):
        result = saved(self, *args, **kwargs)
        if self.phase == "section_writing":
            sections.append(self.calls[-1]["status"])
            if len(sections) == 1:
                raise RuntimeError("fully accounted failure")
        return result

    monkeypatch.setattr(_Runtime, "call", fail_first_section)
    state = campaign.run()
    assert state["outcome"] == "development_improvement", state
    assert sections == ["completed", "completed"]
    key = "method/0/draft/0"
    store = campaign.store
    failed = store.json(store.get("paperorchestra-attempt/" + key + "/manuscript/0001"))
    assert failed["exception"] == "RuntimeError" and failed["generation_failure"]
    assert "fail_first_section" in [frame["function"] for frame in failed["trace"]]
    verified = bridge.verify_writer_tool_routes(store)
    for suffix in ("", "/writeup/2"):
        assert key + suffix + "/manuscript/upstream/0001" in verified
    assert key + "/writeup/3/manuscript/upstream/0001" not in verified
    assert verify_paper(store, campaign.config)[0]["verified_reviews"] == 1


def test_ordinary_failure_before_dispatch_keeps_three_attempt_limit_on_resume(campaign, monkeypatch):
    keys = []

    def fail(key, attempt, *args):
        keys.append(attempt)
        raise RuntimeError("writer startup")

    monkeypatch.setattr(campaign, "_draft_attempt", fail)
    for _ in range(2):
        with pytest.raises(AgentOutputError, match="after 3 writeup attempts"):
            campaign.research_draft("draft", {}, [])
    assert keys == ["draft", "draft/writeup/2", "draft/writeup/3"]
    campaign.store.set("request/draft/manuscript/upstream/0001", campaign.store.put_json({}))
    with pytest.raises(AmbiguousCall, match="lacks a committed model operation"):
        campaign.research_draft("draft", {}, [])


@pytest.mark.parametrize("error", [KeyboardInterrupt, LiveBudgetExhausted, PermissionError, IntegrityError])
def test_ordinary_wrapper_must_not_hide_a_controller_stop(campaign, monkeypatch, error):
    keys = []

    def fail(key, attempt, *args):
        keys.append(attempt)
        raise RuntimeError("writer failed") from error("stop")

    monkeypatch.setattr(campaign, "_draft_attempt", fail)
    with pytest.raises(RuntimeError, match="writer failed"):
        campaign.research_draft("draft", {}, [])
    assert keys == ["draft"]
