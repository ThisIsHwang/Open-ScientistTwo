from contextlib import closing
from types import SimpleNamespace

import pytest

from scientisttwo.models import AgentResult
from scientisttwo.revision import focused, linked, screening, workflow
from scientisttwo.revision.ledger import Ledger
from scientisttwo.store import IntegrityError, Store, canonical, digest
from test_existing_revision import project as project


def example(**patch):
    change = dict(document="main", line=3, text="Rate 40 percent.", refs=["="], issues=[1])
    return focused.Response(changes=[dict(change, **patch)], unresolved=[], optional_moves=[],
                            confirm_retained=True, rationale="check")


def test_edits_need_finding_coverage_and_explicit_changed_measurements():
    docs = {"main": ("\\documentclass{article}\n\\begin{document}\nRate 40.\n\\end{document}\n",
                     {3: ["p1/results/value"]})}
    sources = [dict(id="test", valid=True)]
    with pytest.raises(ValueError, match="Address each"):
        focused.amend(docs, example(), 2, sources)
    with pytest.raises(ValueError, match="explicit"):
        focused.amend(docs, example(text="Rate 41."), 1, sources)
    with pytest.raises(ValueError, match="Invalid target"):
        focused.amend(docs, example(document="appendix"), 1, sources)
    fixed = focused.amend(docs, example(), 1, sources)
    assert fixed["main"][1] == docs["main"][1]
    assert "percent" in fixed["main"][0]


@pytest.mark.parametrize("passing", [False, True])
def test_boundary_requires_a_rejected_final_scope_and_preserves_history(tmp_path, passing):
    with closing(Store(tmp_path / "s")) as store:
        linked.start(store)
        op = "model/round-013/numbers-linked-4/scope/0"
        ref = store.put_json(dict(payload=dict(issues=[] if passing else ["scope"], unsupported_context=[],
                                              reader_facing=True, preserves_scope=True, retained_adverse_results=True)))
        rows = [dict(key=op, status="success", result_ref=ref)]
        store.set("request/" + op, store.put_json(dict(inputs=dict(binding={"paper": "p"}))))
        stop = dict(phase="round-013", prefix=digest(canonical(rows)), mode=store.get(linked.MODE))
        store.set(linked.STOP, store.put_json(stop))
        if passing:
            with pytest.raises(IntegrityError, match="passing"):
                focused.boundary(store, rows, activate=True)
            return
        marker = focused.boundary(store, rows, activate=True)
        assert marker["tag"] == "linked-4"
        assert linked.validate(store, rows + [dict(key="later")])
        with pytest.raises(IntegrityError):
            focused.boundary(store, rows, activate=True)
        with pytest.raises(IntegrityError):
            linked.validate(store, [dict(rows[0], key="discarded")])
        assert store.json(store.get(linked.STOP)) == stop


@pytest.mark.parametrize("bad", ["ok", "unresolved", "scope", "regression"])
def test_joint_auditor_is_binding_and_replay_safe(project, tmp_path, bad):
    text = project.tex
    docs = {"main": (text, {}), "appendix": ("\\documentclass{article}\n\\title{Fixture}\n"
            "\\begin{document}\nDetail.\n\\end{document}\n", {})}
    ids = ["main", "appendix"]
    calls = []
    evidence = [dict(id="round-000/task-1", valid=True, source="sha", measured=dict(results={"rate": .4}))]

    def invoke(role, inputs, schema):
        calls.append(role)
        assert inputs["focus_protocol"] == focused.WIRE
        if schema is focused.Response:
            iteration = len(calls)
            content = [("Main finding " if i == 0 else "Additional comparison ") +
                       "is 40 percent." + (" The result is uncertain." if iteration > 1 else "") for i in range(2)]
            result = dict(changes=[dict(document=d, line=5-i, text=content[i], refs=["p1/results/rate"],
                                        issues=[1]) for i, d in enumerate(ids)], unresolved=[], optional_moves=[],
                          confirm_retained=True, rationale="verify")
        else:
            assert schema is focused.FocusedJointReview and role == "numerical_auditor"
            assert "rationale" not in inputs
            result = dict(checked_lines=[5], checked_appendix_lines=[4],
                          issues=["unsupported"] if bad == "regression" else [], unsupported_context=[],
                          retained_adverse_results=True, preserves_scope=bad != "scope", reader_facing=True,
                          explanation="check", decisions=[dict(issue=1, resolved=bad != "unresolved",
                                                               explanation="line 5")])
        return AgentResult(model=project.config.model, backend="test", synthetic=True, payload=result, usage={})

    worker = SimpleNamespace(inputs=project, compile=lambda tex, seconds: tex.encode())
    with closing(Store(tmp_path / "out")) as store:
        workflow.bind(store, project, False, verify_numbers=True)
        linked.start(store)
        screening.enable(store, [])
        ledger = Ledger(store, project.config, SimpleNamespace(invoke=invoke, synthetic=True))

        def execute():
            return focused.correct(ledger, project, worker, store.root, "round-000", text, docs,
                                   evidence, {}, ["wrong rate"], {focused.visible(text)})

        if bad == "ok":
            new = execute()
            assert "40 percent" in new[0] and (store.root / "focused/accepted.json").exists()
            ledger.replay = True
            assert execute() == new
            assert calls == ["draft_enhancer", "numerical_auditor"]
        else:
            with pytest.raises(RuntimeError, match="unresolved"):
                execute()
            assert len(calls) == 4 and store.get(focused.HALT)
            assert not (store.root / "focused/accepted.json").exists()


def test_focused_utf8_keeps_the_exact_multilingual_prompt(tmp_path):
    from pathlib import Path
    from test_backends import fake_cli, CodexBackend, CriticDecision
    cli = Path(fake_cli(tmp_path, {"decision": "Good", "reason": "fixture"}))
    wording = "측정값은 34.7\\%다."
    cli.write_text(cli.read_text().replace("sys.stdin.read()", f"""import json
prompt = sys.stdin.read()
assert '측정값' in prompt and json.loads(prompt)['inputs']['text'] == {wording!r}
"""))
    backend = CodexBackend(tmp_path / "work", "fake-model", executable=str(cli), allow_live=True)
    assert backend.invoke("numerical_auditor", {"focus_protocol": focused.WIRE, "text": wording},
                          CriticDecision).payload["decision"] == "Good"

def test_targeted_repair_isolates_bad_rows_and_preserves_other_edits():
    from scientisttwo.revision.focus_repair import repair, InvalidFix

    docs = {"main": ("\\documentclass{article}\n\\begin{document}\nOld 40.\nAnother line.\n\\end{document}\n",
                     {3: ["p1/results/value"]})}
    draft = example(text="Rate 40, repeated 40.")
    draft.changes.append(focused.Change(line=4, document="main", text="Keep the qualification.", refs=[], issues=[2]))
    sources = [dict(id="test", valid=True, measured=dict(results=dict(value=.4)), source="verified")]
    pending = dict(proposal=draft.model_dump(), error="changed numbers")
    targets = [dict(issue=1), dict(issue=2)]

    def ask(key, role, inputs, schema):
        assert [row["line"] for row in inputs["errors"]] == [3]
        return schema(fixes=[dict(document="main", line=3, text=None,
                                  refs=["p1/results/value"] * 2)], optional_moves=[])

    fixed = repair(SimpleNamespace(ask=ask), "turn", docs, pending, sources, targets, 10)
    assert fixed.changes[1] == draft.changes[1]
    assert fixed.changes[0].text == draft.changes[0].text
    assert fixed.changes[0].refs == ["p1/results/value"] * 2
    assert pending["proposal"] == draft.model_dump()
    bad = SimpleNamespace(ask=lambda *args: SimpleNamespace(fixes=[]))
    with pytest.raises(InvalidFix, match="exactly"):
        repair(bad, "turn", docs, pending, sources, targets, 10)


def test_optional_bridges_last_resort_keeps_every_transferred_result():
    from scientisttwo.revision.appendix import Move
    first = "Study breakdown in the second population showed a rate of 40 percent."
    last = "An independent analysis found a result of 41 percent in the third group."
    docs = {"main": ("\\begin{document}\n\\section{Test}\n" + first + "\n" + last + "\n\\end{document}\n",
                     {3: ["p1/results/x"], 4: ["p1/results/y"]}),
            "appendix": ("\\begin{document}\n\\section*{More}\n\\end{document}\n", {})}
    moves = [Move(line=3, heading="First", bridge="First bridge."),
             Move(line=4, heading="Last", bridge="Last bridge.")]
    plans = list(focused.layouts(docs, moves, [{}], optional_bridges=True))
    assert len(list(focused.layouts(docs, moves, [{}]))) == 3
    assert len(plans) == 5 and plans[2]["appendix"] == plans[3]["appendix"] == plans[4]["appendix"]
    assert "First bridge." in plans[3]["main"][0] and "Last bridge." not in plans[3]["main"][0]
    assert not plans[4]["main"][1] and first in plans[4]["appendix"][0] and last in plans[4]["appendix"][0]
    assert list(plans[4]["appendix"][1].values()) == list(docs["main"][1].values())


def test_legacy_layout_never_reopens_a_reviewed_or_edited_draft(tmp_path):
    with closing(Store(tmp_path / "layout")) as store:
        key = "model/round-000/filtered"
        store.set(focused.BOUND, store.put_json(dict(phase="round-000")))

        def freeze(key, fixes):
            store.set("request/" + key, store.put_json(dict(inputs=dict(errors=[], prior_problem="Compiled 11 pages"))))
            result = store.put_json(dict(payload=dict(fixes=fixes, optional_moves=[dict(bridge="Transition.")])))
            rows = [dict(key=key, status="success", result_ref=result)]
            store.set(focused.HALT, store.put_json(dict(boundary=store.get(focused.BOUND),
                                                       prefix=digest(canonical(rows)))))
            return rows

        with pytest.raises(IntegrityError):
            focused.layout_boundary(store, freeze(key, []), activate=True)
        key = "model/round-000/focused-4/repair/0"
        with pytest.raises(IntegrityError):
            focused.layout_boundary(store, freeze(key, ["edit"]), activate=True)
        rows = freeze(key, [])
        value = focused.layout_boundary(store, rows, activate=True)
        assert focused.layout_boundary(store, rows + [{"next": True}]) == value
        with pytest.raises(IntegrityError):
            focused.layout_boundary(store, rows, activate=True)
