"""Archive discovery and fail-closed repair of sealed post-hoc checks."""
from contextlib import closing
import gzip
from types import SimpleNamespace
import zipfile

import pytest
from typer.testing import CliRunner

from scientisttwo.revision import discovery, grounding, reconnect, release_trace
from scientisttwo.revision.cli import app
from scientisttwo.store import Store, digest


def test_discovery_schema_and_reverse_dependency_do_not_cross_archives(tmp_path):
    with zipfile.ZipFile(tmp_path / "records.zip", "w") as z:
        z.writestr("build.py", "read('wide.csv.gz')")
        z.writestr("wide.csv.gz", gzip.compress(b"group,metric,se\nA,1,0\n"))
        z.writestr("../escape.csv", "never")
    data = SimpleNamespace(data=tmp_path, files={"records.zip": "hash"})
    inputs = SimpleNamespace(archives=dict(a=data, b=data))
    records = grounding.catalogue(inputs)
    headers, related = discovery.index(inputs, records)
    assert headers == {2: "group,metric,se", 5: "group,metric,se"}
    assert related[1] == {2} and related[2] == {1}
    task = discovery.Check(archive="a", objective="validate", files=[2, 5, -1])
    context = discovery.context(inputs, records, task, related, extra=[4, 99])
    assert set(context) == {"1", "2"}
    assert "wide.csv.gz" in context["1"][-1]
    assert not (tmp_path / "wide.csv.gz").exists()


def test_additive_repairs_preserve_types_and_all_existing_axes():
    base = dict(results=dict(values=[1, 0], total=1), checks=dict(clean=True))
    assert reconnect.intact(base, dict(results=dict(values=[1, 0], total=1, missing=2), checks=base["checks"]))
    for changed in (dict(values=[1, 0], total=True), dict(total=1), dict(values=[0, 1], total=1)):
        assert not reconnect.intact(base, dict(results=changed, checks=base["checks"]))


def test_repair_cannot_replace_unreproduced_result_or_lose_another_success(tmp_path, monkeypatch):
    source = SimpleNamespace(data=tmp_path, files={})
    paper = SimpleNamespace(archives={"a": source}, identity={})
    plan = discovery.Checks(tasks=[discovery.Check(archive="a", objective="independent", files=[])],
                            limitations="")
    ledger = SimpleNamespace(store=SimpleNamespace(root=tmp_path, get=lambda key, default: default))
    monkeypatch.setattr(discovery, "plan", lambda *a: plan)
    failure = dict(supported=False, corrections=["incomplete"])
    okay = dict(supported=True, corrections=[])
    checks = {k: dict(reproduced=k != "different", specification=failure) for k in ("old", "different")}
    artifacts = {k: dict(task=dict(archive="a"), output=dict(results=dict(a=1))) for k in checks}
    calls = []

    def fake(*args):
        key = args[6]
        calls.append(key)
        if key == "probe-0-0":
            return dict(error="missing"), None
        return dict(replay="fresh", repeat="repeat", reproduced=True, specification=okay), dict(code=key)

    monkeypatch.setattr(reconnect, "attempt", fake)
    history, discarded = reconnect.recover(ledger, paper, None, artifacts, checks, {}, [], [], 4)
    assert calls == ["probe-0-0", "probe-1-0", "probe-0-1"]
    assert history["old"]["previous"]["specification"] == failure
    assert discarded == {"probe-0-0": dict(error="missing")}
    assert artifacts["discovery-1"]["code"] == "probe-1-0"
    assert not checks["different"]["reproduced"]


@pytest.mark.parametrize("case", ["changed", "rejected", "drift", "pass"])
def test_repaired_program_needs_preservation_screen_and_repeat(tmp_path, monkeypatch, case):
    outputs = [dict(results=dict(base=9 if case == "changed" else 1, new=2), checks=dict(run=True)),
               dict(results=dict(base=1, new=3 if case == "drift" else 2), checks=dict(run=True))]
    original = dict(code="original", task=dict(scope=dict(goal="verify both")),
                    output=dict(results=dict(base=1), checks=dict(run=True)))
    def experiment(key, runner, code, protocol):
        assert protocol["required_task"] == original["task"]
        return dict(source=digest(code.encode()), output=outputs.pop(0), ok=True)

    def screen(ledger, key, protocol, code, output, archive):
        assert case != "changed"
        return dict(supported=case != "rejected", corrections=[])

    monkeypatch.setattr(reconnect, "rules", screen)
    with closing(Store(tmp_path)) as store:
        ledger = SimpleNamespace(store=store, experiment=experiment, ask=lambda *args:
                                 SimpleNamespace(code="a complete program for a test", additional_files=[]))
        inputs = SimpleNamespace(archives=dict(a=SimpleNamespace(files={})))
        task = discovery.Check(archive="a", objective="restore", files=[], repair="original")
        row, item = reconnect.attempt(ledger, inputs, lambda x: x, [], ({}, {}), task, "job", {}, [], original)
    assert bool(item) == row["reproduced"] == (case == "pass")
    assert ("repeat" in row) == (case in ("pass", "drift"))


def test_reconnect_explicit_authorization():
    assert CliRunner().invoke(app, ["reconnect-coe", "x", "y", "z", "--allow-live",
                                    "--allow-experiments", "--allow-literature-network"]).exit_code == 2

def test_schema_siblings_trace_different_vintages_with_same_name(tmp_path):
    for folder, n in [("older", 5), ("recent", 20)]:
        dest = tmp_path / folder / "scores"
        dest.mkdir(parents=True)
        (dest / "history.csv").write_text(f"n,score\n{n},10")
    arc = SimpleNamespace(data=tmp_path, files={"older/scores/history.csv": "", "recent/scores/history.csv": ""})
    inputs = SimpleNamespace(archives={"a": arc, "b": arc})
    records = grounding.catalogue(inputs)
    task = discovery.Check(archive="a", objective="validate", files=[0, 3])
    versions = release_trace.variations(inputs, records, task)
    assert {v["prefix"] for v in versions.values()} == {"n,score\n5,10", "n,score\n20,10"}
    assert {j[0] for v in versions.values() for j in v["candidates"]} == {0, 1}


def test_review_context_uses_occurrence_ids():
    tex = r"\begin{document}Measured 9 here.\end{document}"
    assert release_trace.quotations(tex, ["IDs 0–1 need a direct check."]) == [tex]
    assert not release_trace.quotations(tex, ["ID 600 absent."])
