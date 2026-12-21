"""Unindexed manuscripts retain their authoritative text and experiment provenance."""

from contextlib import closing

import pytest

from scientisttwo.research.score_replay import _historical_score_candidates, matches
from scientisttwo.store import Store, canonical, digest
from test_benchmark_grid import grid_config, runner_for


@pytest.mark.parametrize("phase,seeds", [("full", None), ("subset", None), ("rebuttal", [101, 102])])
def test_score_replay_compares_the_entire_declared_grid(tmp_path, monkeypatch, phase, seeds):
    config = grid_config(tmp_path)
    with closing(Store(tmp_path / "run")) as store:
        runner = runner_for(store, config, monkeypatch)
        source = runner.adapter.baseline()
        original = runner.execute("trial", source, phase=phase, seeds=seeds)
        protocol = store.json(original.protocol_ref)
        key = "paper-recheck/" + digest(canonical(original))
        repeat = runner.execute(key, source, phase=phase, seeds=seeds)
        assert matches(config, original, repeat, protocol=protocol)
        assert not matches(config, original, repeat, protocol={**protocol, "seeds": [99]})
        for edit in (
            {"benchmark_grid_sha256": None},
            {"benchmark_grid_sha256": "b" * 64},
            {"metric_rows": repeat.metric_rows[:-1]},
            {"metric_rows": [*repeat.metric_rows, repeat.metric_rows[0]]},
        ):
            assert not matches(config, original, repeat.model_copy(update=edit), protocol=protocol)
        for field, value in (("cell", "other"), ("seed", 999), ("metrics", {}),
                             ("metrics", {"accuracy": 1.0, "other": 1.0})):
            forged = repeat.model_copy(deep=True)
            forged.metric_rows[0][field] = value
            assert not matches(config, original, forged, protocol=protocol)
        if phase != "subset":
            forged = repeat.model_copy(deep=True)
            forged.metric_rows[0]["metrics"]["accuracy"] -= 0.125
            forged.metric_rows[1]["metrics"]["accuracy"] += 0.125
            assert forged.metric_values == original.metric_values
            assert not matches(config, original, forged, protocol=protocol)
            forged.metric_rows.reverse()
            assert not matches(config, original, forged, protocol=protocol)


def test_posthoc_score_candidates_cover_rounded_mentions_without_assigning_claim_ids():
    latex = (
        r"\documentclass{article}\begin{document}"
        r"One earlier result was 42.3\%. A second estimate was 0.716."
        r"\cite{unknown}\label{0.998}% 0.919" "\n"
        r"\end{document}"
    )
    ledger = {"entries": {
        "first": {"kind": "measured", "value": 0.42321},
        "same_display": {"kind": "measured", "value": 0.42298},
        "other": {"kind": "measured", "value": 0.5, "per_seed": [{"value": 0.716}]},
        "untouched": {"kind": "measured", "value": 0.998},
        "comment": {"kind": "measured", "value": 0.919},
        "external": {"kind": "published", "value": 0.716},
    }}
    assert set(_historical_score_candidates(latex, ledger)) == {"first", "same_display", "other"}
