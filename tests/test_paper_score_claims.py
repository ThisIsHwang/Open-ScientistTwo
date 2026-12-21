from contextlib import closing

import pytest

from scientisttwo.research.manuscript import _measurement_id
from scientisttwo.research.score_claims import bind, review_index
from scientisttwo.store import IntegrityError, Store


@pytest.fixture
def submission(tmp_path):
    latex = r"""\begin{document}
    Baseline 91.5\%, ablation 91.5\%. % ignore 93.4
    \label{test:55} Seed .914 and cell 0.918. Section 7.
    \end{document}"""
    with closing(Store(tmp_path / "study")) as store:
        observed, entries, checks = {}, {}, {}
        for name in ("baseline", "control", "supplement"):
            observed[name] = store.put_json({"metric_rows": [{"metrics": {"accuracy": 0.918}}]})
            key = _measurement_id(name, "accuracy")
            entries[key] = {"metric": "accuracy", "value": 0.9148, "per_seed": [{"value": 0.914}]}
            checks[key] = {"check_ref": "proof/" + name}
        claims = [
            dict(observation_id=name, metric="accuracy", field=field, positions=[i], percent=i < 2)
            for i, (name, field) in enumerate([
                ("baseline", "aggregate"), ("control", "aggregate"), ("supplement", "seed:0"),
                ("supplement", "row:0")])
        ]
        audit = {"ledger_ref": store.put_json({"entries": entries}), "observed": observed,
                 "latex_ref": store.put(latex.encode(), "tex"),
                 "alignment": {"score_claims": claims, "other_numbers": [
                     {"kind": "identifier", "reason": "section", "observation_ids": [], "positions": [4]}]}}
        yield store, audit, checks


def test_rounded_equal_numbers_are_bound_by_reviewed_subject_and_original_position(submission):
    store, audit, checks = submission
    latex = store.read(audit["latex_ref"]).decode()
    assert [r[2] for r in review_index(latex)] == [r"91.5\%", r"91.5\%", ".914", "0.918", "7"]
    first, second, seed, cell, other = bind(store, audit, checks)
    assert first["check_ref"] == "proof/baseline" and second["check_ref"] == "proof/control"
    assert seed["check_ref"] == cell["check_ref"] == "proof/supplement"
    assert other["kind"] == "identifier"
    for row in (first, second, seed, cell):
        assert latex[row["start"]:row["end"]] == row["literal"]


@pytest.mark.parametrize("edit", [
    {"positions": [0]}, {"positions": [10]}, {"positions": []}, {"percent": False},
    {"observation_id": "unknown"}, {"metric": "unknown"}, {"field": "seed:0"}, {"field": "row:1"},
])
def test_unbound_or_misreported_control_prevents_positive_replay(submission, edit):
    store, audit, checks = submission
    audit["alignment"]["score_claims"][1].update(edit)
    with pytest.raises(IntegrityError):
        bind(store, audit, checks)


def test_all_numbers_cannot_be_excluded_from_replay(submission):
    store, audit, checks = submission
    audit["alignment"]["score_claims"] = []
    audit["alignment"]["other_numbers"][0]["positions"] = list(range(5))
    with pytest.raises(IntegrityError, match="No local score"):
        bind(store, audit, checks)
