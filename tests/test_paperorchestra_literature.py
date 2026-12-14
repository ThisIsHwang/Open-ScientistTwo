"""Offline checks for the controller-backed HybridLiteratureAgent."""

from types import SimpleNamespace

import pytest

from scientisttwo.integrations.paperorchestra.evidence import verified_abstract
from scientisttwo.integrations.paperorchestra.literature import (
    MAX_QUERIES,
    discover,
    merge_sections,
    public_tasks,
)
from scientisttwo.integrations.paperorchestra.runtime import bundled_upstream_root
from scientisttwo.research.paper import EvidenceUnavailable
from scientisttwo.research.policy import PAPER_PROFILE, ResearchPolicy, profile_updates
from scientisttwo.store import digest


def test_profile_activates_hybrid_only_for_new_scientisttwo_drafts():
    assert profile_updates(PAPER_PROFILE)["workflow"].paperorchestra_literature == "hybrid"
    assert ResearchPolicy().paperorchestra_literature == "frozen"
    with pytest.raises(ValueError, match="ScientistTwo search profile"):
        ResearchPolicy(paperorchestra_literature="hybrid")


def test_public_task_boundary():
    queries = [
        "model evaluation",
        "Model Evaluation",
        None,
        "/Users/name/source",
        "address@private.org",
        "https://example.org",
        "a" * 64,
        "x\ny",
        "api key: 123",
        "sk-secretexample",
        "document {body}",
        "forecasting shifts",
    ]
    tasks = [
        dict(section="Introduction", focus=q, context="private experimental result")
        for q in queries
    ]
    assert list(public_tasks(tasks)) == [
        ("Introduction", "model evaluation"),
        ("Introduction", "forecasting shifts"),
    ]
    assert (
        len(list(public_tasks([dict(section="s", focus=f"method {i}") for i in range(40)])))
        == MAX_QUERIES
    )


def test_topics_get_coverage_before_repeated_intro_queries():
    tasks = [dict(section="Introduction", focus=f"method {i}") for i in range(20)]
    tasks.append(dict(section="Related Work: generalization", focus="out of domain"))
    assert list(public_tasks(tasks))[1] == ("Related Work: generalization", "out of domain")


def test_discovery_cannot_promote_unverified_or_future_sources():
    sources = [
        dict(id="future", title="Future", year=2026),
        dict(id="other", title="Unverified", year=2024, content_status="metadata_only"),
    ]
    calls = []

    def search(query, **kwargs):
        calls.append(query)
        return {"sources": sources, "provenance": {"operation_key": "test"}}

    c = SimpleNamespace(store=None, paper_search=search, sources=[])
    with pytest.raises(EvidenceUnavailable, match="no verified"):
        discover(c, [{"section": "Introduction", "focus": "example method"}], "2025-01-01")
    assert calls == ["example method"]
    assert c.sources == []


def test_verified_abstract_excludes_snippets_and_corrupt_passages():
    text = "A recorded abstract."
    proof = {"metadata_existence": "pass", "content_identity": "pass"}
    passage = dict(text=text, scope="abstract", sha256=digest(text.encode()))
    row = dict(
        scholarly=True,
        content_status="abstract",
        content_ref="record",
        content_sha256=digest(b"body"),
        provenance=[
            dict(status="retrieved", body_ref="record", sha256=digest(b"body"), http_status=200)
        ],
        arxiv_id="2101.12345",
        passages=[passage],
    )
    assert verified_abstract(row, proof) == text
    assert not verified_abstract(row, {})
    assert not verified_abstract({**row, "content_sha256": digest(b"unbound")}, proof)
    for mutation in ({"text": "changed"}, {"scope": "search_snippet"}):
        assert not verified_abstract({**row, "passages": [{**passage, **mutation}]}, proof)
    for mutation in ({"content_ref": None}, {"scholarly": False}, {"arxiv_id": None}):
        assert not verified_abstract({**row, **mutation}, proof)


def _example():
    original = (bundled_upstream_root() / "templates/iclr2025/template.tex").read_text()
    result = original.replace("Introduction here.", r"Prior work \cite{trusted}.")
    return original, result.replace("Related work here.", "A comparison.")


def test_only_literature_sections_are_imported():
    template, answer = _example()
    answer = answer.replace("Methodology here.", "unapproved method")
    answer = answer.replace("Abstract here.", "unapproved abstract")
    merged, cited = merge_sections(template, answer, {"trusted"})
    assert cited == ["trusted"]
    assert "unapproved" not in merged
    assert "A comparison." in merged and r"\cite{trusted}" in merged
    assert "Methodology here." in merged and "Abstract here." in merged


@pytest.mark.parametrize(
    "wrong",
    [
        r"Prior work \cite{unknown}.",
        "No references.",
        r"Text. % \cite{trusted}",
        r"\cite{trusted,unknown}",
        "Introduction here.",
    ],
)
def test_unsupported_literature_does_not_reach_the_section_writer(wrong):
    template, answer = _example()
    with pytest.raises(ValueError):
        merge_sections(template, answer.replace(r"Prior work \cite{trusted}.", wrong), {"trusted"})
