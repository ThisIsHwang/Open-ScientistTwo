"""Exercise the complete paper controller with synthetic HTTP, model and PDF services."""

import pytest

from scientisttwo.integrations.paperorchestra.citations import (
    BIBLIOGRAPHY_PROTOCOL, citation_keys, compiled_bibliography,
)
from scientisttwo.integrations.paperorchestra.pdf_worker import bibliography_evidence
from scientisttwo.research.manuscript import _bibliography
from scientisttwo.integrations.paperorchestra.controller_writer import verify_writer_tool_routes
from scientisttwo.integrations.paperorchestra.literature import merge_sections
from scientisttwo.research.manuscript import _bib_key
from scientisttwo.research.paper import reference_packet
from scientisttwo.research.paper_audit import verify_paper
from scientisttwo.store import IntegrityError, digest
from test_scientisttwo_v1 import IDS, make


def test_bibliography_and_inline_citation_scopes():
    latex = (
        "% \\cite{commented}\n"
        r"\citep* [prefix][note] {A, B} \% \citet{C} \\% \cite{notActive}" "\n"
        r"\nocite{D} \Citeauthor*{E} \\cite{escaped} \cite{mis% split" "\n" "sing}"
    )
    registry = set("ABCDE")
    assert citation_keys(latex, registry) == registry | {"missing"}
    assert citation_keys(latex, registry, inline_only=True) == set("ABCE") | {"missing"}
    assert citation_keys(r"\nocite{*}", registry) == registry
    assert citation_keys(r"\cite{*}", registry) == {"*"}
    assert citation_keys(r"\nocite{*,unknown}", registry) == registry | {"unknown"}
    assert citation_keys(
        r"\citestyle{authoryear}\verb|\cite{fake}|\citep{A}"
        r"\begin{verbatim}\cite{B}\end{verbatim}\end{document}\cite{C}", registry
    ) == {"A"}
    sources = {sid: {"id": sid} for sid in IDS}
    packet = reference_packet(r"\nocite{*}", "", sources)
    assert packet["cited_keys"] == sorted(_bib_key(sid) for sid in IDS)
    assert sorted(packet["retrieved_records"]) == packet["cited_keys"]
    template = "\\section{Introduction}\nBody\n\\section{Related Work}\nMore\n\\section{Methodology}\n"
    with pytest.raises(ValueError, match="Missing or unknown"):
        merge_sections(template, template.replace("Body", r"\nocite{*}"), registry)


def test_expanded_citations_follow_real_tex_outputs_not_literal_macros(tmp_path):
    sources = {"paper": {"id": "paper", "title": "Example"}}
    ledger = {"sources": sources}
    bib = _bibliography(sources, sources).encode()
    (tmp_path / "unusual.bib").write_bytes(bib)
    key = _bib_key("paper")
    aux = tmp_path / "submission.aux"
    aux.write_text("\\citation{" + key + "}\n\\bibdata{unusual}\n\\bibcite{" + key + "}{{1}{2023}{}}\n")
    bbl = aux.with_suffix(".bbl")
    bbl.write_text("\\bibitem[Anon et~al.(2023)Anon,\n Another]{" + key + "}\nExample.\n")
    inputs = {"unusual.bib": {"sha256": digest(bib)}, "submission.tex": {"sha256": "tex"}}
    worker = {"bibliography": bibliography_evidence(aux, tmp_path, inputs)}
    report = {"controller_identity": {"bibliography_protocol": BIBLIOGRAPHY_PROTOCOL},
              "authoritative_compile": {"source_tex_sha256": "tex", "pdf_sha256": "pdf"},
              "controller_pdf_receipts": [{
                  "request": {"operation": "compile", "inputs": inputs, "tex_name": "submission"},
                  "receipt": {"worker_report": worker, "outputs": {"paper.pdf": {"sha256": "pdf"}}},
              }]}
    assert compiled_bibliography(report, ledger) == ([key], [])
    assert reference_packet(r"\myref{paper}", bib.decode(), sources, [key])["cited_keys"] == [key]
    for field, value in [("bibcite", []), ("bibitem", ["other"]), ("databases", {}),
                         ("databases", {"unusual.bib": "substituted"})]:
        worker["bibliography"] = dict(bibliography_evidence(aux, tmp_path, inputs), **{field: value})
        assert compiled_bibliography(report, ledger, allow_repair=True)[1]
        with pytest.raises(IntegrityError, match="Unresolved compiled"):
            compiled_bibliography(report, ledger)
    worker.clear()
    with pytest.raises(IntegrityError, match="Missing expanded"):
        compiled_bibliography(report, ledger)
    assert compiled_bibliography({}, ledger) == (None, [])


@pytest.mark.parametrize("case", ["corrected", "persistent", "comment"])
def test_unknown_reference_reaches_scholarpeer_and_must_be_fixed_before_release(tmp_path, monkeypatch, case):
    monkeypatch.setattr("scientisttwo.research.literature.time.sleep", lambda _: None)
    controller, store, roles = make(tmp_path)
    original = controller.backend.responder
    known, other = (_bib_key("arxiv:" + sid) for sid in IDS[:2])
    source = r"\cite{" + known + "}"
    bad = r"\cite{missingSource}"
    reviews = []
    edits = []

    def respond(role, inputs):
        value = original(role, inputs)
        if role == "paper_references":
            reviews.append(inputs)
        if role == "paperorchestra_model" and inputs["upstream_role"] in ("section_writing", "content_refinement"):
            if inputs.get("paper_draft_enhancement"):
                edits.append(inputs)
                assert bad in inputs["prompt"] and "retrieved_alternatives" in inputs["prompt"]
                assert "Verified fixture text" in inputs["prompt"]
                if case == "corrected":
                    value["output"] = value["output"].replace(bad, source)
            else:
                replace = "% " + source + "\n" + r"\nocite{" + other + "}" if case == "comment" else bad
                value["output"] = value["output"].replace(source, replace)
        return value

    controller.backend.responder = respond
    try:
        state = controller.run()
        assert roles.index("peer_review") < roles.index("paper_meta") < roles.index("paper_references")
        assert "paperorchestra_bindings" not in roles
        reviewed_ref = store.json(store.get("paper/current_peer"))["bundle_ref"]
        original_tex = store.read(store.json(reviewed_ref)["latex_ref"]).decode()
        assert (bad in original_tex) == (case != "comment")
        if case == "persistent":
            assert state["outcome"] == "paper_evidence_incomplete", state
            from scientisttwo.research.paper import FINAL_STAGES, integrity_stages
            assert len(edits) == 3 and len(reviews) == 4
            assert integrity_stages(store) == list(FINAL_STAGES)
            assert all(review["lookup"]["corrections"] for review in reviews)
            assert all(store.get("manuscript/" + stage) for stage in FINAL_STAGES[1:])
            assert not store.get("research_final_bundle") and not store.get("paper/current_integrity")
            return
        assert state["outcome"] == "development_improvement", state
        proof = store.json(store.get("paper/current_integrity"))
        expected = other if case == "comment" else known
        assert proof["citations"]["review"]["checked_keys"] == [expected]
        assert [r["key"] for r in proof["citations"]["verified"]] == [expected]
        assert verify_paper(store, controller.config)
        if case == "comment":
            assert not edits and len(reviews) == 1
            return
        assert len(edits) == 1 and len(reviews) == 2
        assert reviews[0]["cited_keys"] == ["missingSource"] and reviews[0]["lookup"]["corrections"]
        assert reviews[1]["cited_keys"] == [known] and not reviews[1]["lookup"]["corrections"]
        assert roles.count("peer_review") == roles.count("paper_meta") == 1
        assert proof["reviewed_bundle_ref"] == reviewed_ref != store.get("research_final_bundle")
        assert bad not in store.read(proof["latex_ref"]).decode()
        assert len(verify_writer_tool_routes(store)) == roles.count("paperorchestra_model")
        before = list(roles)
        assert controller.run() == state and roles == before
        key = "paper/final-review/references"
        request = store.json(store.get("request/" + key))
        request["inputs"]["latex"] += "altered"
        store.set("request/" + key, store.put_json(request))
        with pytest.raises(IntegrityError):
            verify_paper(store, controller.config)
    finally:
        store.close()


@pytest.mark.parametrize(("name", "serialized"), [
    ("Ada Example", "Ada Example"),
    ("Example, Ada", "Example, Ada"),
    ("de Example, Jr., Ada", "de Example, Jr., Ada"),
    ("A One,B Two ,C Three,D Four", "{A One,B Two ,C Three,D Four}"),
    ("Example, ,Ada", "{Example, ,Ada}"),
    ("Example,", "{Example,}"),
    ("Research and Development", "{Research and Development}"),
    ("Data AND Systems", "{Data AND Systems}"),
    ("Anderson, Anne", "Anderson, Anne"),
    ("A & B, C, D, E_1", r"{A \& B, C, D, E\_1}"),
])
def test_bibtex_ambiguous_authors_are_literal_only_in_the_export(name, serialized):
    authors = ["First Author", name, "Last Author"]
    source = {"id": "item", "title": "A & B", "authors": authors.copy(), "year": 2025}
    sources = {"item": source}
    key = _bib_key("item")
    bib = _bibliography(sources, sources)
    assert bib.splitlines()[:4] == [
        "@misc{" + key + ",",
        r"  title = {A \& B},",
        "  author = {First Author and " + serialized + " and Last Author},",
        "  year = {2025},",
    ]
    packet = reference_packet(r"\cite{" + key + "}", bib, sources)
    assert packet["cited_keys"] == [key]
    assert packet["retrieved_records"][key]["authors"] == authors
    assert source["authors"] == authors


def test_empty_names_do_not_create_spurious_bibtex_separators():
    source = {"title": "Anonymous", "authors": ["", "  "]}
    assert "author =" not in _bibliography({"x": source}, ["x"])
    source["authors"].append("A. Name")
    assert "  author = {A. Name}," in _bibliography({"x": source}, ["x"])
