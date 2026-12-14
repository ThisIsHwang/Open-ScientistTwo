"""Run the pinned PaperOrchestra literature writer with ScientistTwo retrieval.

The outline is the only writer request before discovery. Resolve its public
terms on the controller thread, then commit a new source ledger before any
prose is requested. The agent receives stable bibliography keys from that
ledger. It never constructs a Gemini client or makes independent HTTP calls.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
import tempfile

from ...research.manuscript import _bib_key, _source_verification
from ...store import IntegrityError, canonical, digest
from .evidence import _CITE, export_evidence_bundle, verified_abstract
from .runtime import (
    UPSTREAM_REVISION,
    RuntimeConfig,
    _Abort,
    _Runtime,
    compatible_template,
    verify_upstream,
    write_outline,
)

MAX_QUERIES = 8
MAX_PAPERS = 16
MAX_PER_QUERY = 4


def _agent(runtime, materials, writeup, output, *, papers=()):
    """Use the upstream planning, citation injection, synthesis and file writer."""
    module = runtime.load("methods.agents.literature_review_agent")

    class RetrievedPaper(module.PaperData):
        # The configured discovery service does not report citation counts.
        citation_count: int | None = None

    class ControllerLiteratureAgent(module.HybridLiteratureAgent):
        def _execute_tasks_in_parallel(self, tasks, outline, registry, processed, cutoff):
            # Discovery already ran from this exact outline, before the ledger
            # was sealed. Do not start threads or retry network requests here.
            for paper in papers:
                item = RetrievedPaper(**paper)
                registry[item.citation_key] = item

        def _generate_bibtex(self, papers):
            return (materials / "references.bib").read_text()

        def _inject_citations_into_outline(self, outline, registry):
            result = super()._inject_citations_into_outline(outline, registry)
            # Upstream uses list(set(...)) for these keys. Pin their order for
            # cache replay across processes with different Python hash seeds.
            intro = result["intro_related_work_plan"]["introduction_strategy"]
            intro["citation_candidates"] = sorted(intro["citation_candidates"])
            return result

    return ControllerLiteratureAgent(
        idea_path=str(materials / "idea_sparse.md"),
        experimental_log_path=str(materials / "experimental_log.md"),
        latex_template_path=str(writeup / "template.tex"),
        conference_guidelines_path=str(writeup / "guidelines.md"),
        output_dir=str(output),
        model_name=runtime.config.model_name,
        max_workers=1,
    )


def public_tasks(tasks):
    """Bound public searches and never forward the agent's private context."""
    seen = set()
    first, later, sections = [], [], set()
    for task in tasks:
        value = task.get("focus")
        if not isinstance(value, str) or not value.strip():
            continue
        # Reject links, paths, e-mail addresses, document fragments, hashes,
        # special search operators and credential-like strings.
        if (
            len(value) > 220
            or re.search(
                r"[\\/@=<>\n\r`{}]|[a-f0-9]{24,}|\b(?:token|secret|password|key)\s*:", value, re.I
            )
            or re.search(r"\b(?:sk-|ghp_|github_pat_|AKIA)[\w-]+", value)
        ):
            continue
        query = " ".join(re.findall(r"[\w-]+", value)[:24])
        if not query or query.casefold() in seen:
            continue
        seen.add(query.casefold())
        section = task["section"]
        if not isinstance(section, str):
            raise ValueError("Invalid search section in outline")
        (later if section in sections else first).append((section, query))
        sections.add(section)
    # Give each topic a turn before repeated searches on the same section.
    yield from (first + later)[:MAX_QUERIES]


def discover(controller, tasks, cutoff):
    """Select only real, dated, retrieval-backed abstract passages."""
    from ...research.paper import EvidenceUnavailable

    sources = {row["id"]: row for row in controller.sources}
    chosen, searches, titles = {}, [], set()
    year = date.fromisoformat(cutoff).year
    for section, query in public_tasks(tasks):
        bundle = controller.paper_search(query, count=MAX_PER_QUERY, minimum=0)
        searches.append(
            {
                "section": section,
                "query": query,
                "operation_key": bundle["provenance"]["operation_key"],
            }
        )
        for row in bundle["sources"]:
            sid = row["id"]
            source = sources.get(sid, row)
            title = " ".join(source["title"].casefold().split())
            if (
                sid in chosen
                or not title
                or title in titles
                or not source.get("year")
                or source["year"] > year
            ):
                continue
            verification = _source_verification(controller.store, {sid: source})[sid]
            if not verified_abstract(source, verification):
                continue
            sources[sid] = source
            chosen[sid] = {"section": section, "query": query}
            titles.add(title)
            if len(chosen) == MAX_PAPERS:
                break
        if len(chosen) == MAX_PAPERS:
            break
    if not chosen:
        raise EvidenceUnavailable("Outline discovery produced no verified scholarly abstracts")
    controller.sources[:] = sources.values()
    return {
        "cutoff": cutoff,
        "provider": controller.config.workflow.paper.search_provider,
        "searches": searches,
        "papers": chosen,
    }


def prepare_literature(controller, key, best, ledger):
    """Obtain the official outline before freezing the final manuscript ledger."""
    from .controller_writer import ControllerTransport

    cfg, store = controller.config, controller.store
    workflow = cfg.workflow
    if not (controller.allow_network_literature and workflow.network_literature):
        raise ValueError("Hybrid literature requires authorized literature access")
    if workflow.paperorchestra_max_calls < 3:
        raise ValueError("Hybrid drafting requires outline, literature and section calls")
    root = Path(workflow.paperorchestra_root)
    verify_upstream(root)
    cutoff = workflow.paper.review_cutoff
    idea = best.get("idea", {})
    transport = ControllerTransport(controller, key, ledger, None)
    config = RuntimeConfig(
        model_name=cfg.model,
        max_model_calls=workflow.paperorchestra_max_calls,
        max_tokens=min(cfg.token_stop_threshold, 2_000_000),
        timeout_seconds=min(controller.budget.remaining(), 14_400),
        allow_live=not controller.backend.synthetic,
    )
    with tempfile.TemporaryDirectory(dir=store.root) as tmp:
        out = Path(tmp)
        materials = out / "materials"
        export_evidence_bundle(
            store,
            materials,
            ledger=ledger,
            upstream_revision=UPSTREAM_REVISION,
            title=idea.get("title") or "Evidence-grounded research manuscript",
            hypothesis=idea.get("hypothesis")
            or "Report the recorded development experiments and their limits.",
        )
        for name in ("template.tex", "guidelines.md"):
            data = (root / "templates/iclr2025" / name).read_bytes()
            (out / name).write_bytes(
                compatible_template(data)[0] if name == "template.tex" else data
            )
        runtime = _Runtime(root, out, transport, None, config)
        runtime.setup_modules()
        try:
            outline = write_outline(runtime, materials, out, out / "outline.json", cutoff=cutoff)
            plan = outline.get("intro_related_work_plan", {})
            if not (
                isinstance(plan.get("introduction_strategy"), dict)
                and isinstance(plan.get("related_work_strategy"), dict)
            ):
                raise ValueError("Outline must include Introduction and Related Work strategies")
            agent = _agent(runtime, materials, out, out)
            tasks = agent._collect_search_tasks(outline)
        except _Abort as error:
            if transport.error is not None:
                raise transport.error
            raise ValueError(str(error)) from error
        except (TypeError, AttributeError, KeyError) as error:
            raise ValueError("Malformed PaperOrchestra literature plan") from error
        if len(runtime.calls) != 1 or runtime.calls[0]["status"] != "completed":
            raise IntegrityError("Incomplete PaperOrchestra outline")
        record = runtime.calls[0]
        plan = discover(controller, tasks, cutoff)
        plan.update(
            outline_sha256=digest(canonical(outline)),
            prompt_sha256=digest(record["prompt"].encode()),
            outline_call_ref=store.put_json(record, "paperorchestra-outline-call"),
            outline_ledger_ref=store.put_json(ledger, "paperorchestra-outline-ledger"),
        )
    ref = store.put_json(plan, "paperorchestra-literature-plan")
    name = "paperorchestra-literature/" + key
    if store.get(name) not in (None, ref):
        raise IntegrityError("Literature plan changed during replay")
    store.set(name, ref)
    return ref


def replay_outline(store, key, request, plan, synthetic):
    """Replay exactly the committed outline and charge its tokens once in the runtime."""
    from .runtime import ModelResponse

    record = store.json(plan["outline_call_ref"])
    original = store.json(store.get("request/" + key))
    result = store.cached("live-agent/" + key, original)
    if (
        not result
        or original["role"] != "paperorchestra_model"
        or original["inputs"]["upstream_role"] != "outline"
        or record["status"] != "completed"
        or record["role"] != "outline"
        or record["synthetic"] != synthetic
        or result["synthetic"] != synthetic
        or result["model"] != request.model_name
        or request.role != "outline"
        or request.media
        or request.response_kind != "json"
        or record["prompt"] != request.prompt
        or digest(request.prompt.encode()) != plan["prompt_sha256"]
        or record["raw_response"] != result["payload"]["output"]
        or record["observed_tokens"]
        != sum(result["usage"].get(k, 0) for k in ("input_tokens", "output_tokens"))
    ):
        raise IntegrityError("Outline is not bound to the committed model response")
    return ModelResponse(record["raw_response"], record["observed_tokens"], request.model_name)


def _sections(text):
    matches = list(re.finditer(r"(?m)^\s*\\section\s*\{([^{}]+)\}", text))
    if [m[1].strip() for m in matches[:3]] != ["Introduction", "Related Work", "Methodology"]:
        raise ValueError("Expected Introduction, Related Work and Methodology in template order")
    return matches


def merge_sections(template, written, keys):
    """Accept just the two reviewed section bodies and keep the template intact."""
    old, new = _sections(template), _sections(written)
    sections = []
    for i in (0, 1):
        body = written[new[i].end() : new[i + 1].start()].strip()
        visible = re.sub(r"(?m)(?<!\\)%.*$", "", body)
        visible = re.sub(r"\\label\{[^}]+\}", "", visible).strip()
        if not visible or "Introduction here." in visible or "Related work here." in visible:
            raise ValueError("Literature writer left an empty section")
        sections.append(body)
    combined = "\n".join(sections)
    cite = {
        key.strip()
        for group in _CITE.findall(re.sub(r"(?m)(?<!\\)%.*$", "", combined))
        for key in group.split(",")
    }
    if not cite or not cite.issubset(keys):
        raise ValueError("Missing or unknown literature citations")
    result = template
    for i in (1, 0):
        result = (
            result[: old[i].end()]
            + "\n"
            + sections[i]
            + "\n\n"
            + result[old[i + 1].start() :].lstrip()
        )
    return result, sorted(cite)


def write_literature(runtime, materials, writeup, outline_path, output, plan):
    """Run HybridLiteratureAgent and pass its amended outline and TeX to the section writer."""
    outline = json.loads(outline_path.read_bytes())
    if digest(canonical(outline)) != plan["outline_sha256"]:
        raise ValueError("Literature search and writer outline differ")
    ledger = json.loads((materials / "evidence_ledger.json").read_bytes())
    records = []
    for sid, task in plan["papers"].items():
        source = ledger["sources"][sid]
        abstract = verified_abstract(source, ledger["source_verification"][sid])
        if not abstract:
            raise ValueError("Unverified paper in literature plan")
        records.append(
            dict(
                citation_key=_bib_key(sid),
                title=source["title"],
                authors=source["authors"],
                year=source["year"],
                abstract=abstract,
                venue=source.get("venue") or "unspecified",
                found_in_section=task["section"],
                reason=task["query"],
            )
        )
    if not records:
        raise ValueError("Empty literature registry")
    agent = _agent(runtime, materials, writeup, output, papers=records)
    agent.run(outline_path=str(outline_path), cutoff_date=plan["cutoff"])
    template = writeup / "template.tex"
    updated = output / "updated_template.tex"
    keys = {v["citation_key"] for v in records}
    merged, cited = merge_sections(template.read_text(), updated.read_text(), keys)
    updated.write_text(merged)
    template.write_text(merged)
    outline_path.write_bytes((output / "outline_v1.json").read_bytes())
    return {
        "provider": plan["provider"],
        "cutoff": plan["cutoff"],
        "searches": plan["searches"],
        "outline_sha256": plan["outline_sha256"],
        "registry": sorted(keys),
        "cited": cited,
        "template_sha256": digest(merged.encode()),
    }
