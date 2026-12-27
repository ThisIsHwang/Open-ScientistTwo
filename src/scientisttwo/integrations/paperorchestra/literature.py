"""Run the pinned PaperOrchestra literature writer with ScientistTwo retrieval.

The official outline starts literature discovery and synthesis alongside the
figure agent. Only the controller dispatches model requests. The section writer
receives both branches after their sealed responses have been checked.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import date
import json
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event
import time
from types import SimpleNamespace

from ...research.manuscript import _bib_key, _source_index, _source_verification
from ...store import IntegrityError, Store, canonical, digest
from .citations import citation_keys, without_comments
from .evidence import export_evidence_bundle, verified_abstract
from .runtime import (
    UPSTREAM_REVISION,
    RuntimeConfig,
    WriteupFailure,
    _Abort,
    _OutputAbort,
    _Runtime,
    compatible_template,
    verify_upstream,
    write_outline,
)

# Frozen legacy manifests only.
MAX_QUERIES = 8
MAX_PAPERS = 16
MAX_PER_QUERY = 4

# methods/prompts/outline_agent.py and methods/agents/literature_review_agent.py
# specify section-level goals, 10–15 per exploration and one per targeted hint.
_SECTION_GOALS = {"introduction": (10, 20), "related_work": (30, 50)}
_QUERY_LIMITS = {"exploration": 15, "targeted": 1}


def _agent(runtime, materials, writeup, output, *, papers=()):
    """Use the upstream planning, citation injection, synthesis and file writer."""
    module = runtime.load("methods.agents.literature_review_agent")

    class RetrievedPaper(module.PaperData):
        # Some verified sources have no citation count.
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
        # Both official drivers pass 3. The candidate pool is independently
        # sized by HybridLiteratureAgent._execute_tasks_in_parallel.
        max_workers=3,
    )


def _queries(tasks, *, outline_policy):
    """Send public focus terms only, never the private task context."""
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
        section = task["section"]
        if not isinstance(section, str):
            raise WriteupFailure("Invalid search section in outline")
        kind = task.get("search_type", "exploration")
        if outline_policy and kind not in _QUERY_LIMITS:
            raise WriteupFailure("Unknown PaperOrchestra search type")
        if outline_policy and kind == "targeted":
            # The official outline requests either Author (Exact Paper Title)
            # or "research paper or technical report introducing 'Name'".
            hint = re.fullmatch(r".+?\s+\(([^()]+)\)", value.strip()) or re.fullmatch(
                r"(?:research paper(?: or technical report)?|technical report) introducing (.+)",
                value.strip(), re.I,
            )
            if hint:
                value = hint[1]
        query = " ".join(re.findall(r"[\w-]+", value)[:24])
        if outline_policy and any(len(t) > 60 for t in query.split()):
            continue
        identity = (section, task["focus"]) if outline_policy else query.casefold()
        if not query or identity in seen:
            continue
        seen.add(identity)
        if outline_policy:
            # Preserve the driver's Introduction, Related Work, then targeted
            # task order. Identical public HTTP requests still share one receipt.
            yield section, query, kind
            continue
        (later if section in sections else first).append((section, query, kind))
        sections.add(section)
    # Give each topic a turn before repeated searches on the same section.
    yield from first + later


def public_tasks(tasks):
    """Legacy eight-query presentation retained for frozen profiles."""
    for i, (section, query, _) in enumerate(_queries(tasks, outline_policy=False)):
        if i == MAX_QUERIES:
            break
        yield section, query


def _index_config(controller, kind):
    from ...research.literature import LiteratureConfig, NetworkDisabledError

    controller.budget.remaining()
    if not controller.store.get("research_local_sources"):
        raise IntegrityError("Missing original literature snapshot")
    if not controller.allow_network_literature:
        raise NetworkDisabledError("Configured network literature providers require allow_network=True")
    config = LiteratureConfig.model_validate({
        **controller.config.workflow.literature,
        "max_sources": _QUERY_LIMITS[kind],
        "max_results_per_provider": _QUERY_LIMITS[kind],
        # The upstream discovery loop permits three attempts including the first.
        "max_retries": controller.config.workflow.literature.get("max_retries", 2),
    })
    if config.providers != ["openalex_s2"]:
        raise IntegrityError("Writer indexes differ from the declared literature provider")
    return config


def _prefetch_candidates(controller, queries, cutoff):
    """Pool candidate requests, then recover their committed completion order."""
    from datetime import timedelta
    from threading import Lock
    from ...live.runtime import LiveBudgetExhausted
    from ...research.literature import _Requests, public_transport
    from ...research.scholarpeer.indexes import openalex_url

    last_day = date.fromisoformat(cutoff) - timedelta(days=1)
    pages, owners = {}, {}
    for task in queries:
        _, query, kind = task
        config = _index_config(controller, kind)
        url = openalex_url(query, last_day, config.max_results_per_provider, candidates=True)
        pages[url] = config
        owners.setdefault(url, []).append(task)
    root = controller.store.root
    deadline = time.monotonic() + controller.budget.remaining()
    transport = controller.literature_transport or public_transport
    admission = Lock()

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise LiveBudgetExhausted("PaperOrchestra candidate search deadline reached")
        return seconds

    def fetch(url):
        remaining()
        with closing(Store(root)) as store:
            client = _Requests(store, pages[url], transport, remaining=remaining)
            receipt = client.get(url, admission=admission, retry_empty_openalex=True)
            if receipt["status"] == "unknown_completion":
                raise ValueError("Uncommitted literature request")
            # A cache hit on resume finishes immediately. Use the order in
            # which the original worker replies were committed, including any
            # replies preceding an interruption, instead of today's timing.
            order = store.db.execute("SELECT rowid FROM calls WHERE key=?",
                                     (receipt["key"],)).fetchone()[0]
            return order, url, client.waited

    with ThreadPoolExecutor(max_workers=10) as workers:
        completed = sorted(workers.map(fetch, pages))
    return [(task, waited if i == 0 else 0.0)
            for _, url, waited in completed for i, task in enumerate(owners[url])]


def _index_search(controller, query, kind, cutoff, prior_wait=0.0):
    from ...research.literature import retrieve_literature

    config = _index_config(controller, kind)
    frozen = controller.store.get("research_local_sources")
    return retrieve_literature(
        controller.store, config, f"paperorchestra-v2:{kind} {query} before:{cutoff}",
        controller.store.json(frozen), allow_network=controller.allow_network_literature,
        transport=controller.literature_transport, remaining=controller.budget.remaining,
        prior_wait=prior_wait,
    )


def _s2_metadata(store, source):
    """Recover optional bibliographic fields from the same committed S2 hit."""
    aliases = {a[3:] for a in source.get("aliases", []) if a.startswith("s2:")}
    if source.get("provider") != "semantic_scholar":
        raise IntegrityError("Writer source is missing its Semantic Scholar match")
    paper_id = next(iter(aliases), None)
    for row in json.loads(store.read(source["content_ref"]))["data"]:
        if (not isinstance(row, dict) or (paper_id and row.get("paperId") != paper_id)
                or not isinstance(row.get("title"), str) or row["title"].strip() != source["title"]):
            continue
        metadata = {"s2_id": paper_id}
        if isinstance(row.get("venue"), str) and row["venue"].strip():
            metadata["venue"] = row["venue"]
        elif source.get("arxiv_id"):
            metadata["venue"] = "arXiv"
        if type(row.get("citationCount")) is int and row["citationCount"] >= 0:
            metadata["citation_count"] = row["citationCount"]
        if row.get("publicationDate"):
            metadata["publication_date"] = row["publicationDate"]
        journal = row.get("journal")
        if isinstance(journal, dict):
            for name, field in (("name", "journal"), ("volume", "volume"), ("pages", "pages")):
                if isinstance(journal.get(name), str):
                    metadata[field] = journal[name]
        return metadata
    raise IntegrityError("Semantic Scholar ID missing from the recorded index response")


def _discover_outline(controller, tasks, cutoff):
    from ...research.paper import EvidenceUnavailable
    from ...research.scholarpeer.search import normalize

    provider = controller.config.workflow.paper.search_provider
    year = date.fromisoformat(cutoff).year
    sources = {row["id"]: row for row in controller.sources}
    chosen, searches, seen = {}, [], set()
    counts = {"targeted": 0, "introduction": 0, "related_work": 0}
    queries = list(_queries(tasks, outline_policy=True))
    ordered = (_prefetch_candidates(controller, queries, cutoff)
               if provider == "openalex_s2" else [(task, 0.0) for task in queries])
    for (section, query, kind), waited in ordered:
        group = "targeted" if kind == "targeted" else (
            "introduction" if section == "Introduction" else "related_work"
        )
        bundle = (
            _index_search(controller, query, kind, cutoff, waited)
            if provider == "openalex_s2"
            else controller.paper_search(query, count=_QUERY_LIMITS[kind], minimum=0)
        )
        search = {
            "section": section, "query": query, "search_type": kind,
            "operation_key": bundle["provenance"]["operation_key"],
            "status": bundle["status"], "returned": len(bundle["sources"]),
        }
        searches.append(search)
        for source in bundle["sources"][:_QUERY_LIMITS[kind]]:
            sid = source["id"]
            title = normalize(source["title"])
            identities = {sid, *source.get("aliases", []), "title:" + title}
            if source.get("doi"):
                identities.add("doi:" + source["doi"])
            if (not title or identities & seen or not source.get("year")
                    or source["year"] > year):
                continue
            proof = _source_verification(controller.store, {sid: source})[sid]
            if not verified_abstract(source, proof):
                continue
            info = _s2_metadata(controller.store, source) if provider == "openalex_s2" else {}
            sources[sid] = source
            chosen[sid] = {"section": section, "query": query, **info}
            seen.update(identities)
            counts[group] += 1
    if not chosen:
        raise EvidenceUnavailable("Outline discovery produced no verified scholarly abstracts")
    controller.sources[:] = sources.values()
    return {
        "cutoff": cutoff, "provider": provider, "discovery": "outline",
        "searches": searches, "papers": chosen, "paper_order": list(chosen),
        "selected_by_section": counts,
        "section_goals": {k: list(v) for k, v in _SECTION_GOALS.items()},
        "prompt_minimum_citations": int(len(chosen) * 0.9),
    }


def discover(controller, tasks, cutoff):
    """Select only real, dated, retrieval-backed abstract passages."""
    from ...research.paper import EvidenceUnavailable

    workflow = getattr(getattr(controller, "config", None), "workflow", None)
    if getattr(workflow, "paperorchestra_discovery", "legacy") == "outline":
        return _discover_outline(controller, tasks, cutoff)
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


def _parallel_discovery(controller, tasks, cutoff, render, runtime, idea):
    """Run both agents in parallel with a single owner for paid model calls.

    A literature worker owns its SQLite connection and staging tree. It submits
    exactly one model request. The controller serves it between figure calls or
    at the join, so CLI attachments and budget reservations never race. A stable
    operation key makes resume independent of search and rendering latency.
    """
    from .controller_writer import ControllerTransport
    from ...live.runtime import LiveBudgetExhausted
    from ...research.literature import public_transport

    stop = Event()
    deadline = time.monotonic() + controller.budget.remaining()
    send = controller.literature_transport or public_transport
    root = controller.store.root
    sources = list(controller.sources)
    config = controller.config
    authorized = controller.allow_network_literature

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0 or stop.is_set():
            raise LiveBudgetExhausted("PaperOrchestra index discovery stopped")
        return seconds

    def fetch(url, *, timeout, max_bytes):
        return send(url, timeout=min(remaining(), timeout), max_bytes=max_bytes)

    # Preserve the caller's explicit quota guard across the worker adapter.
    from inspect import getattr_static
    if getattr_static(send, "preflight", None) is not None:
        fetch.preflight = send.preflight

    pending, response = Future(), Future()
    transport = runtime.transport
    output = runtime.output
    outline_hash = digest(canonical(json.loads((output / "outline.json").read_bytes())))

    class Synthesis:
        synthetic = transport.synthetic
        # The worker and the replay must seal the same model and reasoning effort.
        model_for_role = transport.model_for_role
        effort_for_role = transport.effort_for_role

        def __call__(self, request):
            if pending.done() or request.role != "literature_review" or request.media:
                raise IntegrityError("Unexpected parallel literature call")
            pending.set_result((request, self.ledger))
            return response.result()

    def search_and_write():
        with closing(Store(root)) as index_store:
            view = SimpleNamespace(
                store=index_store, config=config, sources=sources, literature_transport=fetch,
                budget=SimpleNamespace(remaining=remaining), allow_network_literature=authorized,
            )
            plan = json.loads(canonical(discover(view, tasks, cutoff)))
            plan["outline_sha256"] = outline_hash
            remaining()
            writeup = output / "literature_staging"
            writeup.mkdir()
            for name in ("outline.json", "template.tex", "guidelines.md"):
                shutil.copyfile(output / name, writeup / name)
            sender = Synthesis()
            verified = _source_index(sources)
            sender.ledger = dict(transport.ledger, sources=verified,
                                 source_verification=_source_verification(index_store, verified))
            materials = writeup / "materials"
            _export_materials(index_store, materials, sender.ledger, idea, True)
            worker = _Runtime(runtime.root, writeup, sender, None, runtime.config,
                              started=runtime.started, phase="literature_review")
            worker.setup_modules()
            artifacts = writeup / "literature_agent_output"
            artifacts.mkdir()
            summary = write_literature(worker, materials, writeup, writeup / "outline.json",
                                       artifacts, plan)
            if len(worker.calls) != 1 or worker.calls[0]["status"] != "completed":
                raise IntegrityError("Missing parallel literature synthesis")
            plan["synthesis"] = {
                "call_ref": index_store.put_json(worker.calls[0], "paperorchestra-literature-call"),
                "prompt_sha256": digest(worker.calls[0]["prompt"].encode()),
                "ledger_sha256": digest(canonical(sender.ledger)),
                "summary_sha256": digest(canonical(summary)),
            }
            return plan

    def dispatch(*, upcoming=0):
        if job.done():
            job.result()  # propagate an early discovery or synthesis error
        if pending.done() and not response.done():
            request, ledger = pending.result()
            remaining()
            if len(runtime.calls) + upcoming + 1 > runtime.config.max_model_calls:
                raise _Abort("PaperOrchestra model-call budget exhausted")
            channel = ControllerTransport(controller, transport.key, ledger, None,
                                          parallel_synthesis=True)
            response.set_result(channel(request))
        if response.done():
            if len(runtime.calls) + upcoming + 1 > runtime.config.max_model_calls:
                raise _Abort("PaperOrchestra model-call budget exhausted")
            if (runtime.config.max_tokens is not None
                    and runtime.observed_tokens + response.result().observed_tokens >= runtime.config.max_tokens):
                raise _Abort("PaperOrchestra observed-token budget exhausted")

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="paperorchestra-literature") as pool:
        job = pool.submit(search_and_write)
        transport.before_dispatch = dispatch
        try:
            plotting_ref = render()
            wait((pending, job), return_when=FIRST_COMPLETED)
            dispatch()
            plan = job.result()
        finally:
            transport.before_dispatch = None
            stop.set()
            response.cancel()  # also unblocks a late request if the figure agent failed
    controller.budget.remaining()
    controller.sources[:] = sources
    return plan, plotting_ref


def _export_materials(store, materials, ledger, idea, outline_discovery):
    export_evidence_bundle(
        store, materials, ledger=ledger, outline_discovery=outline_discovery,
        upstream_revision=UPSTREAM_REVISION,
        title=idea.get("title") or "Evidence-grounded research manuscript",
        hypothesis=idea.get("hypothesis") or "Report the recorded development experiments and their limits.",
    )


def prepare_literature(controller, key, best, ledger):
    """Obtain the official outline before freezing the final manuscript ledger."""
    from .controller_writer import ControllerTransport

    cfg, store = controller.config, controller.store
    workflow = cfg.workflow
    if not (controller.allow_network_literature and workflow.network_literature):
        from ...research.literature import NetworkDisabledError
        raise NetworkDisabledError("Hybrid literature requires authorized literature access")
    if (workflow.paperorchestra_max_calls or cfg.max_calls) < 3:
        raise ValueError("Hybrid drafting requires outline, literature and section calls")
    root = Path(workflow.paperorchestra_root)
    verify_upstream(root)
    cutoff = workflow.paper.review_cutoff
    idea = best.get("idea", {})
    transport = ControllerTransport(controller, key, ledger, None)
    config = RuntimeConfig.from_controller(controller)
    with tempfile.TemporaryDirectory(dir=store.root) as tmp:
        out = Path(tmp)
        materials = out / "materials"
        _export_materials(store, materials, ledger, idea,
                          getattr(workflow, "paperorchestra_discovery", "legacy") == "outline")
        for name in ("template.tex", "guidelines.md"):
            data = (root / "templates/iclr2025" / name).read_bytes()
            (out / name).write_bytes(
                compatible_template(data)[0] if name == "template.tex" else data
            )
        runtime = _Runtime(root, out, transport, None, config)
        runtime.setup_modules()
        try:
            outline = write_outline(runtime, materials, out, out / "outline.json", cutoff=cutoff)
            plan = outline.get("intro_related_work_plan") if isinstance(outline, dict) else None
            if not (
                isinstance(plan, dict)
                and isinstance(plan.get("introduction_strategy"), dict)
                and isinstance(plan.get("related_work_strategy"), dict)
            ):
                raise WriteupFailure("Outline must include Introduction and Related Work strategies")
            if len(runtime.calls) != 1 or runtime.calls[0]["status"] != "completed":
                raise IntegrityError("Incomplete PaperOrchestra outline")
            agent = _agent(runtime, materials, out, out)
            try:
                tasks = agent._collect_search_tasks(outline)
            except (TypeError, AttributeError, KeyError) as error:
                raise WriteupFailure("Malformed PaperOrchestra literature plan") from error
            plan = plotting_ref = None
            if getattr(workflow, "paperorchestra_plotting", "supplied") == "paperbanana":
                from .plotting import prepare_plots

                def render():
                    return prepare_plots(runtime, materials, out, out / "outline.json")

                if (workflow.paperorchestra_discovery == "outline"
                        and workflow.paper.search_provider == "openalex_s2"):
                    plan, plotting_ref = _parallel_discovery(
                        controller, tasks, cutoff, render, runtime, idea)
                else:
                    # Interactive and legacy providers can require a controller-thread handoff.
                    plotting_ref = render()
        except _Abort as error:
            if transport.error is not None and not isinstance(transport.error, _Abort):
                raise transport.error
            if isinstance(error, _OutputAbort):
                raise WriteupFailure(str(error)) from error
            raise ValueError(str(error)) from error
        except (TypeError, AttributeError, KeyError) as error:
            raise ValueError("Malformed PaperOrchestra literature plan") from error
        record = runtime.calls[0]
        if plan is None:
            plan = discover(controller, tasks, cutoff)
        if plotting_ref:
            plan["plotting_ref"] = plotting_ref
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


def replay_outline(store, key, request, plan, synthetic, *, expected_effort=None):
    """Replay exactly the committed outline and charge its tokens once in the runtime."""
    # Discovery can add sources to the final ledger. Bind this request to
    # the pre-discovery evidence actually presented to the outline agent.
    if not plan.get("outline_ledger_ref"):
        raise IntegrityError("Missing committed outline evidence")
    return _replay(store, key, request, synthetic, plan["outline_call_ref"], "outline",
                   "json", plan["prompt_sha256"], store.json(plan["outline_ledger_ref"]),
                   expected_effort)


def replay_synthesis(store, key, request, plan, synthetic, ledger, *, expected_effort=None):
    proof = plan["synthesis"]
    if digest(canonical(ledger)) != proof["ledger_sha256"]:
        raise IntegrityError("Parallel synthesis used different manuscript evidence")
    return _replay(store, key, request, synthetic, proof["call_ref"], "literature_review",
                   "latex", proof["prompt_sha256"], ledger, expected_effort)


def _replay(store, key, request, synthetic, ref, role, kind, prompt_sha256, ledger, expected_effort):
    from .controller_writer import authoritative_evidence_inventory
    from .runtime import ModelResponse

    record = store.json(ref)
    ref = store.get("request/" + key)
    if not ref:
        raise IntegrityError("Missing committed writing request")
    original = store.json(ref)
    result = store.cached("live-agent/" + key, original)
    inventory = original["inputs"].get("evidence_inventory")
    receipt = store.get("paperorchestra-evidence-inventory/" + key)
    proof = store.json(receipt) if receipt else {}
    if proof.get("delivery") == "audit_only":
        if ("evidence_inventory" in original["inputs"] or proof["upstream_role"] != role
                or proof["upstream_prompt_sha256"] != prompt_sha256):
            raise IntegrityError("Inconsistent audit-only writer receipt")
        inventory = proof["inventory"]
    if (
        not result
        or original["role"] != "paperorchestra_model"
        or original["model"] != request.model_name
        or original["inputs"]["upstream_role"] != role
        or original["inputs"]["response_kind"] != kind
        or inventory != authoritative_evidence_inventory(ledger)
        or record["index"] != 1
        or record["status"] != "completed"
        or record["role"] != role
        or record.get("model_name") != request.model_name
        or record.get("response_model_name") != request.model_name
        or record.get("reasoning_effort") != expected_effort
        or record["synthetic"] != synthetic
        or result["synthetic"] != synthetic
        or result["model"] != request.model_name
        or request.role != role
        or original["inputs"]["prompt"] != request.prompt
        or record["response_kind"] != kind
        or record["media"] or original["inputs"]["media"]
        or request.media
        or request.response_kind != kind
        or record["prompt"] != request.prompt
        or digest(request.prompt.encode()) != prompt_sha256
        or record["raw_response"] != result["payload"]["output"]
        or record["observed_tokens"]
        != sum(result["usage"].get(k, 0) for k in ("input_tokens", "output_tokens"))
    ):
        raise IntegrityError(f"{role.title()} is not bound to the committed model response")
    return ModelResponse(record["raw_response"], record["observed_tokens"], request.model_name)


def _sections(text):
    matches = list(re.finditer(r"(?m)^\s*\\section\s*\{([^{}]+)\}", text))
    if [m[1].strip() for m in matches[:3]] != ["Introduction", "Related Work", "Methodology"]:
        raise WriteupFailure("Expected Introduction, Related Work and Methodology in template order")
    return matches


def merge_sections(template, written, keys):
    """Accept just the two reviewed section bodies and keep the template intact."""
    old, new = _sections(template), _sections(written)
    sections = []
    for i in (0, 1):
        body = written[new[i].end() : new[i + 1].start()].strip()
        visible = without_comments(body)
        visible = re.sub(r"\\label\{[^}]+\}", "", visible).strip()
        if not visible or "Introduction here." in visible or "Related work here." in visible:
            raise WriteupFailure("Literature writer left an empty section")
        sections.append(body)
    combined = "\n".join(sections)
    cite = citation_keys(combined, keys, inline_only=True)
    if not cite or not citation_keys(combined, keys).issubset(keys):
        raise WriteupFailure("Missing or unknown literature citations")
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


def write_literature(runtime, materials, writeup, outline_path, output, plan, *, publish=True):
    """Run HybridLiteratureAgent and pass its amended outline and TeX to the section writer."""
    outline = json.loads(outline_path.read_bytes())
    if digest(canonical(outline)) != plan["outline_sha256"]:
        raise ValueError("Literature search and writer outline differ")
    ledger = json.loads((materials / "evidence_ledger.json").read_bytes())
    records = []
    outline_policy = plan.get("discovery") == "outline"
    # Canonical JSON sorts object keys. Keep the first accepted occurrence
    # of each publication in discovery order across staging and replay.
    order = plan.get("paper_order", list(plan["papers"]))
    if len(order) != len(plan["papers"]) or set(order) != set(plan["papers"]):
        raise IntegrityError("Literature registry order differs from its verified papers")
    for sid in order:
        task = plan["papers"][sid]
        source = ledger["sources"][sid]
        abstract = verified_abstract(source, ledger["source_verification"][sid])
        if not abstract:
            raise ValueError("Unverified paper in literature plan")
        # Match the pinned agent's abstract presentation limit. The ledger
        # retains the original verified passages in full.
        if outline_policy and len(abstract) > 1500:
            abstract = abstract[:1500] + "... [Truncated]"
        records.append(
            dict(
                citation_key=_bib_key(sid),
                title=source["title"],
                authors=source["authors"],
                year=source["year"],
                abstract=abstract,
                venue=task.get("venue") or source.get("venue") or "unspecified",
                **{name: task[name] for name in (
                    "citation_count", "publication_date", "journal", "volume", "pages"
                ) if name in task},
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
    written = updated.read_text()
    # Validate the required sections against the registry. The driver passes
    # the upstream writer's complete template to SectionWritingAgent verbatim.
    _, cited = merge_sections(template.read_text(), written, keys)
    if publish:
        template.write_bytes(updated.read_bytes())
        outline_path.write_bytes((output / "outline_v1.json").read_bytes())
    summary = {
        "provider": plan["provider"],
        "cutoff": plan["cutoff"],
        "searches": plan["searches"],
        "outline_sha256": plan["outline_sha256"],
        "registry": sorted(keys),
        "cited": cited,
        **({
            "discovery": "outline",
            "selected_by_section": plan["selected_by_section"],
            "section_goals": plan["section_goals"],
            "prompt_minimum_citations": plan["prompt_minimum_citations"],
            "meets_prompt_minimum": len(cited) >= plan["prompt_minimum_citations"],
            "meets_paper_90_percent": 10 * len(cited) >= 9 * len(keys),
        } if outline_policy else {}),
        "template_sha256": digest(updated.read_bytes()),
    }
    if proof := plan.get("synthesis"):
        if digest(canonical(summary)) != proof["summary_sha256"]:
            raise IntegrityError("Parallel literature sections differ from replay")
        summary["parallel_synthesis"] = proof
    return summary
