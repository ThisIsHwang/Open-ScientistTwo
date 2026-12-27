"""PaperOrchestra plotting bridge. Only the isolated worker executes generated Python.

Figure prompt construction adapts PaperOrchestra utils/paper_banana_utils.py
(Copyright 2026 Google LLC, Apache-2.0) to the controller's text and image transport.
"""
from __future__ import annotations

import ast
import base64
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from copy import copy
import json
from pathlib import Path
from queue import SimpleQueue
import re
from threading import Lock, local
import time
from types import ModuleType

from ...process import run_process
from ...research import diagram
from ...research.paper_tools import plot_source
from ...store import IntegrityError, canonical, digest, file_digest
from .figure_calls import dispatch_figures
from .runtime import SOURCE_HASHES, WriteupFailure, _Abort, _OutputAbort, _parse_json, _write_json


# No mounts, network, credentials or host Python execution. Transport the figure over stdout.
WORKER = """
import base64, contextlib, io, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(sys.stderr):
    plt.close('all')
    plt.rcdefaults()
    exec(compile(sys.stdin.read(), '<plot>', 'exec'), {'__name__':'__main__'})
    if not plt.get_fignums():
        raise ValueError('Expected a Matplotlib figure')
    stream=io.BytesIO()
    plt.savefig(stream, format='png', bbox_inches='tight', dpi=300)
sys.stdout.write(base64.b64encode(stream.getvalue()).decode())
"""


def render_plot(code, *, runtime, context, image, timeout, system_python=False, executor=run_process):
    if runtime not in ("docker", "podman") or not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("A pinned plotting image is required")
    source = plot_source(code)
    if not 0 < len(source.encode()) <= 256_000:
        raise ValueError("Missing or oversized plot program")
    python = "/usr/bin/python3" if system_python else "python"
    cmd = [runtime] + (["--context", context] if context else []) + [
        "run", "--rm", "--pull=never", "-i", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--cpus=1", "--memory=1024m", "--pids-limit=64", "--tmpfs", "/tmp:rw,nosuid,size=128m",
        "-w", "/tmp", "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
        "-e", "OPENBLAS_NUM_THREADS=1", "--entrypoint", "timeout", image, "60",
        python, "-I", "-c", WORKER,
    ]
    result = executor(cmd, min(timeout, 90), stdin=source, max_output_bytes=16_000_000)
    if (result.code or result.timed_out or result.limit_exceeded
            or result.stdout_truncated or result.stderr_truncated):
        raise ValueError("Isolated Matplotlib execution failed")
    raw = base64.b64decode(result.stdout.strip(), validate=True)
    diagram.check_png(raw)
    return raw


def reference_hash(root):
    root = Path(root).resolve(strict=True)
    inputs = {}
    for subdir in ("style_guides", "data/PaperBananaBench"):
        path = root / subdir
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise IntegrityError("Unsafe PaperBanana reference directory")
        for f in sorted(path.rglob("*")):
            if f.is_symlink() or not f.resolve().is_relative_to(root):
                raise IntegrityError("Untrusted PaperBanana reference path")
            if f.is_file() and f.suffix.lower() in {".json", ".jpg", ".jpeg", ".png", ".md"}:
                inputs[f.relative_to(root).as_posix()] = file_digest(f)
    if not inputs:
        raise ValueError("No PaperBanana benchmark or style guides in the reference root")
    return digest(canonical(inputs))


def prompts(root):
    # Read the original prompts as data. Never import the SDK or the upstream host exec worker.
    name = "utils/paper_banana_utils.py"
    raw = (root / name).read_bytes()
    if digest(raw) != SOURCE_HASHES[name]:
        raise IntegrityError("Unverified plotting prompts")
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(raw).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.endswith("_AGENT_SYSTEM_PROMPT")
    }


# The pinned outline prompt specifies the same ratios for plots and diagrams.
_ASPECT_RATIOS = ("1:1", "1:4", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4",
                  "9:16", "16:9", "21:9")


def plans_for(outline, *, required=True):
    # The outline prompt requests an array. The pinned PlottingAgent and
    # SectionWritingAgent both support a paper with no essential figures.
    plans = outline.get("plotting_plan", None if required else [])
    if not isinstance(plans, list):
        raise WriteupFailure("Missing live PaperOrchestra plotting plan")
    identifiers = set()
    for plan in plans:
        if (not isinstance(plan, dict)
                or not isinstance(plan.get("figure_id"), str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,119}", plan.get("figure_id", ""))
                or plan["figure_id"].casefold() in identifiers
                or plan.get("plot_type") not in ("diagram", "plot")
                or plan.get("data_source") not in ("both", "idea.md", "experimental_log.md")
                or plan.get("aspect_ratio", "16:9") not in _ASPECT_RATIOS
                or not all(isinstance(plan.get(k), str) and plan[k].strip()
                           for k in ("title", "objective"))):
            raise WriteupFailure("Invalid or duplicate PaperOrchestra figure plan")
        identifiers.add(plan["figure_id"].casefold())
    return plans


def controller_plotting(controller, previous=None):
    config = controller.config
    workflow = config.workflow
    # Compute on the controller thread. Plot workers never access its SQLite budget.
    deadline = time.monotonic() + controller.budget.remaining()

    def render(program, remaining):
        remaining = min(remaining, deadline - time.monotonic())
        if remaining <= 0:
            raise _Abort("Campaign wall-clock budget exhausted")
        return render_plot(program, runtime=config.native.runtime, context=config.native.context,
            image=workflow.paperorchestra_plot_image or workflow.compiler_image,
            system_python=not workflow.paperorchestra_plot_image,
            timeout=remaining)

    return Plotting(render=render,
        image=lambda sha: diagram.load(controller.store.root / "model-ledger", sha),
        references=workflow.paperorchestra_reference_dir,
        reference_sha256=workflow.paperorchestra_reference_sha256, previous=previous)


def _source_hash(materials):
    return digest(canonical({f.name: file_digest(f) for f in materials.glob("*.md")}))


REVIEWED_FIGURE_ROLES = frozenset({"figure_plan", "figure_critic", "figure_caption"})


def figure_review_context(feedback, latex):
    return (
        "\n--- MANUSCRIPT REVISION ---\nUse the following review as feedback only. "
        "Apply relevant changes to this figure using the recorded evidence. Preserve the "
        "revised text and caption's meaning. Never portray an unsupported request as a result."
        "\n--- REVIEW AND SUPPLEMENTARY COVERAGE ---\n" + feedback
        + "\n--- REVISED MANUSCRIPT ---\n" + latex
    )


def verify_revision_plan(report, worklog, feedback):
    """A replacement must come from the staged enhancer response. Otherwise preserve the prior plan."""
    plan = report["plotting_plan"]
    evidence = report.get("revision", {})
    changed = evidence.get("previous_plan_sha256") != digest(canonical(plan))
    replacement = isinstance(worklog, dict) and "plotting_plan" in worklog
    if (evidence.get("feedback_sha256") != digest(feedback)
            or evidence.get("plan_changed") is not changed
            or (replacement and worklog["plotting_plan"] != plan)
            or (changed and not replacement)):
        raise IntegrityError("Plotting plan differs from the Draft Enhancer handoff")


def _caption(text):
    text = text.strip()
    for prefix in ("Caption:", "**Caption:**"):
        if text.startswith(prefix):
            return text.replace(prefix, "").strip()
    return text


class Plotting:
    """Adapt the pinned agent's six operations to the same controller and budget."""

    def __init__(self, *, render, image, references=None, reference_sha256=None, previous=None):
        self.render, self.image = render, image
        self.references = Path(references) if references else None
        self.reference_sha256, self.previous = reference_sha256, previous

    def revision_instruction(self):
        if not self.previous:
            return ""
        return (
            "\n--- CURRENT FIGURE PLAN ---\n" + json.dumps(self.previous["plotting_plan"])
            + "\nPrevious captions: " + json.dumps({f["name"]: f["caption"] for f in self.previous["figures"]})
            + "\nThe figures will be rendered after your revision using the review and updated evidence. "
            "Omit plotting_plan from the JSON worklog to reuse the plan. To add, replace, modify or "
            "remove figures, return the complete plotting_plan array in that worklog. Each "
            "entry needs a unique safe figure_id beginning with a letter (letters, digits, underscore "
            "and hyphen only), title, objective, plot_type (plot or diagram), data_source (idea.md, "
            "experimental_log.md or both), and optional aspect_ratio. Specify the requested evidence "
            "and presentation in each objective. Include every retained figure as "
            "\\includegraphics{figures/FIGURE_ID.png} with a consistent caption in the revised LaTeX. "
            "Remove obsolete references. Do not invent data to satisfy a request."
        )

    def revise(self, runtime, materials, refinement, revised):
        """Use the enhancer's single staged output for the manuscript and any plan changes."""
        worklog = revised["json"]
        previous = self.previous or {"plotting_plan": []}
        replacement = isinstance(worklog, dict) and "plotting_plan" in worklog
        plans = plans_for(worklog if replacement else previous,
                          required=replacement or not runtime.transport.synthetic)
        names = {p["figure_id"] for p in plans}
        removed = {p["figure_id"] for p in previous["plotting_plan"]} - names
        _check_inclusions(names, revised["latex"], removed)
        context = figure_review_context(runtime.revision_feedback, revised["latex"])
        report = self._render(runtime, materials, refinement, plans, context)
        report["revision"] = {"previous_plan_sha256": digest(canonical(previous["plotting_plan"])),
                              "plan_changed": plans != previous["plotting_plan"],
                              "feedback_sha256": digest(runtime.revision_feedback.encode())}
        return report

    def call(self, role, prompt, *, images=(), structured=False):
        self.runtime.phase = role
        if role in REVIEWED_FIGURE_ROLES:
            prompt += self.revision_context
        value = self.runtime.call(
            prompt=prompt, images=images,
            result_parsing_func=_parse_json if structured else lambda text: text.strip(),
        )["parsed_response"]
        if not value:
            raise _OutputAbort("Missing response for " + role)
        return value

    def prompt(self, task_name, role):
        return self.prompts[task_name.upper() + "_" + role + "_AGENT_SYSTEM_PROMPT"]

    def retrieve_few_shot_examples(self, task_name, raw_content, description, **kwargs):
        if not self.references:
            return []
        base = self.references / "data" / "PaperBananaBench" / task_name
        path = base / "ref.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_bytes())
        if task_name == "diagram":
            data = data[:200]
        items = {x["id"]: x for x in data}
        if len(items) != len(data):
            raise IntegrityError("Duplicate PaperBanana candidate ID")
        # Match the pinned PaperBanana prompts. Never pass file paths or other
        # private pool metadata to the model along with the reference content.
        target, source = (("Visual Intent", "Raw Data") if task_name == "plot"
                          else ("Caption", "Methodology section"))
        kind = task_name.capitalize()
        sections = [self.prompt(task_name, "RETRIEVER"),
                    f"**Target Input**\n- {target}: {description}\n- {source}: {raw_content}\n\n**Candidate Pool**"]
        for index, item in enumerate(data, 1):
            intent = item.get("visual_intent", item.get("caption", ""))
            sections.append(f"Candidate {kind} {index}:\n- {kind} ID: {item['id']}\n"
                            f"- {target}: {intent}\n- {source}: {item.get('content', '')}\n")
        sections.append("Now, based on the Target Input and the Candidate Pool, "
                        "select the Top 10 most relevant examples.")
        result = self.call("figure_retrieval", "\n".join(sections), structured=True)
        ids = result.get("top10_" + task_name + "s") if isinstance(result, dict) else None
        if (not isinstance(ids, list) or len(ids) > 10
                or any(type(i) not in (str, int) for i in ids)
                or len(set(ids)) != len(ids) or not set(ids) <= items.keys()):
            raise _OutputAbort("Unknown or duplicate PaperBanana example")
        self.record["references"] = ids
        return [items[i] for i in ids]

    def predict_figure_content(self, task_name, raw_content, description, examples, **kwargs):
        source, target = (("Plot Raw Data", "Visual Intent of the Desired Plot") if task_name == "plot"
                          else ("Methodology Section", "Diagram Caption"))
        sections = [self.prompt(task_name, "PLANNER")]
        images = []
        for index, item in enumerate(examples, 1):
            content = item["content"]
            if isinstance(content, (list, dict)):
                content = json.dumps(content)
            intent = item.get("visual_intent", item.get("caption", ""))
            sections.append(f"Example {index}:\n{source}: {content}\n{target}: {intent}\n"
                            f"Reference {task_name.capitalize()}: ")
            base = self.references / "data" / "PaperBananaBench" / task_name
            relative = Path(item["path_to_gt_image"])
            f = base / relative
            if (relative.is_absolute() or ".." in relative.parts
                    or not f.resolve().is_relative_to(base.resolve()) or f.is_symlink()
                    or f.suffix.lower() not in {".png", ".jpg", ".jpeg"}):
                raise _Abort("Invalid reference image")
            if not f.exists():
                # Upstream retains the textual example when its optional raster is absent.
                continue
            if not f.is_file() or f.stat().st_size > diagram.MAX_IMAGE:
                raise _Abort("Invalid reference image")
            path = self.runtime.output / "media" / (file_digest(f) + f.suffix.lower())
            self._stage_media(path, f.read_bytes())
            images.append(path)
        sections.append(f"Now, based on the following {source.lower()} and {target.lower()}, "
                        "provide a detailed description for the figure to be generated.\n"
                        f"{source}: {raw_content}\n{target}: {description}\n"
                        "Detailed description of the target figure to be generated"
                        + (" (do not include figure titles)" if task_name == "diagram" else "") + ":")
        return self.call("figure_plan", "\n".join(sections), images=images)

    def style_figure_content(self, task_name, raw_content, description, figure_desc, **kwargs):
        guide = ""
        if self.references:
            f = self.references / "style_guides" / ("neurips2025_" + task_name + "_style_guide.md")
            if f.is_file():
                guide = f.read_text()
        self.record["style_guide_sha256"] = digest(guide.encode()) if guide else None
        source, target = (("Raw Data", "Visual Intent of the Desired Plot") if task_name == "plot"
                          else ("Methodology Section", "Diagram Caption"))
        return self.call("figure_style", self.prompt(task_name, "STYLIST")
                         + f"\nDetailed Description: {figure_desc}\nStyle Guidelines: {guide}\n"
                         f"{source}: {raw_content}\n{target}: {description}\nYour Output:")

    def generate_figure_visuals(self, task_name, figure_description, aspect_ratio, **kwargs):
        # The upstream visualizer passes aspect_ratio to the image service.
        # Matplotlib uses the styled plot description's layout instead.
        prompt = self.prompt(task_name, "VISUALIZER")
        if task_name == "plot":
            prompt += ("\nUse python matplotlib to generate a statistical plot based on the following "
                       f"detailed description: {figure_description}\n Only provide the code without any explanations. Code:")
        else:
            prompt += (f"\nRender an image based on the following detailed description: {figure_description}\n"
                       " Note that do not include figure titles in the image. Diagram: "
                       f"Aspect ratio {aspect_ratio}, 1k resolution.")
        info = {"kind": task_name, "description_sha256": digest(prompt.encode())}
        if task_name == "plot":
            code = self.call("plot_code", prompt)
            info["program_sha256"] = digest(plot_source(code).encode())
            try:
                raw = self.render(code, self.runtime.remaining())
            except ValueError:
                info["status"] = "failed"
                self.record["renders"].append(info)
                return None
            diagram.check_png(raw)
        else:
            key = self.call("diagram_render", prompt)
            try:
                raw = self.image(key)
                diagram.check_png(raw)
            except (OSError, ValueError, IntegrityError) as exc:
                # The upstream critic catches Exception and reuses the previous
                # image. A broken generation receipt must survive that handler.
                raise _Abort("Missing or invalid generated diagram") from exc
            if digest(raw) != key:
                raise _Abort("Diagram differs from the generated artifact")
            info["tool"] = diagram.MODEL_TOOL
        info.update(status="success", sha256=digest(raw))
        self.record["renders"].append(info)
        return base64.b64encode(raw).decode()

    def _stage_media(self, path, raw):
        # Distinct workers can select an identical reference or render the same PNG.
        with self.media_lock:
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.write_bytes(raw)
            if file_digest(path) != digest(raw) or path.stem != digest(raw):
                raise IntegrityError("PaperBanana media changed before dispatch")

    def media(self, encoded):
        if not encoded:
            return []
        raw = base64.b64decode(encoded, validate=True)
        diagram.check_png(raw)
        f = self.runtime.output / "media" / (digest(raw) + ".png")
        self._stage_media(f, raw)
        return [f]

    def critique_and_revise_figure(self, task_name, raw_content, description,
                                   figure_desc, base64_image, **kwargs):
        try:
            source, target = (("Raw Data", "Visual Intent") if task_name == "plot"
                              else ("Methodology Section", "Figure Caption"))
            prompt = self.prompt(task_name, "CRITIC") + f"\nTarget {task_name.capitalize()} for Critique:"
            if not base64_image:
                prompt += ("\n[SYSTEM NOTICE] The plot image could not be generated based on the "
                           "current description (likely due to invalid code). Please check the "
                           "description for errors (e.g., syntax issues, missing data) and provide "
                           "a revised version.")
            prompt += (f"\nDetailed Description: {figure_desc}\n{source}: {raw_content}\n"
                       f"{target}: {description}\nYour Output:")
            answer = self.call("figure_critic", prompt, structured=True, images=self.media(base64_image))
            suggestions = answer["critic_suggestions"].strip()
            revision = answer["revised_description"].strip()
            if not suggestions or not revision:
                raise ValueError
            return (figure_desc if revision == "No changes needed." else revision), suggestions
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            raise _OutputAbort("Invalid figure critique") from exc
        except Exception as exc:
            raise _Abort("Figure critique service failed") from exc

    def generate_figure_caption(self, task_name, raw_content, description,
                                figure_desc, base64_image, **kwargs):
        if not base64_image:
            raise _Abort("The planned figure could not be rendered")
        prompt = f"""
    ## INPUT DATA
    -   Task Type: {task_name}
    -   Contextual Section: {raw_content}
    -   Overall Figure Intent: {description}
    -   Detailed Figure Description: {figure_desc}

    Please provide the final caption for this figure based on the system instructions.
    Requirements:
    - The caption should be concise and informative, and can be directly used as a caption for academic papers.
    - The caption MUST NOT contain a "Figure X:" or "Caption X:" prefix, as the latex template will add it automatically.
    - The caption MUST NOT contain any markdown formatting (like bold, italics, etc), it should be plain text.

    Respond with the plain text caption only.
    """
        caption = _caption(self.call("figure_caption", prompt, images=self.media(base64_image)))
        if not caption:
            raise _OutputAbort("Missing figure caption")
        return caption

    def __call__(self, runtime, materials, writeup, outline):
        source = self.previous if self.previous is not None else json.loads(outline.read_bytes())
        plans = plans_for(source, required=not runtime.transport.synthetic)
        return self._render(runtime, materials, writeup, plans)

    def _render(self, runtime, materials, writeup, plans, revision_context=""):
        self.runtime = runtime
        self.revision_context = revision_context
        self.prompts = prompts(runtime.root)
        if self.references and reference_hash(self.references) != self.reference_sha256:
            raise IntegrityError("PaperBanana reference pool changed")
        self.media_lock = Lock()
        workers = local()
        helpers = ModuleType("utils.paper_banana_utils")
        for name in ("retrieve_few_shot_examples", "predict_figure_content",
                     "style_figure_content", "generate_figure_visuals",
                     "critique_and_revise_figure", "generate_figure_caption"):
            def invoke(*args, method=name, **kwargs):
                return getattr(workers.current, method)(*args, **kwargs)
            setattr(helpers, name, invoke)
        runtime.modules[helpers.__name__] = helpers
        agent = runtime.load("methods.agents.plotting_agent")
        figures, items = writeup / "figures", []
        phase = runtime.phase
        try:
            results = self._run_figures(agent, workers, materials, plans)
        finally:
            runtime.phase = phase
        for plan, (result, record) in zip(plans, results, strict=True):
            raw = base64.b64decode(result.pop("base64_img"), validate=True)
            name = plan["figure_id"] + ".png"
            (figures / name).write_bytes(raw)
            items.append(dict(result, **record, name=name, sha256=digest(raw)))
        _write_json(figures / "info.json", items)
        return {"plotting_plan": plans, "figures": items, "reference_sha256": self.reference_sha256,
                "source_sha256": _source_hash(materials)}

    def _run_figures(self, agent, workers, materials, plans):
        """Run five independent figure agents with stable, plan-ordered model keys."""
        stopped = Future()

        def process(plan, inbox):
            def request(*args, **kwargs):
                reply = Future()
                inbox.put((args, kwargs, reply))
                wait((reply, stopped), return_when=FIRST_COMPLETED)
                if not reply.done():
                    raise _Abort("Parallel figure processing stopped")
                return reply.result()

            try:
                worker = workers.current = copy(self)
                worker.record = {"references": [], "renders": []}
                worker.call = request
                result = agent.process_single_figure(
                    plan, str(materials), model_name=self.runtime.config.model_name,
                    image_model_name=diagram.MODEL_TOOL, max_critic_rounds=3,
                )
                return result, worker.record
            finally:
                inbox.put(None)

        with ThreadPoolExecutor(max_workers=5, thread_name_prefix="paperorchestra-figure") as pool:
            # Limit queued submissions to the number of running workers. A thread
            # waiting for a model cannot release its slot for a queued job.
            pending = iter(enumerate(plans))
            active, completed, captions = {}, {}, {}
            try:
                while len(completed) < len(plans):
                    while len(active) < 5 and (entry := next(pending, None)) is not None:
                        index, plan = entry
                        inbox = SimpleQueue()
                        active[index] = (pool.submit(process, plan, inbox), inbox)
                    messages = []
                    for index, (job, inbox) in list(active.items()):
                        message = inbox.get()
                        if message is None:
                            result, record = job.result()
                            record["caption_call"] = captions[index]
                            completed[index] = result, record
                            del active[index]
                        else:
                            args, kwargs, reply = message
                            messages.append((index, args, kwargs, reply))
                    answers = dispatch_figures(self, [(args, kwargs) for _, args, kwargs, _ in messages])
                    for (index, args, _, reply), (answer, slot) in zip(messages, answers, strict=True):
                        if args[0] == "figure_caption":
                            captions[index] = slot
                        reply.set_result(answer)
            finally:
                stopped.set_result(None)
        return [completed[i] for i in range(len(plans))]


def _plot_request(runtime, materials, outline):
    """Discovery may extend the bibliography, never the outline or experiment inputs."""
    transport = runtime.transport
    workflow = transport.controller.config.workflow
    if (len(runtime.calls) != 1 or transport.index != 1 or runtime.calls[0]["role"] != "outline"
            or runtime.calls[0]["status"] != "completed"):
        raise IntegrityError("Expected one completed outline before plotting")
    return {
        "outline_call_sha256": digest(canonical(runtime.calls[0])),
        "outline_sha256": digest(canonical(json.loads(outline.read_bytes()))),
        "source_sha256": _source_hash(materials),
        "plot_image": workflow.paperorchestra_plot_image or workflow.compiler_image,
        "system_python": not workflow.paperorchestra_plot_image,
        "reference_sha256": workflow.paperorchestra_reference_sha256,
        "critic_rounds": 3,
    }


def prepare_plots(runtime, materials, writeup, outline):
    """Run the official figure agent from the common outline, once per draft."""
    transport = runtime.transport
    store = transport.controller.store
    request = _plot_request(runtime, materials, outline)
    key = "paperorchestra/plots/" + transport.key
    saved = store.cached(key, request)
    if saved is None:
        (writeup / "figures").mkdir(exist_ok=True)
        report = controller_plotting(transport.controller)(runtime, materials, writeup, outline)
        ref = store.put_json({"report": report, "calls": runtime.calls[1:]}, "paperorchestra-plots")
        if store.cache(key, request, {"ref": ref}) != {"ref": ref}:
            raise IntegrityError("Conflicting pre-discovery figure stage")
    else:
        ref = saved["ref"]
        _restore_plots(runtime, materials, writeup, outline, ref)
    # The writer still needs the literature and section calls under this same ceiling.
    if len(runtime.calls) + 2 > runtime.config.max_model_calls:
        raise _Abort("PaperOrchestra model-call budget cannot cover literature and sections")
    if runtime.config.max_tokens is not None and runtime.observed_tokens >= runtime.config.max_tokens:
        raise _Abort("PaperOrchestra observed-token budget exhausted")
    runtime.remaining()
    return ref


def replay_plots(runtime, materials, writeup, outline):
    """Restore the pre-discovery figures without dispatching a model or plot worker."""
    ref = runtime.transport.literature_plan.get("plotting_ref")
    if not ref:
        raise IntegrityError("Missing pre-discovery figure stage")
    return _restore_plots(runtime, materials, writeup, outline, ref)


def _restore_plots(runtime, materials, writeup, outline, ref):
    from ...studies.media_relay import FIGURE_ROLES
    from .controller_writer import writer_route

    transport = runtime.transport
    store = transport.controller.store
    request = _plot_request(runtime, materials, outline)
    if store.cached("paperorchestra/plots/" + transport.key, request) != {"ref": ref}:
        raise IntegrityError("Pre-discovery figure stage changed")
    saved = store.json(ref)
    report, calls = saved["report"], saved["calls"]
    pool = transport.controller.config.workflow.paperorchestra_reference_dir
    plans = plans_for(json.loads(outline.read_bytes()), required=not transport.synthetic)
    if (report["source_sha256"] != request["source_sha256"]
            or report["reference_sha256"] != (reference_hash(pool) if pool else None)
            or report["plotting_plan"] != plans or len(plans) != len(report["figures"])):
        raise IntegrityError("Pre-discovery figure inputs changed")
    # Each original call already has a controller charge. Carry it into the
    # runtime counts and numbered logs while checking the exact frozen response.
    media = runtime.output / "media"
    media.mkdir(exist_ok=True)
    for index, record in enumerate(calls, 2):
        runtime.remaining()
        route = writer_route(transport.key, index, record["role"])
        if route.role not in FIGURE_ROLES:
            raise IntegrityError("Unexpected writer role in a committed figure slot")
        key = route.key
        original = store.json(store.get("request/" + key))
        result = store.cached("live-agent/" + key, original)
        sent = original["inputs"]
        if (not result or original["role"] != "paperorchestra_model"
                or record["index"] != index or record["status"] != "completed"
                or record["role"] != sent["upstream_role"] or record["prompt"] != sent["prompt"]
                or record["response_kind"] != sent["response_kind"]
                or record["model_name"] != result["model"] or result["model"] != runtime.config.model_name
                or record.get("response_model_name") != result["model"] or original["model"] != result["model"]
                or record["synthetic"] != transport.synthetic or result["synthetic"] != transport.synthetic
                or record["raw_response"] != result["payload"]["output"]
                or record["observed_tokens"] != sum(result["usage"].get(k, 0) for k in ("input_tokens", "output_tokens"))
                or len(record["media"]) != len(sent["media"])):
            raise IntegrityError("Figure call differs from its committed model response")
        for part, item in zip(record["media"], sent["media"], strict=True):
            raw = store.read(item["artifact_ref"])
            if (part["sha256"] != digest(raw) or part["sha256"] != item["sha256"]
                    or part["mime_type"] != item["mime_type"]
                    or not re.fullmatch(r"media/[a-f0-9]{64}\.(png|jpe?g)", part["path"])):
                raise IntegrityError("Figure call has changed media")
            (runtime.output / part["path"]).write_bytes(raw)
        if len(runtime.calls) >= runtime.config.max_model_calls:
            raise _Abort("PaperOrchestra model-call budget exhausted")
        runtime.observed_tokens += record["observed_tokens"]
        if runtime.config.max_tokens is not None and runtime.observed_tokens > runtime.config.max_tokens:
            raise _Abort("PaperOrchestra observed-token budget exhausted")
        runtime.calls.append(record)
        transport.index = index
        _write_json(runtime.output / "model_calls" / f"{index:03d}.json", record)
    # The caption always sees the selected final image, including the last
    # regeneration after the third critic. Restore only those exact bytes.
    figures = writeup / "figures"
    figures.mkdir(exist_ok=True)
    captions = [c for c in calls if c["role"] == "figure_caption"]
    by_index = {c["index"]: c for c in captions}
    for plan, item, ordered in zip(plans, report["figures"], captions, strict=True):
        # Historical sequential artifacts have no explicit caption index.
        caption = by_index.pop(item.get("caption_call", ordered["index"]), None)
        if (not caption or item["name"] != plan["figure_id"] + ".png" or item["figure_id"] != plan["figure_id"]
                or item["caption"] != _caption(caption["raw_response"])
                or [m["sha256"] for m in caption["media"]] != [item["sha256"]]):
            raise IntegrityError("Figure differs from its captioned artifact")
        raw = (media / (item["sha256"] + ".png")).read_bytes()
        diagram.check_png(raw)
        if digest(raw) != item["sha256"]:
            raise IntegrityError("Captioned PNG changed")
        (figures / item["name"]).write_bytes(raw)
    _write_json(figures / "info.json", report["figures"])
    return report


def _check_inclusions(names, latex, removed=()):
    active = re.sub(r"(?<!\\)%[^\n]*", "", latex)
    used = re.findall(r"\\includegraphics\*?\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}", active)
    ids = {path.removeprefix("figures/").removesuffix(".png") for path in used}
    if not ids.issuperset(names) or not ids.isdisjoint(removed):
        raise IntegrityError("Generated figure missing or changed in the final manuscript")


def verify_figures(report, latex, directory):
    _check_inclusions([item["name"].removesuffix(".png") for item in report["figures"]], latex)
    for item in report["figures"]:
        name = item["name"]
        if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,119}\.png", name)
                or (directory / "figures").is_symlink()
                or (directory / "figures" / name).is_symlink()
                or not (directory / "figures" / name).is_file()
                or file_digest(directory / "figures" / name) != item["sha256"]):
            raise IntegrityError("Generated figure missing or changed in the final manuscript")
