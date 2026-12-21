"""Execute pinned PaperOrchestra functions without importing SDKs or batch jobs."""

import ast
from concurrent.futures import Future
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace
from typing import Any, Dict

from ...store import IntegrityError, digest

DRIVER = "methods/paper_writer_with_plotting.py"
PARSERS = "utils/gemini_utils.py"


def _load(root, filename, names, **services):
    from .runtime import SOURCE_HASHES

    source = (root / filename).read_bytes()
    if digest(source) != SOURCE_HASHES[filename]:
        raise IntegrityError(f"Upstream implementation changed: {filename}")
    # Only load the exact reviewed function definitions. In particular, the
    # Gemini module's import-time dotenv and client setup must never run.
    tree = ast.parse(source, filename)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(tree.body) != len(names) or {n.name for n in tree.body} != set(names):
        raise IntegrityError("Incomplete PaperOrchestra function set")
    exec(compile(tree, filename, "exec", dont_inherit=True), services)
    return SimpleNamespace(**{name: services[name] for name in names})


@lru_cache(maxsize=1)
def response_parsers():
    from .runtime import bundled_upstream_root

    return _load(bundled_upstream_root(), PARSERS, {
        "parse_gemini_json_results", "parse_gemini_latex_results",
        "parse_gemini_json_latex_response",
    }, re=re, json=json, Dict=Dict, Any=Any)


class _Receipt(Future):
    """Replay is synchronous. Waiting on the owner's own thread would deadlock."""

    def result(self, timeout=None):
        if not self.done():
            raise IntegrityError("Both writing branches must be submitted before replay")
        return super().result(timeout=timeout)


class _ReceiptReplay:
    """The two agents already ran concurrently during literature preparation.

    Replay in the single SQLite owner's thread. Figure receipts precede the
    separately keyed synthesis in the transcript regardless of completion order.
    The upstream driver awaits both futures before publishing their files.
    """

    def __init__(self, max_workers):
        if max_workers != 2:
            raise IntegrityError("Unexpected PaperOrchestra branch count")
        self.jobs = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, job):
        if job.__name__ not in {"run_plotting_agent", "run_literature_agent"} or job.__name__ in self.jobs:
            raise IntegrityError("Unexpected PaperOrchestra branch")
        result = _Receipt()
        self.jobs[job.__name__] = (job, result)
        if len(self.jobs) == 2:
            for name in ("run_plotting_agent", "run_literature_agent"):
                branch, future = self.jobs[name]
                future.set_result(branch())
        return result


def _controller_failure():
    # Forward the active exception to the durable, three-attempt controller
    # instead of logging confidential data or starting a nested retry loop.
    raise


def write_paper(runtime, template, plan, plotting, report):
    """Run Google's single-paper driver with the controller's verified branches."""
    from .literature import write_literature
    from .runtime import SOURCE_HASHES, _OutputAbort

    root, out, model = runtime.root, runtime.output, runtime.config.model_name
    materials, writeup = out / "raw_materials", out / "latex_writeup"
    stages = report["stages"]
    report["driver"] = {
        "path": DRIVER, "sha256": SOURCE_HASHES[DRIVER], "entrypoint": "write_single_paper",
        "branches": "verified_replay", "retry_owner": "controller",
        "timing_scope": "driver execution including branch replay, excluding prior discovery",
    }

    class Plots:
        def __init__(self, *, model_name, image_model_name, max_critic_rounds):
            if model_name != model or image_model_name != model or max_critic_rounds != 3:
                raise IntegrityError("Plot configuration differs from the committed run")

        def run(self, *, outline_json_path, raw_materials_dir, output_filepath):
            report["plotting"] = plotting(runtime, Path(raw_materials_dir), out, Path(outline_json_path))
            figures = report["plotting"]["figures"]
            if figures:
                stages.append("official_plotting_agent")
            results = [{"image_path": "figures/" + f["name"], "caption": f["caption"]}
                       for f in figures]
            Path(output_filepath).write_text(json.dumps(results, indent=4))
            return results

    class Literature:
        def __init__(self, *, output_dir, model_name, max_workers, **inputs):
            if model_name != model or max_workers != 3:
                raise IntegrityError("Unexpected literature agent configuration")
            self.folder = Path(output_dir)

        def run(self, *, outline_path, cutoff_date):
            if cutoff_date != plan["cutoff"]:
                raise IntegrityError("Publication cutoff changed")
            runtime.phase = "literature_review"
            self.folder.mkdir()
            report["literature"] = write_literature(
                runtime, materials, writeup, Path(outline_path), self.folder, plan, publish=False)
            stages.append("official_hybrid_literature_agent")

    def agent(phase, module, name):
        factory = getattr(runtime.load("methods.agents." + module), name)

        def create(**options):
            runtime.phase = phase
            if phase == "outline":
                stages.append("official_outline_agent")
            elif phase == "section_writing":
                stages.append("official_section_writing_agent")
            return factory(**options)
        return create

    driver = _load(
        root, DRIVER, {"write_single_paper"}, os=os, osp=os.path, shutil=shutil, json=json,
        time=time, traceback=SimpleNamespace(format_exc=_controller_failure),
        ThreadPoolExecutor=_ReceiptReplay, HybridLiteratureAgent=Literature, PlottingAgent=Plots,
        OutlineAgent=agent("outline", "outline_agent", "OutlineAgent"),
        SectionWritingAgent=agent("section_writing", "section_writing_agent", "SectionWritingAgent"),
        ContentRefinementAgent=agent("content_refinement", "content_refinement_agent", "ContentRefinementAgent"),
    )
    if not driver.write_single_paper(
        str(out), str(template), idea_filename="idea_sparse.md", writer_model_name=model,
        reflection_model_name=model, plotting_model_name=model, image_model_name=model,
        research_cutoff=plan["cutoff"],
    ):
        raise _OutputAbort("Official PaperOrchestra single-paper driver failed")
    stages.extend(["official_content_refinement_agent", "official_formatting_loop"])
    return out / "final_paper.pdf"
