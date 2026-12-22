"""CLI for automatic revision of an existing paper."""
import json
from pathlib import Path

import typer

from ..backends import CodexBackend
from ..process import run_process
from ..research.literature import require_search_credentials
from ..research.live_pilot_cli import locked_store
from ..research.writer_models import CODEX_WRITER_EFFORT, CODEX_WRITER_MODEL
from ..store import canonical, digest
from .ledger import check_allowance
from .project import Inputs
from .sandbox import Worker
from .workflow import run

app = typer.Typer(no_args_is_help=True, help="Review, run supplementary experiments and revise a TeX project.")


@app.command()
def check(manifest: Path, check_containers: bool = False):
    """Validate a shareable input directory. Optionally smoke-test both pinned images."""
    inputs = Inputs(manifest)
    if check_containers:
        worker = Worker(inputs)
        worker.check()
        worker.compile(inputs.tex)
    typer.echo(json.dumps(dict(project=digest(canonical(inputs.identity)), files=len(inputs.files),
                               model=inputs.config.model, writer=CODEX_WRITER_MODEL,
                               writer_effort=CODEX_WRITER_EFFORT,
                               target=8, live_calls=0, containers=check_containers)))


@app.command("until-accept")
def until_accept(manifest: Path, output: Path, allow_live: bool = False,
                 allow_experiments: bool = False, allow_literature_network: bool = False,
                 resume_with_fix: bool = False):
    """Start or resume until ScholarPeer >= 8/10 or a budget or evidence gate stops the run."""
    if not (allow_live and allow_experiments and allow_literature_network):
        raise typer.BadParameter("Requires --allow-live --allow-experiments --allow-literature-network")
    inputs = Inputs(manifest)
    if output.is_symlink() or output.resolve().is_relative_to(inputs.root):
        raise typer.BadParameter("Place output outside the input directory")
    if output.exists() and any(output.iterdir()) and not (output / "campaign.sqlite").is_file():
        raise typer.BadParameter("Use an empty or previously initialized output directory")
    login = run_process(["codex", "login", "status"], 30)
    if login.code or "ChatGPT" not in login.stdout + login.stderr:
        raise typer.BadParameter("Use a local Codex CLI session signed in via ChatGPT")
    require_search_credentials("openalex_s2")
    if inputs.config.free_index_only:
        check_allowance()
    worker = Worker(inputs)
    worker.check()
    with locked_store(output) as store:
        backend = CodexBackend(store.root, inputs.config.model, allow_live=True, route_writing=True)
        run(store, inputs, backend, worker, resume_with_fix=resume_with_fix)
