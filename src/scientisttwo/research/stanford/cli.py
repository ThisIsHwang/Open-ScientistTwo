"""Run one held-out reviewer or fit its separate ICLR scoring model."""

from contextlib import closing
import json
from pathlib import Path

import typer

from ...backends import BackendError, strict_json_loads
from ...live.runtime import LiveBudgetExhausted
from ...store import IntegrityError, Store, file_digest
from .calibration import fit as fit_scores
from .jobs import readiness, run_job, summary, verified
from .retrieval import MAX_BYTES

app = typer.Typer(no_args_is_help=True, help="Held-out ICLR reviews and independent score fitting.")


@app.command()
def check():
    """Check configuration without sending data."""
    typer.echo(json.dumps(readiness(), indent=2))


@app.command()
def fit(labels: Path, output: Path, seed: int = typer.Option(2025, min=0)):
    """Fit an independent 150/147 regression on 300 labeled ICLR 2025 submissions."""
    model = fit_scores(strict_json_loads(labels.read_text()), seed)
    with output.open("x") as stream:
        stream.write(model.model_dump_json(indent=2) + "\n")
    typer.echo(str(output))


@app.command()
def run(
    pdf: Path,
    output: Path,
    model: str = "",
    allow_live: bool = False,
    allow_literature_network: bool = False,
    allow_ade_upload: bool = False,
    allow_stanford_upload: bool = False,
    calibration: Path | None = None,
):
    """Review a separate PDF. Resume with the exact same arguments."""
    if not allow_live or not allow_literature_network or allow_ade_upload == allow_stanford_upload:
        raise typer.BadParameter(
            "Use --allow-live --allow-literature-network and exactly one of "
            "--allow-ade-upload or --allow-stanford-upload"
        )
    if pdf.stat().st_size > MAX_BYTES:
        raise typer.BadParameter("PDF exceeds 10 MB")
    try:
        result = run_job(
            output,
            pdf.read_bytes(),
            model=model,
            allow_network=True,
            allow_ade_upload=allow_ade_upload,
            allow_stanford_upload=allow_stanford_upload,
            calibration_path=calibration,
        )
    except (OSError, IntegrityError, ValueError, BackendError, LiveBudgetExhausted) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(summary(result) if result else {"status": "pending"}, indent=2))


@app.command()
def verify(pdf: Path, output: Path):
    """Verify a saved result offline against the original PDF."""
    if not (output / "campaign.sqlite").is_file():
        raise typer.BadParameter("Missing review directory")
    with closing(Store(output)) as store:
        typer.echo(json.dumps(summary(verified(store, file_digest(pdf))), indent=2))
