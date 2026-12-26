"""User commands. No network, model or container activity on import."""

from pathlib import Path

import typer


def from_url(
    url: str = typer.Argument(help="Public paper URL (HTTPS)."),
    output: Path | None = typer.Option(None, help="Fresh directory. Default: runs/paper-<id>."),
    inspect_only: bool = typer.Option(
        False, help="Fetch this paper only. No models or experiments."
    ),
    prepare_only: bool = typer.Option(
        False, help="Use authorized model calls to freeze a study without launching it."
    ),
):
    """Start research from one paper, using the limits authorized by url-setup."""
    from .workflow import start

    if inspect_only and prepare_only:
        raise typer.BadParameter("Choose only one of --inspect-only and --prepare-only")
    start(url, output, inspect_only=inspect_only, prepare_only=prepare_only)


def url_setup(
    image: str = typer.Option("scientisttwo-native:local", envvar="SCIENTISTTWO_WORKER_IMAGE"),
    compiler_image: str = typer.Option(
        "scientisttwo-paperorchestra:local", envvar="SCIENTISTTWO_PDF_IMAGE"
    ),
    model: str = "gpt-6.3-astra",
    search: str = typer.Option("openalex_s2", help="openalex_s2 or public (arXiv and Crossref)."),
    cpus: int = typer.Option(1, min=1, max=128),
    memory_mb: int = typer.Option(2048, min=256),
    experiment_seconds: int = typer.Option(1800, min=1),
    gpus: str | None = typer.Option(None, help="Explicit Docker GPU allocation, e.g. device=0."),
    max_calls: int = 360,
    seconds: int = 43200,
    max_experiments: int = 180,
    token_stop_threshold: int = 6000000,
    allow_live: bool = False,
    allow_literature_network: bool = False,
    revoke: bool = False,
):
    """Authorize or revoke future from-url calls on this machine. No model calls."""
    from .workflow import configure

    configure(
        image=image,
        compiler_image=compiler_image,
        model=model,
        search=search,
        resources=dict(
            cpus=cpus, threads=cpus, memory_mb=memory_mb, seconds=experiment_seconds, gpus=gpus
        ),
        max_calls=max_calls,
        seconds=seconds,
        max_experiments=max_experiments,
        token_stop_threshold=token_stop_threshold,
        allow_live=allow_live,
        allow_literature_network=allow_literature_network,
        revoke=revoke,
    )
