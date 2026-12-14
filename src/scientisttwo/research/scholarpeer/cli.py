"""Isolated ScholarPeer manuscript reviews and review-quality evaluation."""

from pathlib import Path
import json
import secrets
import time
from types import SimpleNamespace

import typer

from ...backends import BackendError, CodexBackend, strict_json_loads
from ...live.adapters import implementation_identity
from ...live.output_contracts import AgentOutputError
from ...live.runtime import Budget, LiveBudgetExhausted
from ...models import AgentResult
from ...store import IntegrityError, canonical, digest
from ..literature import google_available
from ..reviews import validate_live_review_scale
from .evaluation import TASK, Gains, Submission, judge
from .prompts import BUNDLE_SHA256, SOURCE, templates
from .search import ScholarSearch
from .workflow import CALLS, run_review

app = typer.Typer(
    no_args_is_help=True, help="ScholarPeer v2 manuscript review and separate evaluator jobs."
)


def _limit(job):
    return CALLS if isinstance(job, Submission) else 1 if isinstance(job, Gains) else 6


@app.command()
def check(task: Path):
    """Validate a request and bundled prompts offline. Does not dispatch work."""
    job = TASK.validate_python(strict_json_loads(task.read_text()))
    typer.echo(
        json.dumps(
            {
                "task": job.task,
                "source": SOURCE,
                "templates": len(templates()),
                "templates_sha256": BUNDLE_SHA256,
                "reasoning_effort": "max",
                "needs_search": not isinstance(job, Gains),
                "search_provider": getattr(job, "search_provider", None),
                "max_calls": _limit(job),
                "live_model_calls": 0,
            }
        )
    )


def execute(
    store,
    job,
    backend,
    *,
    allow_network=False,
    transport=None,
    seconds=14400,
    token_limit=2_000_000,
):
    """Use one immutable budget and refuse redispatch after unknown completion."""
    limits = SimpleNamespace(
        campaign_seconds=seconds,
        max_calls=_limit(job),
        max_experiments=0,
        token_stop_threshold=token_limit,
    )
    manifest = {
        "task": job.model_dump(),
        "model": backend.model,
        "effort": "max",
        "backend": backend.name,
        "synthetic": backend.synthetic,
        "templates_sha256": BUNDLE_SHA256,
        "limits": vars(limits),
        "implementation": implementation_identity(),
    }
    if store.get("live_spec_ref") or store.get("live_state") or store.verify():
        raise IntegrityError("Use a separate, intact ScholarPeer job directory")
    existing = store.get("scholarpeer/job")
    if existing is None:
        if store.db.execute("SELECT 1 FROM metadata LIMIT 1").fetchone():
            raise IntegrityError("The selected folder contains another campaign")
        existing = store.put_json({"manifest": manifest, "seed": secrets.randbits(63)}, "peer-job")
        store.set("scholarpeer/job", existing)
    frozen = store.json(existing)
    if frozen["manifest"] != manifest:
        raise IntegrityError("ScholarPeer job changed on resume")
    if store.get("scholarpeer/result"):
        return store.json(store.get("scholarpeer/result"))
    budget = Budget(store, limits)
    search = None
    if not isinstance(job, Gains):
        search = ScholarSearch(
            store,
            job.cutoff_date,
            allow_network=allow_network,
            remaining=budget.remaining,
            transport=transport,
            max_requests=200,
            provider=job.search_provider,
        )

    def ask(key, role, inputs, schema, *, validator=None):
        if len(canonical(inputs)) > 1_500_000:
            raise ValueError("Input exceeds this standalone job's context bound")
        request = {
            "role": role,
            "inputs": inputs,
            "model": backend.model,
            "schema": schema.model_json_schema(),
        }
        operation = "model/" + key + "/0"
        prior = budget.reserve(operation, "model", request)
        store.set("request/" + key, store.put_json(request, "peer-request"))
        if prior:
            if prior["status"] != "success":
                raise IntegrityError(
                    "Uncertain or failed model operation. No automatic redispatch."
                )
            result = AgentResult.model_validate(store.json(prior["result_ref"]))
        else:
            backend.timeout = min(600, budget.remaining())
            start = time.monotonic()
            result = backend.invoke(role, inputs, schema)
            if result.model != backend.model or result.synthetic != backend.synthetic:
                raise IntegrityError("Standalone model provenance changed")
            tokens = sum(result.usage.get(k, 0) for k in ("input_tokens", "output_tokens"))
            budget.finish(operation, "success", result, time.monotonic() - start, tokens)
        store.cache("live-agent/" + key, request, result)
        value = schema.model_validate(result.payload)
        if validator:
            validator(value)
        return value

    if isinstance(job, Submission):

        def validate(review):
            if validate_live_review_scale(review):
                raise AgentOutputError("A 1–10 review scale is required")

        record = SimpleNamespace(title=job.title, abstract=SimpleNamespace(text=job.abstract))
        _, result = run_review(
            "standalone", job, record, job.paper_text, search, ask, validate, existing
        )
    else:
        result = judge(job, ask, search, frozen["seed"])
    receipt = {
        "source": SOURCE,
        "job_ref": existing,
        "task": job.task,
        "search_provider": getattr(job, "search_provider", None),
        "model": backend.model,
        "effort": "max",
        "synthetic": backend.synthetic,
        "templates_sha256": BUNDLE_SHA256,
        "input_sha256": digest(canonical(job)),
        "calls": len(budget.summary()),
        "result": result,
    }
    store.set("scholarpeer/result", store.put_json(receipt, "peer-result"))
    return receipt


@app.command()
def run(
    task: Path,
    output: Path,
    model: str = typer.Option(...),
    allow_live: bool = False,
    allow_literature_network: bool = False,
    seconds: int = typer.Option(14400, min=1, max=345600),
    token_stop_threshold: int = typer.Option(2_000_000, min=1),
):
    """Run or safely resume an isolated review or Appendix H evaluation."""
    from ..live_pilot_cli import locked_store

    job = TASK.validate_python(strict_json_loads(task.read_text()))
    if not allow_live:
        raise typer.BadParameter("Explicit --allow-live is required")
    if not isinstance(job, Gains):
        if not allow_literature_network:
            raise typer.BadParameter("Provide --allow-literature-network")
        if job.search_provider != "public" and not google_available():
            raise typer.BadParameter(
                "Google Scholar and Google Search require SERPER_API_KEY. Use search_provider=public for key-free search."
            )
    if not model.strip():
        raise typer.BadParameter("Provide a Codex model")
    if output.exists() and (
        not output.is_dir()
        or (any(output.iterdir()) and not (output / "campaign.sqlite").is_file())
    ):
        raise typer.BadParameter("Provide a new or existing ScholarPeer job directory")
    backend = CodexBackend(output, model, allow_live=True)
    try:
        with locked_store(output) as store:
            receipt = execute(
                store,
                job,
                backend,
                allow_network=allow_literature_network,
                seconds=seconds,
                token_limit=token_stop_threshold,
            )
            target = output / "scholarpeer.json"
            payload = json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if target.exists() and target.read_text() != payload:
                raise IntegrityError("Existing standalone output differs from the saved result")
            if not target.exists():
                with target.open("x") as stream:
                    stream.write(payload)
            typer.echo(str(target))
    except (
        OSError,
        ValueError,
        AgentOutputError,
        IntegrityError,
        LiveBudgetExhausted,
        BackendError,
    ) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from error
