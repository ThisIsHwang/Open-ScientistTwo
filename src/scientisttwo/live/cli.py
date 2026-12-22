"""Explicit opt-in CLI. Creating/checking a manifest never invokes a model."""

import json
from pathlib import Path
import shutil

import typer

from ..research.writer_models import routed_config, routed_effort_config
from ..backends import CodexBackend
from ..research.live_pilot_cli import app as pilot_app
from ..process import run_process
from ..store import IntegrityError, Store, canonical
from .adapters import implementation_identity, load_development
from .controller import LiveController
from .models import DevelopmentSpec, LiveSpec
from .runtime import Budget, DevelopmentRunner
from .workspace_task import task_spec, freeze_workspace, preflight
from .suite_cli import app as suite_app
from .workspace import validate_baseline_contract, live_readiness
from ..research.policy import PAPER_PROFILE, PaperProblem, profile_updates
from ..providers.config import ModelProvider, readiness as provider_readiness

app = typer.Typer(
    no_args_is_help=True, help="Explicitly budgeted live-model research on native benchmarks."
)
app.add_typer(suite_app, name="suite")


def emit(value):
    typer.echo(json.dumps(value, indent=2, default=str, allow_nan=False))


def default_development(native):
    if native.benchmark == "mlagentbench" and native.task_id == "vectorization":
        return DevelopmentSpec(epsilon=0.05, settings={"proposal_mode": "forward_body"})
    if (
        native.benchmark == "mle-bench"
        and native.task_id == "detecting-insults-in-social-commentary"
    ):
        return DevelopmentSpec(adapter="csv", metric="roc_auc")
    if native.benchmark == "mle-bench" and native.task_id == "spooky-author-identification":
        return DevelopmentSpec(
            adapter="csv",
            metric="log_loss",
            target="author",
            text_column="text",
            classes=["EAP", "HPL", "MWS"],
            prediction_columns=["EAP", "HPL", "MWS"],
        )
    raise ValueError(
        "Provide --development with a declared development adapter/protocol for this task"
    )


@app.command("create")
def create(
    native_manifest: Path,
    output: Path,
    max_calls: int | None = typer.Option(None, help="Required unless using an H100 preset."),
    seconds: float | None = typer.Option(None, help="Campaign deadline. Required unless using an H100 preset."),
    development: Path | None = None,
    max_experiments: int | None = typer.Option(None, help="Experiment limit. Default 180, or 480 for H100."),
    call_seconds: float | None = typer.Option(None, help="Per-model-call timeout. Default 1800."),
    token_stop_threshold: int | None = None,
    agent_output_retries: int = typer.Option(
        3, min=0, max=3,
        help="Correct invalid structured outputs within the existing call, time and token limits.",
    ),
    supplementary_seed_count: int = typer.Option(2, min=1, max=32, help="Maximum exact fresh seed count offered to each supplementary batch; requests are never silently shortened."),
    model: str = "gpt-6.3-astra",
    paper_problem: Path | None = typer.Option(None, "--problem", "--paper-problem",
        help="Source paper JSON. Defaults to problem.json beside the native manifest."),
    compiler_image: str = typer.Option(..., help="Pinned PDF and plotting worker image digest."),
    h100_topic: str | None = typer.Option(None, "--h100-topic", help="Use the selected single-GPU paper, resource and budget preset in this new manifest."),
    paperorchestra_root: Path | None = typer.Option(None, help="Optional pinned-source override; the PaperOrchestra writer uses its bundled engine by default."),
    paperorchestra_plot_image: str | None = typer.Option(None, help="Pinned Matplotlib worker digest. Defaults to the PDF worker with python3-matplotlib."),
    paperorchestra_reference_dir: Path | None = typer.Option(None, help="Optional local PaperBanana root containing data/PaperBananaBench and style_guides."),
    paperorchestra_swap_policy: str = typer.Option("deny", help="PDF containers: deny swap, or explicitly inherit a Podman worker's swap policy."),
):
    """Prepare the ScientistTwo workflow. No model calls or network access."""
    if h100_topic and paper_problem:
        raise typer.BadParameter("Choose one of --h100-topic and --problem")
    if not h100_topic:
        paper_problem = paper_problem or native_manifest.with_name("problem.json")
        if not paper_problem.is_file():
            raise typer.BadParameter("Provide problem.json beside the native manifest or use --problem PATH")
        if token_stop_threshold is None:
            raise typer.BadParameter("--token-stop-threshold is required without --h100-topic")
    _freeze(
        native_manifest=native_manifest,
        output=output,
        max_calls=max_calls,
        seconds=seconds,
        development=development,
        max_experiments=max_experiments,
        call_seconds=call_seconds,
        token_stop_threshold=token_stop_threshold,
        agent_output_retries=agent_output_retries,
        supplementary_seed_count=supplementary_seed_count,
        model=model,
        paper_problem=paper_problem,
        compiler_image=compiler_image,
        h100_topic=h100_topic,
        paperorchestra_root=paperorchestra_root,
        paperorchestra_plot_image=paperorchestra_plot_image,
        paperorchestra_reference_dir=paperorchestra_reference_dir,
        paperorchestra_swap_policy=paperorchestra_swap_policy,
    )


@pilot_app.command("native-create")
def native_create(
    native_manifest: Path,
    output: Path,
    max_calls: int | None = typer.Option(None, help="Required unless using an H100 preset."),
    seconds: float | None = typer.Option(None, help="Campaign deadline. Required unless using an H100 preset."),
    development: Path | None = None,
    max_experiments: int | None = typer.Option(None, help="Experiment limit. Default 30, or 480 for H100."),
    call_seconds: float | None = typer.Option(None, help="Per-model-call timeout. Default 120, or 1800 for H100."),
    token_stop_threshold: int | None = None,
    agent_output_retries: int = typer.Option(0, min=0, max=1, help="Bounded correction of completed outputs with invalid citation/seed contracts; uses the same budgets."),
    supplementary_seed_count: int = typer.Option(2, min=1, max=32, help="Maximum exact fresh seed count offered to each supplementary batch; requests are never silently shortened."),
    model: str = typer.Option(...),
    mode: str = "smoke",
    literature_network: bool = False,
    compiler_image: str | None = None,
    require_pdf: bool = False,
    template_directory: Path | None = None,
    writer_backend: str | None = typer.Option(None, help="Research defaults to paperorchestra; canonical is an explicit alternative."),
    paperorchestra_root: Path | None = typer.Option(None, help="Optional pinned-source override; the PaperOrchestra writer uses its bundled engine by default."),
    paperorchestra_swap_policy: str = typer.Option("deny", help="PDF containers: deny swap, or explicitly inherit a Podman worker's swap policy."),
    provider: str = typer.Option("codex", help="codex, openai, anthropic, or openai_compatible."),
    base_url: str | None = typer.Option(None, help="Explicit API base URL; required for a custom compatible server."),
    api_key_env: str | None = typer.Option(None, help="Environment-variable name only; never supply a credential value."),
    max_output_tokens: int | None = typer.Option(None, min=1, help="Explicit API output-token limit; required for API providers."),
    structured_output: str = typer.Option("json_schema", help="Explicit json_schema, json_object or prompt response mode; no automatic fallback."),
    vision: bool = typer.Option(False, help="Declare that the selected API model supports images; required for PaperOrchestra."),
    temperature: float | None = None,
    api_version: str | None = typer.Option(None, help="Optional explicit Anthropic API version."),
    allow_insecure_http: bool = typer.Option(False, help="Explicitly permit non-loopback HTTP for a trusted custom endpoint."),
):
    """Build a legacy adapter test fixture without running any models."""
    _freeze(
        native_manifest=native_manifest,
        output=output,
        max_calls=max_calls,
        seconds=seconds,
        development=development,
        max_experiments=max_experiments,
        call_seconds=call_seconds,
        token_stop_threshold=token_stop_threshold,
        agent_output_retries=agent_output_retries,
        supplementary_seed_count=supplementary_seed_count,
        model=model,
        mode=mode,
        literature_network=literature_network,
        compiler_image=compiler_image,
        require_pdf=require_pdf,
        template_directory=template_directory,
        writer_backend=writer_backend,
        paperorchestra_root=paperorchestra_root,
        paperorchestra_swap_policy=paperorchestra_swap_policy,
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
        max_output_tokens=max_output_tokens,
        structured_output=structured_output,
        vision=vision,
        temperature=temperature,
        api_version=api_version,
        allow_insecure_http=allow_insecure_http,
    )


def _freeze(
    native_manifest, output, model, max_calls, seconds, development, max_experiments,
    call_seconds, token_stop_threshold, agent_output_retries, supplementary_seed_count,
    compiler_image, paperorchestra_root, paperorchestra_swap_policy, *,
    paper_problem=None, h100_topic=None, paperorchestra_plot_image=None,
    paperorchestra_reference_dir=None, mode="research", literature_network=False,
    require_pdf=False, template_directory=None, writer_backend=None,
    provider="codex", base_url=None, api_key_env=None, max_output_tokens=None,
    structured_output="json_schema", vision=False, temperature=None, api_version=None,
    allow_insecure_http=False,
):
    topic = None
    if h100_topic:
        from ..research.h100 import get_topic
        topic = get_topic(h100_topic)
        problem = topic.problem(h100_topic)
    else:
        problem = PaperProblem.model_validate_json(paper_problem.read_text()) if paper_problem else None
    workflow_profile = PAPER_PROFILE if problem else "research-pilot"
    if not topic and (max_calls is None or seconds is None):
        raise typer.BadParameter("--max-calls and --seconds are required without --h100-topic")
    native = task_spec(json.loads(native_manifest.read_text()))
    limits = topic.limits() if topic else {
        "max_experiments": 180 if problem else 30, "call_seconds": 1800 if problem else 120,
    }
    for key, value in {
        "max_calls": max_calls, "campaign_seconds": seconds,
        "max_experiments": max_experiments, "call_seconds": call_seconds,
        "token_stop_threshold": token_stop_threshold,
    }.items():
        if value is not None:
            limits[key] = value
    if topic:
        if not development:
            raise typer.BadParameter("--h100-topic requires an installed adapter and --development")
        # The preset applies to the new live manifest only. Keep the allocated
        # device, artifact quotas and any larger prepared resource envelopes.
        resources = native.resources.model_dump()
        for key, value in topic.resources().items():
            resources[key] = max(resources[key], value)
        native = task_spec({**native.model_dump(), "resources": resources})
        supplied = json.loads(development.read_text())
        defaults = topic.development()
        specs = {**defaults["metric_specs"], **supplied.get("metric_specs", {})}
        dev = DevelopmentSpec.model_validate({**defaults, **supplied, "metric_specs": specs})
        topic.validate_task(native, dev)
    else:
        dev = (DevelopmentSpec.model_validate_json(development.read_text()) if development
               else default_development(native))
    if topic and dev.benchmark_grid:
        from .benchmark_grid import benchmark_grid_sha256
        problem = problem.model_copy(update={"benchmark_grid_sha256": benchmark_grid_sha256(dev)})
    if problem and not dev.benchmark_grid and "epsilon" not in dev.model_fields_set:
        dev.epsilon = 0
    config = LiveSpec(
        native=native,
        development=dev,
        model=model,
        provider=ModelProvider(kind=provider, base_url=base_url, api_key_env=api_key_env,
            max_output_tokens=max_output_tokens, structured_output=structured_output,
            vision=vision, temperature=temperature, api_version=api_version,
            allow_insecure_http=allow_insecure_http),
        mode=mode,
        **limits,
        supplementary_seed_count=supplementary_seed_count,
        implementation=implementation_identity(),
    )
    # Apply the correction policy with its final workflow. Only v2 paper
    # studies can opt into a second or third correction.
    config = config.model_copy(update={
        **profile_updates(workflow_profile, problem=problem),
        "agent_output_retries": agent_output_retries,
    })
    if problem:
        config.max_prompt_chars = 1_000_000
    else:
        config.workflow.network_literature = literature_network
        config.workflow.literature = {"providers": ["local", "arxiv", "crossref"], "max_requests": 64} if literature_network else {}
    config.workflow.compiler_image = compiler_image
    config.workflow.require_pdf = require_pdf
    config.workflow.template_directory = str(template_directory.resolve()) if template_directory else None
    config.workflow.writer_backend = writer_backend or ("paperorchestra" if mode == "research" else "canonical")
    config.workflow.paperorchestra_root = str(paperorchestra_root.resolve()) if paperorchestra_root else None
    config.workflow.paperorchestra_swap_policy = paperorchestra_swap_policy
    if paperorchestra_plot_image or paperorchestra_reference_dir:
        if not problem:
            raise ValueError("PaperBanana settings require a paper profile")
        config.workflow.paperorchestra_plot_image = paperorchestra_plot_image
        if paperorchestra_reference_dir:
            from ..integrations.paperorchestra.plotting import reference_hash
            config.workflow.paperorchestra_reference_dir = str(paperorchestra_reference_dir.resolve())
            config.workflow.paperorchestra_reference_sha256 = reference_hash(paperorchestra_reference_dir)
    config.model_retries = 0
    config = LiveSpec.model_validate(config.model_dump(mode="json"))
    if config.provider.kind != "codex" and config.token_stop_threshold is None:
        raise ValueError("API live manifests require an explicit token stop threshold")
    if (config.provider.kind != "codex" and config.workflow.writer_backend == "paperorchestra"
            and not config.provider.vision):
        raise ValueError("PaperOrchestra requires a model provider with vision enabled")
    if config.workflow.writer_backend == "paperorchestra":
        from ..integrations.paperorchestra.runtime import verify_upstream
        verify_upstream(Path(config.workflow.paperorchestra_root))
    from .benchmark_grid import grid_preflight
    checks = grid_preflight(config) if problem else preflight(native)
    if not checks["ready"]:
        raise ValueError(
            "Prepare native inputs before creating live manifest: " + "; ".join(checks["errors"])
        )
    if problem and (config.development.benchmark_grid or problem.benchmark_grid_sha256):
        from .benchmark_grid import require_paper_grid
        require_paper_grid(config)
    adapter = load_development(native, config.development)
    validate_baseline_contract(adapter)
    if problem and "reconstruct_from_sources" not in adapter.context().get(
            "baseline_modes", ["reconstruct_from_sources"]):
        raise ValueError("The selected adapter does not support baseline reconstruction")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(config.model_dump_json(indent=2) + "\n")
    emit(
        {
            "manifest": str(output.resolve()),
            **({"workflow": "ScientistTwo",
                "benchmark_grid": "verified" if dev.benchmark_grid else "missing: required before any live run"}
               if problem else {"mode": mode}),
            **({"h100_topic": h100_topic, "resources": native.resources.model_dump(),
                "live_limits": limits} if topic else {}),
            "live_model_calls": 0,
            "execution_requires": "live run --allow-live",
        }
    )


@app.command("check")
def check(manifest: Path):
    """Check inputs, adapter, local images and CLI authentication without model calls."""
    config = LiveSpec.model_validate_json(manifest.read_text())
    from .benchmark_grid import grid_preflight
    if config.workflow.paper:
        from .benchmark_grid import require_paper_grid
        try:
            checks = grid_preflight(config)
            if not config.development.benchmark_grid:
                require_paper_grid(config)
        except (ValueError, OSError, IntegrityError) as error:
            from .benchmark_grid import grid_failure
            emit(grid_failure(config, error))
            raise typer.Exit(2) from error
        checks["benchmark_grid_verified"] = True
    else:
        checks = preflight(config.native)
    checks["implementation_matches"] = config.implementation == implementation_identity()
    adapter = load_development(config.native, config.development)
    validate_baseline_contract(adapter)
    checks["development_adapter"] = config.development.adapter
    checks["adapter_live_readiness"] = live_readiness(adapter)
    checks.update(check_provider(config.provider))
    if config.provider.kind != "codex" and (
        config.engine_version != "research-v2" or config.token_stop_threshold is None
        or config.model_retries != 0
    ):
        checks["provider_ready"] = False
        checks.setdefault("errors", []).append("API live execution requires research-v2, a token threshold and model_retries=0")
    prefix = [config.native.runtime] + (
        ["--context", config.native.context] if config.native.context else []
    )
    images = {}
    wanted_images = {config.native.image}
    if not config.workflow.paper and config.native.grader_image:
        wanted_images.add(config.native.grader_image)
    if config.workflow.compiler_image:
        wanted_images.add(config.workflow.compiler_image)
    if config.workflow.paperorchestra_plot_image:
        wanted_images.add(config.workflow.paperorchestra_plot_image)
    for image in wanted_images:
        try:
            result = run_process(prefix + ["image", "inspect", image, "--format", "{{.Id}}"], 15)
            images[image] = result.stdout.strip() if result.code == 0 else None
        except OSError:
            images[image] = None
    checks.update(images=images, model_access="unverified_without_inference", live_model_calls=0)
    if config.workflow.profile == PAPER_PROFILE:
        from ..research.literature import search_readiness
        from ..research.stanford.jobs import readiness
        from ..research.paper_tools import VERSION
        checks["coding_harness"] = VERSION
        checks["stanford"] = readiness()
        checks["search_provider"] = config.workflow.paper.search_provider
        checks.update(search_readiness(checks["search_provider"]))
        checks["ready"] &= checks.get("google_search_configured", True)
        checks["ready"] &= checks.get("openalex_s2_configured", True)
    checks["writer_ready"] = True
    if config.workflow.writer_backend == "paperorchestra":
        from ..integrations.paperorchestra.runtime import verify_upstream
        try:
            verify_upstream(Path(config.workflow.paperorchestra_root))
        except (OSError, ValueError):
            checks["writer_ready"] = False
        if config.provider.kind != "codex" and not config.provider.vision:
            checks["writer_ready"] = False
    checks["ready"] = (
        checks["ready"]
        and checks["implementation_matches"]
        and checks["adapter_live_readiness"]["ready"]
        and checks["provider_ready"]
        and all(images.values())
        and checks["writer_ready"]
    )
    emit(checks)
    if not checks["ready"]:
        raise typer.Exit(2)


def check_provider(provider):
    """Check local configuration/auth presence without making an inference call."""
    checks = {"provider": provider.kind, "reasoning_effort": provider.reasoning_effort,
              "model_access": "unverified_without_inference"}
    if provider.kind == "codex":
        checks["codex_installed"] = shutil.which("codex") is not None
        checks["codex_authenticated"] = False
        if checks["codex_installed"]:
            # The CLI's status text may contain account details; retain only a bool.
            try:
                status = run_process(["codex", "login", "status"], 15)
                checks["codex_authenticated"] = status.code == 0 and not status.timed_out
            except OSError:
                pass
        checks["provider_ready"] = checks["codex_authenticated"]
    else:
        checks["provider_configuration"] = provider_readiness(provider)
        checks["provider_ready"] = checks["provider_configuration"]["ready"]
    return checks


def _timeout_policy(store, config, requested):
    """Use the CLI default only for direct local studies with the retry ledger."""
    from ..research.codex_retry import enabled

    if requested is not None:
        return requested
    if not enabled(store, config):
        return False
    # A resume without a flag must respect an explicit opt-out from the run.
    return store.get("paper/cli_timeout_recovery", True) is True


def execute(config, output, allow_live, allow_literature_network=False, *, executable="codex",
            allow_ade_upload=False, allow_stanford_upload=False, stanford_calibration=None,
            allow_timeout_retries=None):
    if allow_timeout_retries and config.workflow.profile != PAPER_PROFILE:
        raise ValueError("--allow-timeout-retries requires a direct local ScientistTwo paper run")
    if allow_ade_upload or allow_stanford_upload or stanford_calibration:
        if config.workflow.profile != PAPER_PROFILE or not allow_literature_network:
            raise ValueError("Held-out review needs a paper profile and --allow-literature-network")
        if allow_ade_upload == allow_stanford_upload or (stanford_calibration and not allow_ade_upload):
            raise ValueError("Choose one upload destination. Only ADE uses an independent calibration.")
    if not allow_live:
        raise ValueError(
            "Live model calls are disabled. Pass --allow-live to authorize this manifest's model and budgets."
        )
    if config.provider.kind != "codex" and config.engine_version != "research-v2":
        raise ValueError("API providers require research-v2; legacy campaigns remain Codex-only")
    if config.workflow.profile == PAPER_PROFILE:
        # The checkpoint JSON orders nested settings by key. Use that same
        # order on the first run so str(adapter.context()) replays exactly.
        config = LiveSpec.model_validate_json(canonical(config))
        from .benchmark_grid import require_paper_grid
        require_paper_grid(config)
    output = output.resolve()
    for path in (
        config.native.repository,
        config.native.public_dir,
        config.native.private_dir,
        config.native.candidate_dir,
        getattr(config.native, "evaluator_dir", None),
        (config.native.public_dir.parent / config.development.benchmark_grid.directory
         if config.development.benchmark_grid else None),
    ):
        if path and (output.is_relative_to(path) or path.is_relative_to(output)):
            raise ValueError("Live output must not overlap benchmark inputs")
    from ..cli import locked

    with locked(output):
        store = Store(output)
        try:
            if store.get("suite_owner"):
                raise ValueError("Resume a suite assignment through its owning suite and shared budget")
            adapter = load_development(config.native, config.development)
            live_readiness(adapter, require=True)
            budget = Budget(store, config)
            runner = DevelopmentRunner(store, config, adapter, budget)
            if config.engine_version == "research-v2":
                from ..research.live_pilot import run_prepared_live
                retries = _timeout_policy(store, config, allow_timeout_retries)
                if config.workflow.profile == PAPER_PROFILE:
                    if allow_timeout_retries is not None:
                        store.set("paper/cli_timeout_recovery", retries)
                    if retries:
                        typer.echo("Local timeout recovery enabled. Up to three shared retries per request. "
                                   "A cancelled call can incur unknown charges. "
                                   "Use --no-allow-timeout-retries to disable.", err=True)
                state = run_prepared_live(store, config, adapter, runner, allow_live=True,
                    executable=executable, allow_network_literature=allow_literature_network,
                    **({"allow_timeout_retries": True} if retries else {}))
            else:
                if executable != "codex":
                    raise ValueError("Selecting a Codex executable requires research-v2")
                backend = CodexBackend(
                    output / "agent", config.model, allow_live=True, timeout=config.call_seconds,
                    route_writing=routed_config(config),
                    legacy_writer=routed_config(config) and not routed_effort_config(config),
                )
                state = LiveController(store, config, adapter, backend, runner, budget=budget,
                                       allow_network_literature=allow_literature_network).run()
            response = {"state": state, "report": str(output / "report.md")}
            if config.workflow.profile == PAPER_PROFILE:
                from ..research.stanford.jobs import after_freeze
                from .reporting import write_report

                try:
                    held_out = after_freeze(
                        store, config, allow_network=allow_literature_network,
                        allow_ade_upload=allow_ade_upload, allow_stanford_upload=allow_stanford_upload,
                        executable=executable, calibration_path=stanford_calibration,
                    )
                except (RuntimeError, OSError, ValueError) as error:
                    typer.echo(f"Held-out review paused. Frozen campaign retained. {error}", err=True)
                    raise typer.Exit(2) from error
                finally:
                    if store.get("paper/stanford"):
                        write_report(store, config, synthetic=False)
                if held_out:
                    response["stanford"] = held_out
            emit(response)
            if state["status"] != "complete" or state["outcome"] not in {
                "development_improvement",
                "no_improvement", "no_successful_idea", "unsupported_contribution",
            }:
                raise typer.Exit(2)
        finally:
            store.close()


@app.command("run")
def run(manifest: Path, output: Path, allow_live: bool = False, allow_literature_network: bool = False,
        executable: str = "codex", allow_ade_upload: bool = False,
        allow_stanford_upload: bool = False, stanford_calibration: Path | None = None,
        allow_timeout_retries: bool | None = None):
    """Run with frozen budgets. Local Codex timeout retries default on and can incur unknown charges."""
    execute(LiveSpec.model_validate_json(manifest.read_text()), output, allow_live,
            allow_literature_network, executable=executable, allow_ade_upload=allow_ade_upload,
            allow_timeout_retries=allow_timeout_retries,
            allow_stanford_upload=allow_stanford_upload, stanford_calibration=stanford_calibration)


@app.command("workspace-freeze")
def workspace_freeze(definition: Path, output: Path):
    """Record the task code, public data and any supplied native evaluator without execution."""
    spec = freeze_workspace(json.loads(definition.read_text()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(spec.model_dump_json(indent=2) + "\n")
    emit({"manifest": str(output.resolve()), "live_model_calls": 0, "task_id": spec.task_id})


@app.command("resume")
def resume(output: Path, allow_live: bool = False, allow_literature_network: bool = False,
           executable: str = "codex", allow_ade_upload: bool = False,
           allow_stanford_upload: bool = False, stanford_calibration: Path | None = None,
           allow_timeout_retries: bool | None = None):
    """Resume within the same budget and retry allowance. Local timeout recovery can incur unknown charges."""
    if not allow_live:
        raise ValueError("Resume requires --allow-live; original budget remains in force")
    if not (output / "campaign.sqlite").is_file():
        raise ValueError("Live campaign not found")
    store = Store(output)
    try:
        config = LiveSpec.model_validate(store.json(store.get("live_spec_ref")))
    finally:
        store.close()
    execute(config, output, allow_live, allow_literature_network, executable=executable, allow_ade_upload=allow_ade_upload,
            allow_timeout_retries=allow_timeout_retries,
            allow_stanford_upload=allow_stanford_upload, stanford_calibration=stanford_calibration)


@app.command("inspect")
def inspect(output: Path):
    if not (output / "campaign.sqlite").is_file():
        raise ValueError("Live campaign not found")
    store = Store(output)
    try:
        emit(
            {
                "state": store.get("live_state"),
                "best": store.get("live_best"),
                "summary": store.json(store.get("live_summary_ref"))
                if store.get("live_summary_ref")
                else None,
                "events": [dict(r) for r in store.db.execute("SELECT * FROM events ORDER BY time")],
                "artifact_errors": store.verify(),
            }
        )
    finally:
        store.close()


@app.command("audit")
def audit(output: Path, reexecute_evaluators: bool = False):
    """Verify stored evidence and recompute development metrics without model calls."""
    from ..research.audit import audit_research
    result = audit_research(output, reexecute=reexecute_evaluators)
    emit(result)
    if result["status"] != "pass":
        raise typer.Exit(2)


@app.command("verify-scores")
def verify_scores(output: Path):
    """Re-execute reported measurements in isolation after research. Uses experiment slots only."""
    from ..cli import locked
    from ..research.posthoc import run_posthoc

    output = output.resolve(strict=True)
    if not (output / "campaign.sqlite").is_file():
        raise typer.BadParameter("Expected an existing campaign directory")
    with locked(output):
        store = Store(output)
        try:
            emit(run_posthoc(store))
        finally:
            store.close()
