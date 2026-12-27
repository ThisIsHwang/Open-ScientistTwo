"""CLI for automatic revision of an existing paper."""
import json
import sqlite3
from pathlib import Path

import typer

from ..backends import CodexBackend
from ..process import run_process
from ..research.literature import require_search_credentials
from ..research.live_pilot_cli import locked_store
from ..research.writer_models import CODEX_WRITER_EFFORT, CODEX_WRITER_MODEL
from ..store import IntegrityError, canonical, digest
from .dispatch import confirm_discard, confirm_interruption, confirm_limit, confirm_network_discard, enable_high
from .ledger import check_allowance, confirm_timeout, verify_operations
from .extension import authorize_extension
from .paths import authorize_resolution
from .project import Inputs
from .recovery import inspect_run
from .resolve import boundary, layout_boundary
from .sandbox import Worker
from .strengthen import ENABLED, activate
from .workflow import SCHEDULE, bind, run, run_schedule as replay_schedule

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
                               target=SCHEDULE["threshold"], schedule=SCHEDULE,
                               live_calls=0, containers=check_containers)))


@app.command()
def status(manifest: Path, output: Path):
    """Inspect recovery state without starting containers, searches or model calls."""
    try:
        report = inspect_run(Inputs(manifest, historical=True, campaign=output), output)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, IntegrityError) as exc:
        # Do not dump input excerpts, provider output or validation details.
        reason = "unknown_completion" if str(exc).startswith(("Unknown completion", "Unresolved literature")) else "invalid_checkpoint"
        typer.echo(json.dumps(dict(state="blocked", reason=reason, action="inspect_checkpoint")))
        raise typer.Exit(2) from None
    typer.echo(json.dumps(report))


@app.command()
def resume(manifest: Path, output: Path, allow_live: bool = False, allow_experiments: bool = False,
           allow_literature_network: bool = False, resume_with_fix: bool = False,
           retry_terminated_timeout: str | None = typer.Option(
               None, help="Confirm the named timed-out local Codex process group is gone and retry once."),
           discard_timed_out_rewrite: str | None = typer.Option(
               None, help="Confirm a terminated coding timeout for bounded program recovery."),
           discard_network_rewrite: Path | None = typer.Option(
               None, help="Confirm a terminated coding failure with its network receipt for bounded program recovery."),
           resolve_annotated_paths: bool = typer.Option(False, "--resolve-annotated-paths"),
           extend_after_discard: Path | None = typer.Option(
               None, help="Confirm local termination with a network receipt and adopt extended-materials."),
           retry_interrupted_call: Path | None = typer.Option(
               None, help="Confirm you stopped the local child and verified termination. Supply its discard receipt."),
           resolve_numbers: bool = typer.Option(False, "--resolve-numbers",
                                                help="Check and resolve each finding in a rejected final audit."),
           finish_layout: bool = typer.Option(False, "--finish-focused-layout"),
           resolve_findings: bool = typer.Option(False, "--resolve-findings"),
           recover_appendix: bool = typer.Option(False, "--recover-appendix-layout"),
           separate_appendix: bool = typer.Option(False, "--separate-appendix"),
           recover_prior_evidence: bool = typer.Option(False, "--recover-prior-evidence",
               help="Replay specific candidate sources from a prior reviewed round once."),
           continue_corrections: bool = typer.Option(False, "--continue-corrections",
               help="Continue an unresolved, sealed single-edit audit without changing the peer decision."),
           correction_token_threshold: int | None = typer.Option(None, min=1, max=60_000_000,
               help="Cumulative token stop threshold for the explicit audit continuation only."),
           cached_literature_only: bool = typer.Option(False, "--cached-literature-only",
               help="Use only previously recorded OpenAlex and Semantic Scholar retrievals."),
           strengthen_evidence: bool = typer.Option(False, "--strengthen-evidence",
                                                    help="Bind one additional round of scoped evidence checks."),
           verify_numbers: bool = typer.Option(False, "--verify-numbers", help="Check each new draft before review."),
           retry_after_limit: Path | None = typer.Option(
               None, help="After checking capacity, provide the exact redacted CLI limit receipt for one retry."),
           all_high: bool = typer.Option(False, "--all-high", help="Pin all future Codex roles to high reasoning.")):
    """Continue an existing revision. Never start a campaign in a new directory."""
    if not (output / "campaign.sqlite").is_file():
        raise typer.BadParameter("An existing revision output directory is required")
    _start(manifest, output, allow_live, allow_experiments, allow_literature_network, resume_with_fix,
           retry_terminated_timeout, retry_after_limit, all_high, discard_timed_out_rewrite, discard_network_rewrite,
           resolve_annotated_paths, extend_after_discard, retry_interrupted_call, verify_numbers, strengthen_evidence,
           resolve_numbers, continue_corrections, correction_token_threshold, cached_literature_only,
           recover_prior_evidence, separate_appendix=separate_appendix, recover_appendix=recover_appendix,
           resolve_findings=resolve_findings, finish_layout=finish_layout)


@app.command("fork-linked")
def fork_linked(manifest: Path, parent: Path, output: Path, hours: int = typer.Option(..., min=1, max=48)):
    """Create a source-linked continuation with inherited usage. No live calls."""
    from .linked import fork
    mode = fork(Inputs(manifest, campaign=parent), parent, output, hours)
    typer.echo(json.dumps(dict(inherited=mode["start"], deadline=mode["deadline"])))


@app.command("until-accept")
def until_accept(manifest: Path, output: Path, allow_live: bool = False,
                 allow_experiments: bool = False, allow_literature_network: bool = False,
                 separate_appendix: bool = typer.Option(False, "--separate-appendix"),
                 source_linked: bool = typer.Option(False, "--source-linked"),
                 strengthen_evidence: bool = typer.Option(False, "--strengthen-evidence"),
                 verify_numbers: bool = typer.Option(False, "--verify-numbers", help="Check each draft before review."),
                 resume_with_fix: bool = False, all_high: bool = typer.Option(False, "--all-high")):
    """Run bounded rebuttal and meta-refinement. Only a final meta Accept signals acceptance."""
    _start(manifest, output, allow_live, allow_experiments, allow_literature_network, resume_with_fix,
           None, None, all_high, None, verify_numbers=verify_numbers, strengthen_evidence=strengthen_evidence,
           source_linked=source_linked, separate_appendix=separate_appendix)


def _start(manifest, output, allow_live, allow_experiments, allow_literature_network, resume_with_fix,
           retry_terminated_timeout, retry_after_limit, all_high, discard_timed_out_rewrite, discard_network_rewrite=None,
           resolve_annotated_paths=False, extend_after_discard=None, retry_interrupted_call=None, verify_numbers=False,
           strengthen_evidence=False, resolve_numbers=False, continue_edits=False, correction_threshold=None, cached_literature_only=False,
           recover_prior_evidence=False, source_linked=False, separate_appendix=False, recover_appendix=False, resolve_findings=False, finish_layout=False):
    actions = [retry_after_limit, retry_terminated_timeout, discard_timed_out_rewrite, discard_network_rewrite,
               extend_after_discard, retry_interrupted_call]
    recovering = sum(a is not None for a in actions)
    if recovering + int(resolve_annotated_paths) + int(strengthen_evidence) + int(resolve_numbers) + int(continue_edits) + int(recover_prior_evidence) > 1:
        raise typer.BadParameter("Specify one recovery action")
    if correction_threshold is not None and not continue_edits:
        raise typer.BadParameter("A correction threshold requires --continue-corrections")
    if continue_edits and not resume_with_fix:
        raise typer.BadParameter("Review the old audit and supply --resume-with-fix")
    if not (allow_live and allow_experiments and allow_literature_network != cached_literature_only):
        raise typer.BadParameter("Requires --allow-live --allow-experiments and exactly one of "
                                 "--allow-literature-network or --cached-literature-only")
    continuing = (output / "campaign.sqlite").is_file()
    inputs = Inputs(manifest, historical=continuing, campaign=output)
    if output.is_symlink() or output.resolve().is_relative_to(inputs.root):
        raise typer.BadParameter("Place output outside the input directory")
    if output.exists() and any(output.iterdir()) and not (output / "campaign.sqlite").is_file():
        raise typer.BadParameter("Use an empty or previously initialized output directory")
    resume_layout = False
    if separate_appendix and (not inputs.config.pages or not (source_linked or continuing and resume_with_fix)):
        raise typer.BadParameter("A separate appendix needs page-bounded source-linked writing or explicit resume-with-fix")
    if source_linked and (continuing or strengthen_evidence):
        raise typer.BadParameter("Use --source-linked alone for a fresh run, then resume normally")
    if (cached_literature_only or continue_edits) and not continuing:
        raise typer.BadParameter("An existing campaign is required")
    if continuing:
        report = inspect_run(inputs, output)
        if continue_edits:
            if report.get("result_stands") is not False or not report.get("legacy_correction"):
                raise typer.BadParameter("Expected a reviewed single correction with unresolved findings")
            if correction_threshold is not None and (
                    inputs.config.token_stop_threshold is None
                    or correction_threshold < inputs.config.token_stop_threshold
                    or report.get("correction_threshold", correction_threshold) != correction_threshold):
                raise typer.BadParameter("Invalid or conflicting correction threshold")
        if resolve_annotated_paths and (not resume_with_fix or report["state"] != "retained_incumbent"):
            raise typer.BadParameter("Requires an inspected pre-comparison failure and --resume-with-fix")
        if strengthen_evidence and (report["state"] != "evidence_exhausted"
                                    or not report["phase"].endswith("/reconcile")
                                    or report.get("strengthening_bound") or not resume_with_fix):
            raise typer.BadParameter("Expected an unextended failed reconciliation and --resume-with-fix")
        if resolve_numbers and (not report.get("can_resolve_numbers") or not resume_with_fix):
            raise typer.BadParameter("Expected a failed final numerical audit and --resume-with-fix")
        if recover_prior_evidence and (not report.get("can_recover_prior") or not resume_with_fix):
            raise typer.BadParameter("Requires a diagnosed historical source and --resume-with-fix")
        resume_layout = resume_with_fix and report.get("can_fit_resolution") and not recovering
        if (report["state"] in {"reconciliation_exhausted", "numeric_resolution_exhausted"}
                and not resolve_numbers and not resume_layout and not recover_prior_evidence):
            raise typer.BadParameter("All reconciliation drafts rejected. Inspect the amendment reports.")
        if report["state"] == "evidence_exhausted" and not strengthen_evidence:
            raise typer.BadParameter("No validated evidence after all attempts. Inspect the evidence report.")
        if recover_appendix and (not resume_with_fix or report["state"] != "source_linked_exhausted"
                                 or report.get("appendix_layout_recovery") or separate_appendix):
            raise typer.BadParameter("Expected an unextended final appendix plan and --resume-with-fix")
        if finish_layout and (not resume_with_fix or report["state"] != "focused_findings_exhausted"
                              or report.get("focused_layout") or recovering or separate_appendix):
            raise typer.BadParameter("Expected a final legacy layout failure and --resume-with-fix")
        if report["state"] == "focused_findings_exhausted" and not finish_layout:
            raise typer.BadParameter("Focused findings unresolved. Inspect the last verified draft.")
        if resolve_findings and (not resume_with_fix or report["state"] != "source_linked_exhausted"
                                 or recover_appendix or separate_appendix or recovering or resolve_numbers
                                 or strengthen_evidence or continue_edits or recover_prior_evidence):
            raise typer.BadParameter("Expected an unextended rejected linked audit and --resume-with-fix")
        if report["state"] == "source_linked_exhausted" and not (recover_appendix or resolve_findings):
            raise typer.BadParameter("Source-linked corrections exhausted. Inspect the source map.")
        if report["state"] == "busy":
            raise typer.BadParameter("This campaign is already running")
        if report["source_changed"] and not resume_with_fix:
            raise typer.BadParameter("Source changed. Review the fix before using --resume-with-fix.")
        if retry_terminated_timeout is not None and (
                report["action"] != "confirm_local_termination" or report.get("operation") != retry_terminated_timeout):
            raise typer.BadParameter("Specify the exact eligible model timeout from revision status")
        if retry_interrupted_call is not None and (not resume_with_fix or report["action"] != "inspect_failed_call"):
            raise typer.BadParameter("Requires a stopped call and --resume-with-fix")
        if retry_after_limit is not None and report["action"] != "inspect_failed_call":
            raise typer.BadParameter("Expected a stopped model call after a usage limit")
        if discard_network_rewrite is not None and report["action"] != "inspect_failed_call":
            raise typer.BadParameter("Expected a stopped model call after a network failure")
        if extend_after_discard is not None and (not resume_with_fix or report["action"] != "inspect_failed_call"):
            raise typer.BadParameter("Requires a discarded coder invocation and --resume-with-fix")
        if discard_timed_out_rewrite is not None and (
                not (report["action"] == "confirm_discarded_rewrite"
                     or report["action"] == "confirm_local_termination"
                     and (report.get("can_split_next") or report.get("can_edit_next")))
                or report["operation"] != discard_timed_out_rewrite):
            raise typer.BadParameter("Specify the exact discarded rewrite operation")
        if report["state"] == "blocked" and not recovering:
            raise typer.BadParameter("Blocked revision. Inspect revision status before continuing")
    login = run_process(["codex", "login", "status"], 30)
    if login.code or "ChatGPT" not in login.stdout + login.stderr:
        raise typer.BadParameter("Use a local Codex CLI session signed in via ChatGPT")
    if not cached_literature_only:
        require_search_credentials("openalex_s2")
        if inputs.config.free_index_only:
            check_allowance()
    worker = Worker(inputs)
    worker.check()
    with locked_store(output) as store:
        if (finish_layout or resolve_findings or recover_appendix or separate_appendix or source_linked
                or strengthen_evidence or resolve_numbers or resume_layout or recover_prior_evidence):
            verify_numbers = True
        if recovering or all_high or verify_numbers:
            bind(store, inputs, resume_with_fix, verify_numbers=verify_numbers)
            rows = verify_operations(store)
            if source_linked:
                from .linked import start
                start(store)
            if finish_layout:
                from .focused import layout_boundary as finish_boundary
                finish_boundary(store, rows, activate=True)
            if resolve_findings:
                from .focused import boundary as finding_boundary
                finding_boundary(store, rows, activate=True)
            if recover_appendix:
                from .appendix import recover
                recover(store, rows, activate=True)
            if separate_appendix:
                from .appendix import enable as enable_appendix
                enable_appendix(store, rows)
            if resolve_numbers:
                boundary(store, rows, activating=True)
            if recover_prior_evidence:
                from . import prior
                prior.split(store, rows, boundary(store, rows), activate=True)
            if resume_layout:
                layout_boundary(store, rows, boundary(store, rows), inputs.config.pages, activate=True)
            if retry_terminated_timeout is not None:
                confirm_timeout(store, retry_terminated_timeout)
            if retry_interrupted_call is not None:
                confirm_interruption(store, rows, retry_interrupted_call)
            if retry_after_limit is not None:
                confirm_limit(store, rows, retry_after_limit)
            if discard_timed_out_rewrite is not None:
                confirm_discard(store, rows, discard_timed_out_rewrite, inputs.identity["config"])
            if discard_network_rewrite is not None:
                confirm_network_discard(store, rows, discard_network_rewrite)
            if extend_after_discard is not None:
                authorize_extension(store, inputs, rows, extend_after_discard)
            if all_high:
                enable_high(store, rows)
            if strengthen_evidence:
                store.set(ENABLED, True)
                if continuing:
                    activate(store, rows)
        backend = CodexBackend(store.root, inputs.config.model, allow_live=True, route_writing=True)
        if cached_literature_only:
            backend.cached_literature_only = True
        if resolve_annotated_paths:
            if store.get("revision/result") is None:
                raise IntegrityError("Original result required for path recovery")
            # Replay the sealed outcome offline before recording a distinct continuation.
            replay_schedule(store, inputs, backend, worker, resume_with_fix=resume_with_fix)
            authorize_resolution(store, inputs)
        options = dict(continue_edits=True, correction_threshold=correction_threshold) if continue_edits else {}
        run(store, inputs, backend, worker, resume_with_fix=resume_with_fix, **options)


@app.command()
def reaudit(manifest: Path, output: Path, allow_live: bool = False, allow_experiments: bool = False,
            allow_literature_network: bool = False, resume_with_fix: bool = False,
            partition_discarded: Path | None = typer.Option(
                None, help="Receipt for a terminated, discarded large method call. Review complete trials in parts.")):
    """Re-execute a frozen study and audit the exact TeX/PDF pair without invoking a writer."""
    from .reaudit import Frozen, run as audit_only

    if not (allow_live and allow_experiments and allow_literature_network):
        raise typer.BadParameter("Requires --allow-live --allow-experiments --allow-literature-network")
    inputs = Frozen(manifest, campaign=output)
    if (output.is_symlink() or output.resolve().is_relative_to(inputs.root)
            or (output / "campaign.sqlite").is_symlink()
            or (output.exists() and any(output.iterdir()) and not (output / "campaign.sqlite").is_file())):
        raise typer.BadParameter("Use a separate new or matching audit directory")
    login = run_process(["codex", "login", "status"], 30)
    if login.code or "ChatGPT" not in login.stdout + login.stderr:
        raise typer.BadParameter("Use a local Codex CLI session signed in via ChatGPT")
    require_search_credentials("openalex_s2")
    if inputs.config.free_index_only:
        check_allowance()
    Worker(inputs).check()
    with locked_store(output) as store:
        backend = CodexBackend(store.root, inputs.config.model, allow_live=True, route_writing=True)
        audit_only(store, inputs, backend, resume_with_fix=resume_with_fix,
                   partition_discarded=partition_discarded)


@app.command("refine-coe")
def refine_coe(manifest: Path, parent: Path, output: Path, allow_live: bool = False,
               allow_experiments: bool = False, allow_literature_network: bool = False,
               allow_archive_excerpts: bool = False, resume_with_fix: bool = False):
    """Correct a sealed re-audit using frozen evidence, then run all four integrity checks."""
    from .audit_revision import run as correct

    _paper_audit(correct, manifest, parent, output, allow_live, allow_experiments,
                 allow_literature_network, allow_archive_excerpts, resume_with_fix)


@app.command("reconnect-coe")
def reconnect_coe(manifest: Path, parent: Path, output: Path, allow_live: bool = False,
                  allow_experiments: bool = False, allow_literature_network: bool = False,
                  allow_archive_excerpts: bool = False, resume_with_fix: bool = False,
                  evidence_executions: int | None = typer.Option(None, min=0, max=48),
                  prior_evidence: Path | None = None):
    """Recheck a sealed refine-coe manuscript in a separate audit without rewriting it."""
    from .reconnect import run

    if prior_evidence and (prior_evidence.is_symlink()
            or output.resolve().is_relative_to(prior_evidence.resolve())
            or prior_evidence.resolve().is_relative_to(output.resolve())):
        raise typer.BadParameter("Use separate evidence and output directories")
    _paper_audit(run, manifest, parent, output, allow_live, allow_experiments,
                 allow_literature_network, allow_archive_excerpts, resume_with_fix,
                 evidence_executions=evidence_executions, prior_evidence=prior_evidence)


def _paper_audit(correct, manifest, parent, output, allow_live, allow_experiments,
                 allow_literature_network, allow_archive_excerpts, resume_with_fix, **options):
    from .reaudit import Frozen
    if not (allow_live and allow_experiments and allow_literature_network and allow_archive_excerpts):
        raise typer.BadParameter("Require live, experiments, literature network and archive excerpt opt-ins")
    inputs = Frozen(manifest, campaign=parent)
    if (output.is_symlink() or parent.is_symlink() or (output / "campaign.sqlite").is_symlink()
            or any(output.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(output.resolve())
                   for p in (inputs.root, parent))
            or (output.exists() and any(output.iterdir()) and not (output / "campaign.sqlite").is_file())):
        raise typer.BadParameter("Use a separate empty or matching output directory")
    login = run_process(["codex", "login", "status"], 30)
    if login.code or "ChatGPT" not in login.stdout + login.stderr:
        raise typer.BadParameter("Use a signed-in Codex CLI")
    require_search_credentials("openalex_s2")
    if inputs.config.free_index_only:
        check_allowance()
    Worker(inputs).check()
    with locked_store(output) as store:
        backend = CodexBackend(store.root, inputs.config.model, allow_live=True, route_writing=True)
        correct(store, inputs, parent, backend, resume_with_fix=resume_with_fix, **options)


@app.command("diagnose-numbers")
def diagnose_numbers(manifest: Path, output: Path, allow_live: bool = False, resume_with_fix: bool = False):
    """Compare original and remaining findings once. Never revise, re-score or reopen a stopped study."""
    from .findings import diagnose
    from .ledger import Ledger
    inputs = Inputs(manifest, campaign=output)
    report = inspect_run(inputs, output)
    if not allow_live or report["state"] != "numeric_resolution_exhausted" or report.get("can_fit_resolution"):
        raise typer.BadParameter("Expected --allow-live and a stopped numerical resolution with an audit")
    login = run_process(["codex", "login", "status"], 30)
    if login.code or "ChatGPT" not in login.stdout + login.stderr:
        raise typer.BadParameter("Use a local Codex CLI session signed in via ChatGPT")
    with locked_store(output) as store:
        bind(store, inputs, resume_with_fix)
        backend = CodexBackend(store.root, inputs.config.model, allow_live=True, route_writing=True)
        diagnose(Ledger(store, inputs.config, backend))
