"""Common lifecycle for new paper research, revision, and independent reproduction."""
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import sqlite3
import time

import typer

from ..backends import BackendError, CodexBackend
from ..integrations.paperorchestra.cli import readonly_campaign
from ..live.adapters import implementation_identity
from ..live.runtime import LiveBudgetExhausted
from ..live.output_contracts import AgentOutputError
from ..process import run_process
from ..research import index_transport
from ..research.coe import result_stands
from ..research.controller_resume import interruption_code
from ..live.models import LiveSpec
from ..research.live_pilot_cli import locked_store
from ..research.policy import PAPER_PROFILE
from ..store import IntegrityError, canonical
from . import open_budget, reaudit, strengthen, workflow
from .coe import audit_key
from .control import Control, YieldCampaign, control_dir, locked, read, snapshot
from .dispatch import enable_high
from .ledger import check_allowance, verify_operations
from .project import Inputs
from .recovery import inspect_run
from .sandbox import Worker
from .supervision import boundary

app = typer.Typer(no_args_is_help=True, help="Run or adopt a frozen ScientistTwo campaign.")


class Mode(str, Enum):
    revision = "revision"
    reaudit = "reaudit"
    research = "research"


@dataclass(frozen=True)
class Job:
    manifest: Path
    output: Path
    mode: Mode = Mode.revision
    resume: bool = False
    network: bool = False
    upgrade: bool = False
    high: bool = False
    native_volumes: bool = False
    coding_seconds: int | None = None
    corrections: bool = False
    strengthen_evidence: bool = False
    open_budget: bool = False

    def inputs(self):
        if self.mode == Mode.research:
            spec = LiveSpec.model_validate_json(self.manifest.read_bytes())
            if (spec.implementation != implementation_identity() or spec.provider.kind != "codex"
                    or spec.workflow.profile != PAPER_PROFILE or not self.network
                    or spec.engine_version != "research-v2" or spec.workflow.literature.get("providers") != ["openalex_s2"]):
                raise IntegrityError("Expected a pinned Codex paper profile with explicit index access")
            return spec
        campaign = self.output if self.resume else None
        if self.mode == Mode.reaudit:
            return reaudit.Frozen(self.manifest, campaign=campaign)
        return Inputs(self.manifest, historical=self.resume, campaign=campaign)

    def identity(self, inputs):
        if self.mode == Mode.research:
            return inputs
        return dict(protocol="existing-paper-v1", project=inputs.identity, threshold=8)

    def validate(self, inputs):
        root = self.output
        if self.open_budget and (self.mode == Mode.research or not self.resume or not self.upgrade):
            raise IntegrityError("Opening a revision requires a reviewed resume")
        if (self.manifest.is_symlink() or root.is_symlink() or root.resolve().is_relative_to(self.manifest.resolve().parent)
                and self.mode != Mode.research or (root / "campaign.sqlite").is_symlink()):
            raise IntegrityError("Invalid campaign directory")
        if not self.resume and not self.network and self.mode == Mode.revision:
            raise IntegrityError("A fresh manuscript requires an authorized literature lookup")
        if self.mode != Mode.revision and any((self.coding_seconds, self.corrections, self.strengthen_evidence)):
            raise IntegrityError("Cannot change a frozen research or re-audit protocol")
        if self.coding_seconds is not None and not 30 <= self.coding_seconds <= 7200:
            raise IntegrityError("Invalid coding timeout")
        if not self.resume:
            if self.corrections or root.exists() and any(root.iterdir()):
                raise IntegrityError("Fresh run requires an empty directory")
            return
        with readonly_campaign(root) as store:
            ref = store.get("live_spec_ref" if self.mode == Mode.research else "revision/input")
            if not ref or canonical(store.json(ref)) != canonical(self.identity(inputs)):
                raise IntegrityError("Frozen inputs or operating limits changed")
            if self.mode != Mode.research and (store.get("revision/versions") and
                    store.json(store.get("revision/versions")[-1]) != workflow.sources() and not self.upgrade):
                raise IntegrityError("Explicit --resume-with-fix required for a reviewed upgrade")


def disposition(info, job, state):
    """Separate validated completion, an incomplete audit and an eligible next action."""
    if state["unfinished"]:
        return "unknown_completion"
    if info.get("state") in ("blocked", "busy", "reconciliation_exhausted", "numeric_resolution_exhausted"):
        return info["state"]
    if info.get("action") in ("inspect_failed_call", "confirm_discarded_rewrite", "confirm_local_termination"):
        return "blocked"
    if info.get("result_stands") is True and not info.get("continuation_pending"):
        return "verified"
    if info.get("result_stands") is False and not info.get("continuation_pending"):
        if not (job.corrections and info.get("legacy_correction") and job.mode == Mode.revision):
            return "unverified"
    if state["deadline"] and state["deadline"] <= time.time():
        return "deadline"
    if info.get("state") == "evidence_exhausted":
        if not (job.strengthen_evidence and info["phase"].endswith("/reconcile")
                and not info.get("strengthening_bound")):
            return "evidence_exhausted"
    if ((state["max_calls"] is not None and state["calls"] >= state["max_calls"]) or
            state["token_stop_threshold"] and state["observed_tokens"] >= state["token_stop_threshold"]):
        return "budget_reached"
    # Exhausting experiments does not prohibit reviewing already executed work.
    # Budget.reserve enforces the correct limit separately at each reservation.
    return "resume"


def check_audit(root):
    with readonly_campaign(root) as store:
        ref = store.get("revision/reaudit")
        if not ref:
            return {}
        report = store.json(ref)
        path = root / "coe.json"
        if (path.is_symlink() or path.read_bytes() != canonical(report)
                or report["project"] != store.get("revision/input")
                or report["result_stands"] != result_stands(report["coe_checks"])):
            raise IntegrityError("Inconsistent frozen re-audit")
        return dict(result_stands=report["result_stands"], coe_checks=report["coe_checks"])


def research(job, spec, control):
    """Delegate every scientific transition and resume decision to the pinned paper engine."""
    from ..live.cli import execute as execute_study
    # The native CLI owns the paper protocol, including all readiness checks,
    # model dispatch accounting, checkpoint identity and the exclusive lock.
    try:
        execute_study(spec, job.output, allow_live=True, allow_literature_network=job.network)
    except typer.Exit as exc:
        if not (job.output / "campaign.sqlite").exists():
            raise RuntimeError("Native study preflight failed") from exc
    with readonly_campaign(job.output) as store:
        state = store.get("live_state")
        if not state or canonical(store.json(store.get("live_spec_ref"))) != canonical(spec):
            raise IntegrityError("Expected a bound paper campaign")
        return control.emit("research_" + state["status"], outcome=state.get("outcome"),
                            stage=state.get("stage"), **control.inspect())


def preflight(job, inputs):
    login = run_process(["codex", "login", "status"], 30)
    if login.code or "ChatGPT" not in login.stdout + login.stderr:
        raise PermissionError("Codex login required")
    if job.network:
        if not index_transport.configured():
            raise PermissionError("OpenAlex and Semantic Scholar credentials required")
        if inputs.config.free_index_only:
            check_allowance()
    worker = Worker(inputs)
    worker.native_volumes = job.native_volumes
    worker.check()
    return worker


def execute(job, control):
    inputs = job.inputs()
    job.validate(inputs)
    if job.mode == Mode.research:
        return research(job, inputs, control)
    info = {}
    if job.resume:
        if job.open_budget:
            with locked_store(job.output) as store:
                if store.verify() or store.json(store.get("revision/input")) != job.identity(inputs):
                    raise IntegrityError("Campaign changed during approval")
                rows = verify_operations(store)
                before = control.inspect()
                if before["unfinished"]:
                    return control.emit("unknown_completion", **before)
                open_budget.authorize(store, rows)
        info = inspect_run(inputs, job.output)
        if info["state"] == "busy":
            raise BlockingIOError("Campaign acquired by another controller")
        if job.mode == Mode.reaudit:
            info.update(check_audit(job.output))
        state = control.inspect()
        decision = disposition(info, job, state)
        if decision != "resume":
            return control.emit(decision, **state, action=info["action"],
                                 result_stands=info.get("result_stands"), checks=info.get("coe_checks"),
                                 stop_reason=info.get("stop_reason"))
    worker = preflight(job, inputs)
    with locked_store(job.output) as store:
        if job.resume:
            current = control.inspect()
            if current != state:
                raise BlockingIOError("Checkpoint advanced during preflight")
        elif store.get("revision/input"):
            raise IntegrityError("Use resume with the original campaign")
        rows = verify_operations(store)
        workflow.bind(store, inputs, job.upgrade, verify_numbers=job.mode == Mode.revision)
        if job.high:
            enable_high(store, rows)
        if job.mode == Mode.revision:
            boundary(store, rows, enable=True, coding_seconds=job.coding_seconds)
            if job.strengthen_evidence:
                store.set(strengthen.ENABLED, True)
                if info.get("state") == "evidence_exhausted":
                    strengthen.activate(store, rows)
        control.inspect()
        backend = CodexBackend(store.root, inputs.config.model, allow_live=True, route_writing=True)
        backend.cached_literature_only = not job.network
        backend.before_reserve = control.checkpoint
        backend.revision_inputs = inputs
        if job.mode == Mode.reaudit:
            report = reaudit.run(store, inputs, backend, resume_with_fix=job.upgrade)
        else:
            workflow.run(store, inputs, backend, worker, resume_with_fix=job.upgrade,
                         continue_edits=bool(job.corrections and info.get("legacy_correction")))
            key = "revision/" + audit_key(store)
            report = store.json(store.get(key + "-continued") or store.get(key))
        verify_operations(store)
        if store.verify() or report["result_stands"] != result_stands(report["coe_checks"]):
            raise IntegrityError("Final verification failed")
        terminal = store.json(report["terminal"])["outcome"] if report.get("terminal") else None
        return control.emit("verified" if report["result_stands"] else "unverified", **control.inspect(),
                            outcome=terminal, checks=report["coe_checks"], result_stands=report["result_stands"],
                            stop_reason=report.get("stop_reason"))


def supervise(job, *, wait=False, takeover=False, interval=15, version=None):
    """A bounded restart may only follow confirmed progress or a typed local interruption."""
    control = Control(job.output, job.mode.value, version=version)
    if not job.resume and (wait or takeover):
        raise ValueError("Only an initialized campaign can be adopted")
    job.validate(job.inputs())
    if job.resume:
        control.inspect()
    while True:
        lease = control.lease()
        try:
            lease.__enter__()
            break
        except BlockingIOError:
            if not takeover or job.mode == Mode.research:
                raise
            control.request_yield(interval, opening=job.open_budget)
            time.sleep(interval)
    try:
        attempts = 0
        while True:
            if job.resume:
                state = control.wait(interval, opening=job.open_budget) if wait else control.inspect()
                if locked(job.output):
                    return control.emit("busy", **state)
                if state["unfinished"]:
                    from .replay_recovery import recover
                    try:
                        if not recover(job, control):
                            return control.emit("unknown_completion", **state)
                    except (IntegrityError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                        return control.emit("unknown_completion", reason=type(exc).__name__, **state)
            control.emit("preflight")
            try:
                return execute(job, control)
            except YieldCampaign:
                return control.emit("released", **control.inspect())
            except LiveBudgetExhausted:
                return control.emit("budget_reached", **control.inspect())
            except PermissionError:
                return control.emit("credentials_required")
            except (AgentOutputError, IntegrityError, BackendError, ValueError, RuntimeError, OSError,
                    sqlite3.Error, TypeError, KeyError) as exc:
                if isinstance(exc, BlockingIOError) and wait and locked(job.output):
                    continue
                # A lost local replay can be checked under the same lease. Only the
                # next loop's frozen-request and Docker checks may settle it.
                if (job.resume and job.mode == Mode.revision and attempts < 3
                        and (type(exc) is RuntimeError or isinstance(exc, (OSError, sqlite3.OperationalError)))):
                    state = control.inspect()
                    if (state["unfinished"] == 1 and (state.get("open_approval") or job.open_budget)
                            and (state["last"] or "").startswith("experiment/coe/replay/")):
                        control.emit("checking_replay", **state)
                        time.sleep(2**attempts)
                        attempts += 1
                        continue
                # Never guess whether an external call ended. Let the native ledger
                # decide which settled provider failures can be retried.
                retry = interruption_code(exc)
                if retry and attempts < 3 and job.resume:
                    snapshot_now = control.inspect()
                    if not snapshot_now["unfinished"] and (
                            not snapshot_now["deadline"] or time.time() + 2**attempts < snapshot_now["deadline"]):
                        control.emit("retrying", reason=retry, **snapshot_now)
                        time.sleep(2**attempts)
                        attempts += 1
                        continue
                reason = type(exc).__name__
                if str(exc).startswith(("Fresh peer review needs", "Missing frozen literature", "Missing authority")):
                    reason = "literature_credentials_required"
                elif str(exc).startswith(("No successful supplementary", "No strengthened evidence")):
                    reason = "evidence_exhausted"
                elif str(exc).startswith(("Recovery strategies exhausted", "Repeated ", "Reconciliation exhausted")):
                    reason = "stalled"
                context = {}
                if (job.output / "campaign.sqlite").exists():
                    try:
                        context = control.inspect()
                    except (IntegrityError, ValueError, OSError, TypeError, KeyError, sqlite3.Error):
                        pass
                return control.emit("blocked", reason=reason, action="inspect_checkpoint", **context)
    finally:
        lease.__exit__(None, None, None)


@app.command("run")
def launch(manifest: Path, output: Path, mode: Mode = Mode.revision, resume: bool = False,
           allow_live: bool = False, allow_experiments: bool = False, allow_literature_network: bool = False,
           cached_literature_only: bool = False, wait: bool = False, takeover: bool = False,
           resume_with_fix: bool = False, all_high: bool = False, native_volumes: bool = False,
           strengthen_evidence: bool = False, continue_corrections: bool = False,
           open_budget: bool = typer.Option(False, "--open-budget", help=(
               "Persist removal of local time, call and token limits for this revision only. "
               "External allowances and review rules remain in effect.")),
           coding_seconds: int | None = typer.Option(None, min=30, max=7200),
           poll_seconds: int = typer.Option(15, min=2, max=300)):
    """Run one campaign. Use --resume --wait to adopt work after its current owner releases it."""
    if not (allow_live and allow_experiments and allow_literature_network != cached_literature_only):
        raise typer.BadParameter("Specify live, experiment and exactly one literature permission")
    if (takeover or continue_corrections or open_budget) and not (resume and resume_with_fix):
        raise typer.BadParameter("Reviewed handoff requires --resume --resume-with-fix")
    job = Job(manifest.absolute(), output.absolute(), mode, resume, allow_literature_network, resume_with_fix,
              all_high, native_volumes, coding_seconds, continue_corrections, strengthen_evidence, open_budget)
    try:
        result = supervise(job, wait=wait or takeover, takeover=takeover, interval=poll_seconds)
    except (OSError, ValueError, IntegrityError, sqlite3.Error, KeyError, TypeError) as exc:
        result = dict(phase="blocked", reason=type(exc).__name__)
    typer.echo(json.dumps(result))
    if result["phase"] not in ("verified", "research_complete", "released"):
        raise typer.Exit(2)


@app.command("status")
def status(output: Path):
    """Read the live operation, budget and supervisor status. Does not acquire the writer lock."""
    try:
        _, state = snapshot(output)
        report = read(control_dir(output) / "status.json")
        typer.echo(json.dumps(dict(supervisor=report, active=locked(output), **state)))
    except (OSError, ValueError, IntegrityError, sqlite3.Error, KeyError, TypeError):
        typer.echo(json.dumps(dict(phase="blocked", action="inspect_checkpoint")))
        raise typer.Exit(2) from None


@app.command("decisions")
def decisions(output: Path):
    """Show this study's decisions and evidence fingerprints in execution order."""
    from ..research.harness import history
    from .recovery import existing
    try:
        existing(output)
        with readonly_campaign(output) as store:
            store.db.execute("BEGIN")
            typer.echo(json.dumps(list(history(store))))
    except (OSError, ValueError, IntegrityError, sqlite3.Error, KeyError, TypeError):
        typer.echo(json.dumps(dict(phase="blocked", action="inspect_checkpoint")))
        raise typer.Exit(2) from None
