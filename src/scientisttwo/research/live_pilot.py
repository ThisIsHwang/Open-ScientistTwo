"""Explicit live pilots using the existing controller and isolated CPU runner.

The legacy Profile remains an experiment-resource contract. Only this separate
entrypoint authorizes live agents. Its direct local executor reuses the durable
model ledger without a filesystem queue, SSH, or a shared-filesystem handoff.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import shutil
import sqlite3
import time
from typing import Literal
import uuid

from pydantic import ConfigDict, Field, model_validator

from ..backends import BackendError, CodexBackend
from ..live.adapters import implementation_identity
from ..live.models import Source, LiveSpec
from ..models import Profile, Record, TaskSpec
from ..process import ProcessResult, run_process
from ..store import IntegrityError, canonical, digest, file_digest
from ..studies import media_relay as relay
from .literature import LiteratureConfig, SourceRecord
from .policy import LOCAL_PAPER_MAX_TOKENS, PAPER_PROFILE, ResearchPolicy
from .writer_models import ORCHESTRA_ROLES, codex_effort, codex_model, routed_config, routed_effort_config, writer_models
from . import codex_retry, controller_resume, paper_tools
from ..providers.config import ModelProvider


INHERITED_ACCOUNTING_VERSION = "scientisttwo-inherited-model-accounting-v1"


class LocalPilotPolicy(relay.RelayPolicy):
    """Local pilots may use the exact writer pair or a historical single model."""
    legacy_writer = False

    def __post_init__(self):
        super().__post_init__()
        if self.allowed_models not in ((self.model,), writer_models(self.model, legacy=self.legacy_writer)):
            raise relay.RelayError("Invalid direct pilot model policy")

    def model_for_request(self, role, inputs):
        if self.allowed_models == writer_models(self.model, legacy=self.legacy_writer):
            return codex_model(self.model, role, inputs, legacy=self.legacy_writer)
        return self.model

    def effort_for_request(self, role, inputs):
        if self.allowed_models == writer_models(self.model, legacy=self.legacy_writer):
            return codex_effort(self.model, role, inputs, legacy=self.legacy_writer)
        return super().effort_for_request(role, inputs)


class LocalPaperPolicy(LocalPilotPolicy):
    """Direct paper campaigns only. Queue policies retain their own ceiling."""
    MAX_TOKEN_THRESHOLD = LOCAL_PAPER_MAX_TOKENS


@dataclass(frozen=True, kw_only=True)
class DedicatedPaperPolicy(LocalPaperPolicy):
    """Bind a dedicated upstream model to the ledger, including when it equals the base."""
    MAX_CALL_SECONDS = 3600
    ALLOW_OPEN_TOKENS = True
    orchestra_model: str

    def __post_init__(self):
        relay.RelayPolicy.__post_init__(self)
        if self.allowed_models != tuple(dict.fromkeys((*writer_models(self.model), self.orchestra_model))):
            raise relay.RelayError("Invalid dedicated PaperOrchestra model policy")

    def model_for_request(self, role, inputs):
        return self.orchestra_model if role in ORCHESTRA_ROLES else codex_model(self.model, role, inputs)

    def effort_for_request(self, role, inputs):
        return "max" if role in ORCHESTRA_ROLES else codex_effort(self.model, role, inputs)


def orchestra_options(config):
    model = getattr(config.workflow, "paperorchestra_codex_model", None)
    if model is None:
        return {}
    if not routed_effort_config(config) or config.workflow.profile != PAPER_PROFILE or config.workflow.version != 2:
        raise IntegrityError("Dedicated PaperOrchestra model requires a routed direct paper study")
    return {"orchestra_model": model}


class _LegacyPilotPolicy(LocalPilotPolicy):
    legacy_writer = True


class _LegacyPaperPolicy(LocalPaperPolicy):
    legacy_writer = True


def direct_policy_type(config):
    if orchestra_options(config):
        return DedicatedPaperPolicy
    # The base and writer can coincide. Their allowlist alone cannot identify the epoch.
    if config.workflow.profile == PAPER_PROFILE:
        return LocalPaperPolicy if routed_effort_config(config) else _LegacyPaperPolicy
    if not routed_config(config):
        return relay.RelayPolicy
    return LocalPilotPolicy if routed_effort_config(config) else _LegacyPilotPolicy


def direct_models(config):
    if options := orchestra_options(config):
        return tuple(dict.fromkeys((*writer_models(config.model), options["orchestra_model"])))
    if routed_config(config):
        return writer_models(config.model, legacy=not routed_effort_config(config))
    return (config.model,)


def direct_policy_from_mapping(config, value):
    """Recover the policy under the source epoch that authorized these calls."""
    policy = direct_policy_type(config).from_mapping(value)
    if (policy.model != config.model or policy.allowed_models != direct_models(config)
            or getattr(policy, "orchestra_model", None) != orchestra_options(config).get("orchestra_model")
            or policy.source_sha256 != digest(canonical(config.implementation))):
        raise IntegrityError("Direct pilot models differ from the frozen implementation")
    return policy


def _validated_dispatches(items, policy, *, paper_harness=False, tool_bindings=None,
                          verified_timeouts=None):
    """Validate immutable dispatch triplets under their actual source epoch."""
    records, identifiers, figures = [], set(), set()
    for claim, receipt, response in items:
        request = claim["request"]
        identity = relay.validate_request(request, policy, paper_harness=paper_harness)
        process, output = relay.validate_response(response, request)
        if request["role"] == "paperorchestra_model":
            expected_media = [
                {key: item[key] for key in ("filename", "mime_type", "sha256", "bytes")}
                for item in request["media"]
            ]
            if receipt.get("media", []) != expected_media:
                raise IntegrityError("Writer dispatch receipt differs from the admitted image attachments")
        if paper_harness and process["code"] == 0:
            enabled = paper_tools.enabled(request["role"], json.loads(request["prompt"])["inputs"])
            execution = request["role"] == paper_tools.EXECUTION_ROLE
            sanitized, error = relay.safe_events(process["stdout"], paper_tools_enabled=enabled,
                                                   execution=execution)
            if error:
                raise IntegrityError("Unexpected tool activity in the paper ledger")
            if enabled:
                events = [json.loads(line) for line in sanitized.splitlines()]
                proof = (receipt.get("cli_diagnostics") or {}).get("paper_harness")
                if (not output or not paper_tools.completed(events, execution=execution)
                        or proof != paper_tools.trace(output.encode(), events)):
                    raise IntegrityError("Invalid paper tool receipt or staged output")
                if tool_bindings is not None:
                    from ..backends import STRUCTURED_WIRE_CONTRACT_KEY
                    inputs = json.loads(request["prompt"])["inputs"]
                    inputs.pop(STRUCTURED_WIRE_CONTRACT_KEY, None)
                    binding = (request["role"], digest(canonical(inputs)),
                               digest(request["prompt"].encode()), proof["artifact_sha256"],
                               tuple(proof["tools"]))
                    tool_bindings[binding] += 1
        identifier = request["request_id"]
        if identifier in identifiers:
            raise IntegrityError("Duplicate inherited/current model dispatch identity")
        identifiers.add(identifier)
        if verified_timeouts is not None and paper_harness and relay.figure_request(request):
            figures.add(identifier)
        unknown = (verified_timeouts is not None and identifier in verified_timeouts
                   and receipt.get("usage_status") == "unknown" and receipt.get("observed_tokens") is None)
        known = (receipt.get("usage_status") == "known" and type(receipt.get("observed_tokens")) is int
                 and receipt["observed_tokens"] >= 0)
        if (claim.get("request_sha256") != identity or receipt.get("request_sha256") != identity
                or receipt.get("status") != "completed" or not (known or unknown)
                or receipt.get("synthetic") is not False or receipt.get("model") != request["model"]
                or receipt.get("reasoning_effort") != policy.effort_for_wire(request)
                or receipt.get("returncode") != process["code"]
                or receipt.get("source_sha256", policy.source_sha256) != policy.source_sha256
                or receipt.get("relay_sha256", policy.relay_sha256) != policy.relay_sha256
                or not relay._finite(receipt.get("started_at"))
                or receipt["started_at"] > request["deadline"]):
            raise IntegrityError("Model dispatch provenance/completion/usage is unknown or inconsistent")
        # Successful raw CLI completions preserve their sanitized usage events.
        # Known failed CLI costs remain receipt-backed, never silently zeroed.
        if process["code"] == 0 and relay.usage_tokens(process["stdout"]) != receipt["observed_tokens"]:
            raise IntegrityError("Model dispatch usage differs from its completed response")
        records.append((identifier, receipt))
    records.sort(key=lambda row: row[1]["started_at"])
    tokens, missing = 0, []
    active = {}
    for identifier, receipt in records:
        # An in-flight figure consumes a call but its tokens are not yet observed.
        # Reconstruct the precise pending set independently from receipt times.
        active = {key: prior for key, prior in active.items()
                  if prior["completed_at"] > receipt["started_at"]}
        if (receipt.get("concurrent_figures", []) != sorted(active)
                or active and (identifier not in figures or len(active) >= 5)):
            raise IntegrityError("Concurrent figure dispatches do not reconcile")
        observed = tokens - sum(r["observed_tokens"] or 0 for r in active.values())
        unknown = sorted(set(missing) - active.keys())
        if policy.token_stop_threshold is not None and observed >= policy.token_stop_threshold:
            raise IntegrityError("A model call started after its source epoch token threshold")
        if receipt.get("prior_observed_tokens", observed) != observed:
            raise IntegrityError("Model dispatch prior usage does not reconcile")
        if verified_timeouts is not None and (
            receipt["prior_unknown_calls"] != len(unknown)
            or receipt["prior_unknown_sha256"] != digest(canonical(unknown))
            or unknown and receipt["allow_timeout_retries"] is not True
        ):
            raise IntegrityError("Prior unknown timeout usage or approval does not reconcile")
        if identifier in figures:
            active[identifier] = receipt
        if receipt["usage_status"] == "unknown":
            missing.append(identifier)
        else:
            tokens += receipt["observed_tokens"]
    if len(records) > policy.max_calls:
        raise IntegrityError("Model dispatch count exceeds its source epoch policy")
    return {"calls": len(records), "tokens": tokens, "request_ids": sorted(identifiers),
            **({"unknown_calls": sorted(missing)} if missing else {})}


def paper_dispatches(store, config, *, completed=False, allow_timeout_retries=False):
    """Validate local paper dispatches without starting a model or retaining large prompts."""
    root = store.root / "model-ledger"
    bindings = Counter()

    def records():
        for folder in (root / "claims").iterdir():
            if folder.is_symlink() or not folder.is_dir():
                raise IntegrityError("Invalid paper dispatch directory")
            claim = relay.read_json(folder / "claim.json", relay.REQUEST_LIMIT + 4096)
            if folder.name != claim["request"]["request_id"]:
                raise IntegrityError("Changed paper dispatch identity")
            dispatch = relay.read_json(folder / "dispatch.json", 16384)
            response = relay.read_json(folder / "response.json", relay.RESPONSE_LIMIT)
            if expected is not None:
                proof = codex_retry.reconcile_dispatch(store, policy, expected, claim, dispatch, response)
                if proof["timeout"]:
                    verified_timeouts.add(proof["request_id"])
            from . import diagram
            req = claim["request"]
            if req["role"] == paper_tools.EXECUTION_ROLE:
                from .agent_execution import verify_dispatch
                verify_dispatch(store, req, dispatch, response["response"], expires_at=policy.expires_at)
            elif {"experiment_wait_seconds", "paper_execution"} & (dispatch.get("cli_diagnostics") or {}).keys():
                raise IntegrityError("Unexpected development receipt outside the experiment executor")
            if diagram.enabled(req["role"], json.loads(req["prompt"])["inputs"]):
                if not dispatch["returncode"]:
                    diagram.verify(root, dispatch, response)
                    from ..backends import STRUCTURED_WIRE_CONTRACT_KEY
                    inputs = json.loads(req["prompt"])["inputs"]
                    inputs.pop(STRUCTURED_WIRE_CONTRACT_KEY, None)
                    bindings[(req["role"], digest(canonical(inputs)), digest(req["prompt"].encode()),
                              response["response_sha256"], (diagram.MODEL_TOOL,))] += 1
            elif (dispatch.get("cli_diagnostics") or {}).get("paper_diagram"):
                raise IntegrityError("Unexpected diagram receipt outside rendering")
            yield claim, dispatch, response

    try:
        policy = direct_policy_from_mapping(config, relay.read_json(root / "policy.json", 4096))
        if (policy.source_sha256 != digest(canonical(config.implementation))
                or policy.expires_at != store.get("live_deadline") or policy.max_calls != config.max_calls
                or policy.call_seconds != config.call_seconds
                or policy.token_stop_threshold != config.token_stop_threshold):
            raise IntegrityError("Paper ledger does not match the frozen policy")
        expected = (codex_retry.reconcile(store, policy, completed=completed)
                    if codex_retry.enabled(store, config) else None)
        verified_timeouts = set() if expected is not None else None
        totals = _validated_dispatches(records(), policy, paper_harness=True, tool_bindings=bindings,
                                       verified_timeouts=verified_timeouts)
        if expected:
            raise IntegrityError("Missing physical Codex dispatches")
        unknown = totals.get("unknown_calls", [])
        if unknown and not (completed or allow_timeout_retries):
            raise BackendError("A verified timeout has unknown usage. Resume with --allow-timeout-retries "
                               "only if accepting possible additional charges.")
        if completed:
            summary = store.json(store.get("live_pilot_model_accounting"))
            if (canonical(summary["policy"]) != canonical(asdict(policy))
                    or summary["usage_complete"] is not (not unknown) or summary["unknown_calls"] != unknown
                    or (verified_timeouts is not None
                        and summary["total_tokens"] != (None if unknown else totals["tokens"]))
                    or summary["claimed_calls"] != totals["calls"]
                    or summary["completed_receipts"] != totals["calls"]
                    or summary["known_observed_tokens"] != totals["tokens"]):
                raise IntegrityError("Paper ledger does not match the completed accounting report")
    except (relay.RelayError, OSError, ValueError, KeyError, TypeError) as exc:
        raise IntegrityError("Invalid or incomplete paper model ledger") from exc
    return bindings


def validate_inherited_model_accounting(store, config, deadline=None):
    """Verify a single closed parent epoch without reading its live directory.

    Parent receipts retain the parent source/policy identities. The child owns
    only new dispatches; copied controller operations are never charged again.
    """
    ref = store.get("inherited_model_accounting_ref")
    if ref is None:
        return {"manifest_ref": None, "calls": 0, "tokens": 0, "request_ids": [], "artifact_hashes": {}}
    manifest = store.json(ref)
    expected = {"schema_version", "parent_root", "parent_spec_ref", "parent_policy_ref", "claims",
                "parent_deadline", "parent_summary_ref", "parent_operations_ref", "parent_snapshot_ref",
                "source_epoch", "includes_prior_epochs"}
    if (set(manifest) != expected or manifest["schema_version"] != INHERITED_ACCOUNTING_VERSION
            or manifest["source_epoch"] != "parent" or manifest["includes_prior_epochs"] is not False
            or not isinstance(manifest["parent_root"], str) or not Path(manifest["parent_root"]).is_absolute()
            or not isinstance(manifest["claims"], list) or not 1 <= len(manifest["claims"]) <= 1000):
        raise IntegrityError("Unsupported or incomplete inherited model accounting manifest")
    artifact_refs = {ref, *[manifest[name] for name in (
        "parent_spec_ref", "parent_policy_ref", "parent_summary_ref", "parent_operations_ref", "parent_snapshot_ref")]}
    parent = LiveSpec.model_validate(store.json(manifest["parent_spec_ref"]))
    policy = direct_policy_from_mapping(parent, store.json(manifest["parent_policy_ref"]))
    deadline = store.get("live_deadline") if deadline is None else deadline
    same_limits = ("model", "max_calls", "token_stop_threshold", "call_seconds", "campaign_seconds", "max_experiments")
    if (any(getattr(parent, key) != getattr(config, key) for key in same_limits)
            or manifest["parent_deadline"] != deadline or policy.expires_at != deadline
            or policy.max_calls != parent.max_calls or policy.token_stop_threshold != parent.token_stop_threshold
            or policy.call_seconds != parent.call_seconds
            or policy.source_sha256 != digest(canonical(parent.implementation))
            or policy.relay_sha256 != parent.implementation.get("studies/media_relay.py")):
        raise IntegrityError("Inherited policy differs from its frozen parent source or carried global limits")
    items = []
    for entry in manifest["claims"]:
        if not isinstance(entry, dict) or set(entry) != {"claim_ref", "dispatch_ref", "response_ref"}:
            raise IntegrityError("Incomplete inherited dispatch artifact triplet")
        artifact_refs.update(entry.values())
        items.append(tuple(store.json(entry[key]) for key in ("claim_ref", "dispatch_ref", "response_ref")))
    totals = _validated_dispatches(items, policy, paper_harness=(
        parent.workflow.profile == PAPER_PROFILE and "research/paper_tools.py" in parent.implementation))
    summary = store.json(manifest["parent_summary_ref"])
    if (summary.get("ledger") != str(Path(manifest["parent_root"]) / "model-ledger")
            or summary.get("transport") != "direct_local_no_queue"
            or canonical(summary.get("policy")) != canonical(asdict(policy))
            or not summary.get("usage_complete") or summary.get("unknown_calls")
            or summary.get("claimed_calls") != totals["calls"]
            or summary.get("completed_receipts") != totals["calls"]
            or summary.get("known_observed_tokens") != totals["tokens"]):
        raise IntegrityError("Inherited dispatches omit or contradict the closed parent accounting")
    operations = store.json(manifest["parent_operations_ref"])
    if (not isinstance(operations, list) or any(not isinstance(row, dict) for row in operations)
            or len({row.get("key") for row in operations}) != len(operations)):
        raise IntegrityError("Invalid inherited controller-operation snapshot")
    # Verify the exact captured SQLite epoch, not merely a claimed list of rows.
    store.read(manifest["parent_snapshot_ref"])
    snapshot_path = store.root / manifest["parent_snapshot_ref"]
    database = sqlite3.connect(snapshot_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    database.row_factory = sqlite3.Row
    try:
        snapshot_rows = [dict(row) for row in database.execute("SELECT * FROM live_operations ORDER BY key")]
        metadata = {row["key"]: json.loads(row["value"]) for row in database.execute(
            "SELECT key,value FROM metadata WHERE key IN ('live_spec_ref','live_deadline','live_pilot_model_accounting','inherited_model_accounting_ref')")}
    finally:
        database.close()
    if (snapshot_rows != sorted(operations, key=lambda row: row["key"])
            or metadata.get("live_spec_ref") != manifest["parent_spec_ref"]
            or metadata.get("live_deadline") != deadline
            or metadata.get("live_pilot_model_accounting") != manifest["parent_summary_ref"]
            or metadata.get("inherited_model_accounting_ref") is not None):
        raise IntegrityError("Inherited accounting does not match its single original SQLite epoch")
    for row in operations:
        actual = store.db.execute("SELECT * FROM live_operations WHERE key=?", (row["key"],)).fetchone()
        if actual is None or dict(actual) != row or row.get("status") == "running":
            raise IntegrityError("Inherited controller operation was lost, changed or remains ambiguous")
    models = [row for row in operations if row["kind"] == "model"]
    if len(models) < totals["calls"] or sum(row["tokens"] for row in models) > totals["tokens"]:
        raise IntegrityError("Inherited model dispatches do not reconcile with controller operations")
    return {**totals, "manifest_ref": ref, "parent_root": manifest["parent_root"],
            "parent_policy": asdict(policy), "parent_spec_ref": manifest["parent_spec_ref"],
            "operations_ref": manifest["parent_operations_ref"],
            "artifact_hashes": {name: digest(store.read(name)) for name in sorted(artifact_refs)}}


class LivePilotOptions(Record):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    model: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/+@-]{0,255}$")
    provider: ModelProvider = Field(default_factory=ModelProvider)
    max_calls: int = Field(ge=1, le=1000)
    token_stop_threshold: int = Field(gt=0, le=10_000_000)
    campaign_seconds: float = Field(gt=0, le=14_400)
    call_seconds: float = Field(gt=0, le=600)
    max_experiments: int = Field(default=30, ge=1, le=100)
    workflow: ResearchPolicy
    limitation_rounds: int = Field(default=1, ge=1, le=16)
    search_rounds: int = Field(default=2, ge=1, le=4)
    success_target: int = Field(default=4, ge=1, le=4)
    engineering_retries: int = Field(default=1, ge=0, le=2)
    model_retries: Literal[0] = 0
    agent_output_retries: int = Field(default=1, ge=0, le=1)
    ablation_refinements: int = Field(default=0, ge=0, le=1)
    review_rounds: int = Field(default=1, ge=0, le=2)
    meta_refinements: int = Field(default=1, ge=0, le=1)
    manuscript_revisions: int = Field(default=1, ge=0, le=2)
    supplementary_seed_count: int = Field(default=2, ge=1, le=32)
    max_prompt_chars: int = Field(default=600_000, ge=1000, le=1_000_000)
    history_code_chars: int = Field(default=4000, ge=0, le=100000)
    log_tail_chars: int = Field(default=4000, ge=0, le=100000)
    sources: list[Source] = Field(default_factory=list, max_length=20)
    frozen_literature: list[SourceRecord] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def explicit_live_scope(self):
        from ..providers.config import assert_credential_free
        assert_credential_free(self.provider, self.model_dump(mode="json"))
        if self.provider.kind == "codex":
            import re
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,99}", self.model):
                raise ValueError("Codex model identifier exceeds its frozen CLI transport contract")
        if self.model.startswith(("scripted", "fixture")):
            raise ValueError("Live pilot options require an explicit non-fixture model identifier")
        if self.workflow.profile == "offline-pilot" or self.workflow.network_literature:
            raise ValueError("A live pilot requires a research workflow with frozen local literature")
        if (self.provider.kind != "codex" and self.workflow.writer_backend == "paperorchestra"
                and not self.provider.vision):
            raise ValueError("PaperOrchestra requires a model provider with vision enabled")
        literature = LiteratureConfig.model_validate(self.workflow.literature)
        if literature.providers != ["local"]:
            raise ValueError("This live pilot entrypoint permits only frozen local literature")
        ids = [source.id for source in [*self.sources, *self.frozen_literature]]
        if len(ids) != len(set(ids)) or "task" in ids:
            raise ValueError("Pilot literature/source IDs must be distinct; task is reserved")
        if any(source.content_ref is not None for source in self.frozen_literature):
            raise ValueError("Frozen pilot literature must contain inline passages, not foreign artifact references")
        return self

    def config_values(self):
        return {**self.model_dump(mode="json", exclude={"frozen_literature"}),
                "engine_version": "research-v2", "mode": "research"}


class DirectPilotExecutor:
    """Synchronous LocalService transport with durable call/usage receipts."""
    def __init__(self, root, config, deadline, *, executable="codex", executor=run_process,
                 allow_live=False, accounting_store=None, allow_timeout_retries=False):
        if not allow_live:
            raise ValueError("Direct live pilot execution requires explicit allow_live=True")
        command = shutil.which(str(executable))
        if command is None:
            raise ValueError("The explicitly selected Codex executable is unavailable")
        self.accounting_store, self.config, self.deadline = accounting_store, config, deadline
        if accounting_store is not None and Path(root).resolve() != accounting_store.root / "model-ledger":
            raise IntegrityError("Model ledger differs from its accounting store")
        if accounting_store is None and (Path(root).parent / "campaign.sqlite").is_file():
            db = sqlite3.connect((Path(root).parent / "campaign.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
            try:
                inherited = db.execute("SELECT value FROM metadata WHERE key='inherited_model_accounting_ref'").fetchone()
            finally:
                db.close()
            if inherited is not None:
                raise IntegrityError("Inherited model accounting requires its verified campaign store")
        self.inherited = (validate_inherited_model_accounting(accounting_store, config, deadline)
                          if accounting_store is not None else
                          {"manifest_ref": None, "calls": 0, "tokens": 0, "request_ids": [], "artifact_hashes": {}})
        calls = config.max_calls - self.inherited["calls"]
        tokens = config.token_stop_threshold
        if tokens is None:
            if (not orchestra_options(config) or self.inherited["manifest_ref"]
                    or (accounting_store is not None and accounting_store.get("seed_prefix_ref"))):
                raise IntegrityError("Open tokens require a direct dedicated paper execution without inherited limits")
        else:
            tokens -= self.inherited["tokens"]
        if calls <= 0 or (tokens is not None and tokens <= 0):
            raise relay.RelayError("Inherited dispatches exhausted the unchanged global model budget")
        self.seed_history = None
        if accounting_store is not None and (ref := accounting_store.get("seed_prefix_ref")):
            from .seed_checkpoint import check_prefix, require
            require(not self.inherited["manifest_ref"], "duplicate continuation accounting")
            history = check_prefix(accounting_store.db, accounting_store.root, ref)
            require(history["deadline"]==deadline and config.call_seconds==1800, "changed deadline or timeout")
            # The controller already counts successful imported operations. A fresh
            # local relay can only spend the smaller, unconsumed segment allowance.
            calls -= history["replayed_calls"]
            tokens -= history["recorded_tokens"]
            require(calls==history["max_new_calls"] and tokens==history["stop_after_new_tokens"], "budget drift")
            self.seed_history = history
        self.policy = direct_policy_type(config)(
            run_id="pilot-" + digest(str(Path(root).resolve()).encode())[:32],
            expires_at=deadline, model=config.model, allowed_models=direct_models(config),
            source_sha256=digest(canonical(config.implementation)),
            relay_sha256=file_digest(Path(relay.__file__)), max_calls=calls,
            token_stop_threshold=tokens, call_seconds=config.call_seconds, **orchestra_options(config))
        self.paper_harness = config.workflow.profile == PAPER_PROFILE
        self.service = relay.LocalService(Path(root), self.policy, executable=command,
                                          executor=executor, allow_live=True,
                                          paper_harness=self.paper_harness)
        local_paper = accounting_store is not None and codex_retry.enabled(accounting_store, config)
        if type(allow_timeout_retries) is not bool or (allow_timeout_retries and not local_paper):
            raise ValueError("Timeout retries are restricted to new direct local ScientistTwo paper runs")
        self.paper_attempts = (codex_retry.LocalPaperAttempts(
            accounting_store, self.service, allow_timeout_retries=allow_timeout_retries) if local_paper else None)

    def __call__(self, argv, timeout, *, stdin=None):
        if self.accounting_store is not None:
            if validate_inherited_model_accounting(self.accounting_store, self.config, self.deadline) != self.inherited:
                raise IntegrityError("Inherited accounting changed after executor construction")
            if self.accounting_store.get("contract_repair_manifest_ref"):
                from .contract_repair import require_repair_dispatch_gate
                require_repair_dispatch_gate(self.accounting_store)
        if not isinstance(argv, list) or "--cd" not in argv[:-1] or "--model" not in argv[:-1]:
            raise relay.RelayError("Unexpected direct pilot invocation")
        directory = Path(argv[argv.index("--cd") + 1])
        model = argv[argv.index("--model") + 1]
        images = [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "--image"]
        if model not in self.policy.allowed_models:
            raise relay.RelayError("Direct pilot argv differs from the fixed local transport")
        relay.private_directory(directory)
        schema = relay.read_json(directory / "response-schema.json", relay.SCHEMA_LIMIT, private=False)
        prompt = relay.validated_prompt(stdin, schema, paper_harness=self.paper_harness)
        role = prompt["role"]
        if model != self.policy.model_for_request(role, prompt["inputs"]):
            raise relay.RelayError("Direct pilot model differs from the frozen policy for its role")
        effort = self.policy.effort_for_request(role, prompt["inputs"])
        if argv != relay.cli_argv("codex", directory, model, images=images, effort=effort):
            raise relay.RelayError("Direct pilot argv differs from the fixed local transport")
        if role == paper_tools.EXECUTION_ROLE:
            from . import agent_execution
            if (self.accounting_store is None or file_digest(Path(agent_execution.__file__)) !=
                    self.config.implementation.get("research/agent_execution.py")):
                raise IntegrityError("Experiment dispatch requires the frozen local runner")
            agent_execution.active_execution(prompt["inputs"], store=self.accounting_store)
        if self.paper_harness and file_digest(Path(paper_tools.__file__)) != self.config.implementation.get(
            "research/paper_tools.py"
        ):
            raise IntegrityError("The paper tool server differs from the frozen implementation")
        media = relay._stage_request_media(images, directory)
        now = time.time()
        if not relay._finite(timeout) or not 0 < timeout <= self.policy.call_seconds:
            raise relay.RelayError("Direct model timeout exceeds the frozen call ceiling")
        deadline = min(now + timeout, self.policy.expires_at)
        if deadline <= now:
            return ProcessResult(**relay._result(124, timed_out=True, stderr="Direct pilot deadline expired"))
        request = {"schema_version": 2, "request_id": uuid.uuid4().hex,
                   "policy_sha256": self.policy.identity, "run_id": self.policy.run_id,
                   "model": model, "role": role, "created_at": now,
                   "deadline": deadline, "timeout": timeout, "prompt": stdin, "schema": schema,
                   "source_sha256": self.policy.source_sha256, "media": media}
        response = (self.paper_attempts or self.service).serve(request)
        process, output = relay.validate_response(response, request)
        if output is not None:
            with (directory / "response.json").open("x") as stream:
                stream.write(output)
        return ProcessResult(**process)

    def accounting(self):
        receipts, unknown = [], []
        for entry in sorted(self.service.claims.iterdir()):
            if not (entry / "dispatch.json").is_file():
                unknown.append(entry.name)
                continue
            receipt = relay.read_json(entry / "dispatch.json", 16384)
            receipts.append(receipt)
            if receipt.get("usage_status") != "known":
                unknown.append(entry.name)
        summary = {"source": "durable-local-model-ledger", "ledger": str(self.service.state),
                "claimed_calls": len(list(self.service.claims.iterdir())),
                "completed_receipts": len(receipts), "unknown_calls": unknown,
                "known_observed_tokens": sum(r["observed_tokens"] for r in receipts if r.get("usage_status") == "known"),
                "usage_complete": not unknown, "policy": asdict(self.policy),
                "transport": "direct_local_no_queue"}
        if self.paper_attempts:
            summary["total_tokens"] = None if unknown else summary["known_observed_tokens"]
        if self.seed_history is not None:
            h=self.seed_history
            summary.update(local_usage_complete=summary["usage_complete"], usage_complete=False,
                prior_successful_calls=h["replayed_calls"], prior_failed_calls=1, prior_unknown_tokens=None,
                prior_observed_tokens=h["recorded_tokens"], reserved_tokens=h["reserved_tokens"],
                total_attempts_including_parent=summary["claimed_calls"]+h["replayed_calls"]+1,
                total_known_tokens_including_parent=summary["known_observed_tokens"]+h["recorded_tokens"],
                prior_evidence_ref=self.accounting_store.get("seed_prefix_ref"))
        if self.inherited["manifest_ref"] is not None:
            summary.update(source="composite-direct-local-model-ledger",
                inherited_model_accounting_ref=self.inherited["manifest_ref"],
                inherited_claimed_calls=self.inherited["calls"], inherited_known_observed_tokens=self.inherited["tokens"],
                local_claimed_calls=summary["claimed_calls"], local_completed_receipts=summary["completed_receipts"],
                local_known_observed_tokens=summary["known_observed_tokens"],
                global_max_calls=self.config.max_calls, global_token_stop_threshold=self.config.token_stop_threshold)
            summary["claimed_calls"] += self.inherited["calls"]
            summary["completed_receipts"] += self.inherited["calls"]
            summary["known_observed_tokens"] += self.inherited["tokens"]
        return summary


def _verify_prepared_sources(store, config):
    if config.implementation != implementation_identity() or store.verify():
        raise IntegrityError("Live research source or registered evidence changed")
    if store.get("live_spec_ref") and store.json(store.get("live_spec_ref")) != config.model_dump(mode="json"):
        raise IntegrityError("Live research specification changed")


def run_prepared_live(store, config, adapter, runner, *, allow_live=False, executable="codex",
                      process_executor=run_process, allow_network_literature=False,
                      allow_timeout_retries=False, mixed_writer=None):
    """Run a prepared research-v2 campaign through durable local model accounting.

    Native benchmark and bundled-pilot entrypoints share this dispatch boundary.
    Preparation, offline validation and completed resume never create a backend.
    """
    if not allow_live:
        raise ValueError("Live research calls require explicit allow_live=True")
    if type(allow_timeout_retries) is not bool or (allow_timeout_retries and not codex_retry.enabled(store, config)):
        raise ValueError("Timeout retries are restricted to new direct local ScientistTwo paper runs")
    if config.engine_version != "research-v2":
        raise ValueError("Durable prepared execution requires research-v2")
    if config.model_retries != 0 or (config.token_stop_threshold is None and not orchestra_options(config)):
        raise ValueError("Live research requires an explicit positive token_stop_threshold and model_retries=0")
    if config.model.startswith(("scripted", "fixture")):
        raise ValueError("Live research requires an explicit non-fixture model identifier")
    _verify_prepared_sources(store, config)
    if mixed_writer is not None and not codex_retry.enabled(store, config):
        raise ValueError("Mixed writer requires direct ScientistTwo execution")
    if store.get("mixed_writer_policy") and mixed_writer is None:
        raise IntegrityError("Resume requires the saved mixed writer policy")
    if config.provider.kind != "codex" and any(store.get(key) for key in (
        "inherited_model_accounting_ref", "contract_repair_manifest_ref", "study_plan_ref",
        "study_compute_budget", "native_binding_recovery_manifest_ref",
    )):
        raise IntegrityError("API providers require their own campaign; Codex repair/study ledgers cannot be reused")
    if store.get("inherited_model_accounting_ref"):
        validate_inherited_model_accounting(store, config)
    state = store.get("live_state", {})
    if state.get("status") == "complete":
        # Even the backend/executor constructor is skipped on completed resume.
        return state
    if config.workflow.profile == PAPER_PROFILE and (
        (store.root / "model-ledger").exists() or store.get("live_pilot_model_accounting")
        or store.db.execute("SELECT 1 FROM calls WHERE key LIKE 'paper-dispatch/%' LIMIT 1").fetchone()
    ):
        paper_dispatches(store, config, allow_timeout_retries=allow_timeout_retries)
    if config.provider.kind != "codex":
        if executable != "codex":
            raise ValueError("Selecting a CLI executable applies only to the Codex provider")
        if config.workflow.writer_backend == "paperorchestra" and not config.provider.vision:
            raise ValueError("PaperOrchestra requires a model provider with vision enabled")
        from ..providers.backend import APIBackend
        from .controller import ResearchController
        runner.budget.remaining()
        backend = APIBackend(store, config, allow_live=True, process_executor=process_executor)
        controller = ResearchController(store, config, adapter, backend, runner, budget=runner.budget,
                                        allow_network_literature=allow_network_literature)
        try:
            return controller.run()
        finally:
            store.set("api_model_accounting_ref",
                      store.put_json(backend.accounting(), "api-model-accounting"))
    if store.get("contract_repair_manifest_ref"):
        from .contract_repair import ContractRepairBudget
        runner.budget = ContractRepairBudget(runner.budget)
    from .controller import ResearchController

    def verify_restart():
        _verify_prepared_sources(store, config)
        paper_dispatches(store, config, allow_timeout_retries=allow_timeout_retries)

    prior_executable = None
    while True:
        runner.budget.remaining()  # Commit the one campaign deadline before dispatch.
        executor = DirectPilotExecutor(store.root / "model-ledger", config, store.get("live_deadline"),
                                       executable=executable, executor=process_executor, allow_live=True,
                                       accounting_store=store, allow_timeout_retries=allow_timeout_retries)
        if prior_executable and executor.service.executable_sha256 != prior_executable:
            raise IntegrityError("Local Codex executable changed during controller recovery")
        backend = CodexBackend(store.root / "agent", config.model, allow_live=True,
                               timeout=config.call_seconds, executor=executor,
                               route_writing=routed_config(config), **orchestra_options(config),
                               legacy_writer=routed_config(config) and not routed_effort_config(config),
                               paper_harness=config.workflow.profile == PAPER_PROFILE)
        controller = ResearchController(store, config, adapter, backend, runner, budget=runner.budget,
                                        allow_network_literature=allow_network_literature)
        if mixed_writer is not None:
            mixed_writer.attach(controller)
        failure = None
        try:
            state = controller.run()
            code = getattr(controller, "interruption_code", None)
        except OSError as error:
            # A failure outside run's normal blocked-state handling still needs
            # a complete accounting report. Preserve it if replay isn't safe.
            code = controller_resume.interruption_code(error)
            if not code or store.get("live_state", {}).get("status") not in (None, "running"):
                raise
            failure = error
        finally:
            summary = executor.accounting()
            store.set("live_pilot_model_accounting", store.put_json(summary, "live-pilot-model-accounting"))
        if (code and executor.paper_attempts and codex_retry.enabled(store, config)
                and controller_resume.admit(store, config, summary, code, verify=verify_restart,
                                            allow_timeout_retries=allow_timeout_retries)):
            prior_executable = executor.service.executable_sha256
            continue
        if failure is not None:
            raise failure
        return state


def _run_prepared(store, config, adapter, runner, *, allow_live, executable, process_executor):
    """Compatibility entrypoint for the original bundled live-pilot callers."""
    return run_prepared_live(store, config, adapter, runner, allow_live=allow_live,
                             executable=executable, process_executor=process_executor)


def run_live_pilot(store, task, profile, *, options, allow_live=False, runtime="docker",
                   image="scientisttwo-worker:0.1", context=None, executable="codex",
                   process_executor=run_process, container_runner=None, experiment_executor=run_process):
    """Run only after explicit opt-in; prepare/freeze options before any backend exists."""
    if not allow_live:
        raise ValueError("Live pilot calls require explicit allow_live=True")
    from .pilot_bridge import create_pilot_campaign
    config, adapter, runner = create_pilot_campaign(store, task, profile, runtime, image, context,
        live_options=LivePilotOptions.model_validate(options), container_runner=container_runner,
        executor=experiment_executor)
    return _run_prepared(store, config, adapter, runner, allow_live=True,
                         executable=executable, process_executor=process_executor)


def resume_live_pilot(store, *, allow_live=False, executable="codex", process_executor=run_process,
                      container_runner=None, experiment_executor=run_process):
    """Resume exact saved live options; never reset deadlines or model ledgers."""
    if not allow_live:
        raise ValueError("Live pilot resume requires explicit allow_live=True")
    if not store.get("live_pilot_options_ref"):
        raise ValueError("This is not a declared live pilot")
    task = TaskSpec.model_validate(store.json(store.get("task_ref")))
    profile = Profile.model_validate(store.json(store.get("profile_ref")))
    return run_live_pilot(store, task, profile,
        options=store.json(store.get("live_pilot_options_ref")), allow_live=True,
        **store.get("runtime"), executable=executable, process_executor=process_executor,
        container_runner=container_runner, experiment_executor=experiment_executor)
