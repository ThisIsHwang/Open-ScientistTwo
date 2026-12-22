"""Single-use handoff from a local Codex action to the trusted development runner.

The isolated MCP server can signal one fixed operation. The runner and SQLite
connection never leave the controller thread. No command, path, seed or score
is accepted from the model.
"""

from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar
import json
from threading import Event
import time

from pydantic import Field

from ..backends import BackendError
from ..live.models import Candidate, Observation
from ..live.runtime import AmbiguousCall
from ..models import Record
from ..process import ExperimentWait, run_process
from ..store import IntegrityError, canonical, digest
from .paper_tools import CODING, EXECUTION_ROLE


class ExecutionReceipt(Record):
    observation_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


_ACTIVE = ContextVar("scientisttwo_experiment", default=None)
_VERSION = "scientisttwo-execution-v1"


def _require(condition):
    if not condition:
        raise IntegrityError("Experiment tool evidence differs from the approved development run")


def _origin(store, origin_key, candidate_sha256, *, matched=False):
    """Identify the accepted implementation or control plan, including output corrections."""
    from .audit import _agent

    if origin_key is None:
        return None
    request, payload = _agent(store, origin_key)
    role = request["role"]
    _require(role in CODING - {"draft_enhancer"})
    # Candidate-shaped outputs must bind directly. Parent edits and handoffs
    # instead bind the resulting proposal via their separate controller proof.
    if "files" in payload:
        proposal = {k: v for k, v in payload.items() if k != "revised_hypothesis"}
        _require(digest(canonical(proposal)) == candidate_sha256)
    row = store.db.execute(
        "SELECT output_ref FROM calls WHERE key=?", ("parent-edit/" + origin_key,)
    ).fetchone()
    if row and not matched:
        record = store.json(row["output_ref"])
        _require(digest(canonical(store.json(record["candidate_ref"]))) == candidate_sha256)
    return {
        "key": origin_key,
        "role": role,
        "request_sha256": digest(canonical(request)),
        "response_sha256": digest(canonical(payload)),
    }


def _task(store, key, phase, seeds, candidate_sha256, origin_key):
    """A single approved matched run may serve several rebuttal plans."""
    matched = phase == "rebuttal" and "/matched/" in key
    task = {
        "key": key,
        "candidate_sha256": candidate_sha256,
        "phase": phase,
        "seeds": list(seeds),
        "coder_turn": 2,
        "origin": _origin(store, origin_key, candidate_sha256, matched=matched),
    }
    if matched:
        prefix = key.rpartition("/matched/")[0]

        def valid(origin):
            return (
                origin
                and origin["role"] == "rebuttal_coder"
                and origin["key"].rsplit("/", 2)[0] == prefix
                and origin["key"].endswith("/code")
            )

        _require(valid(task["origin"]))
        first = store.get("request/execution/" + key)
        if first:
            previous = store.json(first)["inputs"]["experiment"]
            _require(valid(previous["origin"]))
            if task["origin"]["key"] != previous["origin"]["key"]:
                task["origin"] = previous["origin"]
            _require(canonical(task) == canonical(previous))
    return task


def _closed(store):
    return bool(store.get("live_frozen") or store.get("paper/result"))


def _feedback(store, observation):
    # Development logs only. Bound tool output even for noisy training jobs.
    logs = []
    count = len(observation.log_refs)
    limit = 16000 // max(1, count)
    for ref in observation.log_refs:
        receipt = store.json(ref)
        raw = store.read(receipt["log_ref"])
        text = raw.decode(errors="replace")
        logs.append(
            {
                "tail": text[-limit:] if limit else "",
                "truncated": len(text) > limit,
                "sha256": digest(raw),
            }
        )
    return {
        "receipt": {"observation_sha256": digest(canonical(observation))},
        "measurement": observation.model_dump(
            mode="json",
            include={
                "id",
                "phase",
                "status",
                "metric",
                "value",
                "values",
                "metrics",
                "metric_values",
                "seconds",
                "protocol_hash",
            },
        ),
        "reason": observation.reason[:1024],
        "execution_logs": logs,
    }


def _check(store, task, receipt):
    proof = store.cached("agent-execution/" + task["key"], task)
    return _reconcile(store, task, receipt, proof)


def _reconcile(store, task, receipt, proof):
    """Reconcile the exact immutable candidate, protocol, observation and tool feedback."""
    key = task["key"]
    _require(
        proof and proof["receipt"] == receipt and task["phase"] in {"subset", "full", "rebuttal"}
    )
    candidate = store.json(proof["candidate_ref"])
    result = store.json(proof["observation_ref"])
    _require(digest(canonical(candidate)) == task["candidate_sha256"])
    origin = task["origin"]
    _require(
        key
        and not key.startswith("final/")
        and task
        == _task(
            store,
            key,
            task["phase"],
            task["seeds"],
            task["candidate_sha256"],
            origin["key"] if origin else None,
        )
    )
    observation = Observation.model_validate(result)
    _require(
        observation.id == key
        and observation.phase == task["phase"]
        and observation.protocol_ref
        and observation.status != "interrupted"
    )
    protocol = store.json(observation.protocol_ref)
    from ..live.review_sets import selected_set
    group = protocol.get("benchmark_grid", {}).get("review_set", {})
    _require(group.get("id") == selected_set(key, task["phase"]))
    _require(
        digest(canonical(protocol)) == observation.protocol_hash
        and protocol["phase"] == task["phase"]
        and canonical(protocol["seeds"]) == canonical(task["seeds"])
    )
    request = {"candidate": candidate, "protocol": observation.protocol_hash}
    op = store.db.execute(
        "SELECT * FROM live_operations WHERE key=?", ("experiment/" + key,)
    ).fetchone()
    _require(
        op
        and op["kind"] == "experiment"
        and op["status"] == observation.status
        and op["request_hash"] == digest(canonical(request))
        and op["result_ref"] == proof["observation_ref"]
        and canonical(store.cached("development/" + key, request)) == canonical(result)
    )
    feedback = _feedback(store, observation)
    _require(
        feedback["receipt"] == receipt and digest(canonical(feedback)) == proof["feedback_sha256"]
    )
    return observation, feedback


def verify_execution(store, key, request, payload):
    """Offline audit and cache-hit verification, without any backend or runner."""
    task = request["inputs"]["experiment"]
    _require(
        key == "execution/" + task["key"]
        and request["role"] == EXECUTION_ROLE
        and request["schema"] == ExecutionReceipt.model_json_schema()
    )
    return _check(store, task, payload)[0]


def verify_dispatch(store, wire, dispatch, output, *, expires_at):
    task = json.loads(wire["prompt"])["inputs"]["experiment"]
    diagnostics = dispatch.get("cli_diagnostics") or {}
    proof = diagnostics.get("paper_execution")
    # Only the request which actually ran the experiment may claim a wait.
    # Recovering an existing result on another CLI attempt gives zero credit.
    wait = store.cached("agent-execution-wait/" + task["key"], task)
    seconds = wait["seconds"] if wait and wait["request_id"] == wire["request_id"] else 0.0
    _require(
        diagnostics.get("experiment_wait_seconds", 0.0) == seconds
        and 0 <= seconds <= dispatch["completed_at"] - dispatch["started_at"]
    )
    if not dispatch["returncode"]:
        _require(dispatch["completed_at"] <= min(expires_at, wire["deadline"] + seconds))
    if proof is None and dispatch["returncode"]:
        return
    _require(wait)
    _require(isinstance(proof, dict))
    receipt = {"observation_sha256": proof["observation_sha256"]}
    if not dispatch["returncode"]:
        _require(output and json.loads(output) == receipt)
    _, feedback = _check(store, task, receipt)
    _require(proof == _trace(task, feedback))


def _trace(task, feedback):
    return {
        "version": _VERSION,
        "experiment_sha256": digest(canonical(task)),
        "feedback_sha256": digest(canonical(feedback)),
        **feedback["receipt"],
    }


class _Execution:
    def __init__(self, controller, task, candidate):
        self.controller = controller
        self.task = task
        self.candidate = candidate
        self.error = None

    def preflight(self):
        """Check before paid dispatch and again at the actual tool boundary."""
        store, task = self.controller.store, self.task
        key = task["key"]
        _require(
            not _closed(store) and digest(canonical(self.candidate)) == task["candidate_sha256"]
        )
        cached = store.cached("agent-execution/" + key, task)
        if cached:
            return cached
        operation = store.db.execute(
            "SELECT status, result_ref FROM live_operations WHERE key=?", ("experiment/" + key,)
        ).fetchone()
        if operation is None:
            return None
        # The runner and its measured wait may both have committed before the
        # feedback cache was written. Only rebuild deterministic tool content.
        # Never recreate model dispatches, responses or permission to retry.
        request_ref = store.get("request/execution/" + key)
        if (operation["status"] == "success" and operation["result_ref"] and request_ref
                and store.cached("agent-execution-wait/" + key, task)):
            request = store.json(request_ref)
            _require(request["role"] == EXECUTION_ROLE and request["inputs"]["experiment"] == task)
            obs = Observation.model_validate(store.json(operation["result_ref"]))
            return self._commit(obs)
        raise AmbiguousCall(
            "An experiment reservation already exists without verified MCP feedback"
        )

    def run(self, clock, request_id):
        store, task = self.controller.store, self.task
        key = task["key"]
        cached = self.preflight()
        if cached:
            # A previous CLI attempt may have timed out *after* the measurement.
            return _check(store, task, cached["receipt"])[1]
        try:
            with clock:
                obs = self.controller.runner.execute(
                    key, self.candidate, task["phase"], seeds=list(task["seeds"])
                )
        finally:
            interval = {"request_id": request_id, "seconds": clock.seconds()}
            _require(store.cache("agent-execution-wait/" + key, task, interval) == interval)
        if obs.status == "interrupted":
            raise AmbiguousCall("Uncommitted experiment is not eligible for replay")
        proof = self._commit(obs)
        return _check(store, task, proof["receipt"])[1]

    def _commit(self, obs):
        store, task = self.controller.store, self.task
        feedback = _feedback(store, obs)
        proof = {
            "candidate_ref": store.put_json(self.candidate, "approved-experiment-candidate"),
            "observation_ref": store.put_json(obs, "experiment-observation"),
            "receipt": feedback["receipt"],
            "feedback_sha256": digest(canonical(feedback)),
        }
        _reconcile(store, task, feedback["receipt"], proof)
        _require(store.cache("agent-execution/" + task["key"], task, proof) == proof)
        return proof


def active_execution(inputs, *, store=None):
    action = _ACTIVE.get()
    if (
        action is None
        or action.error is not None
        or action.task != inputs.get("experiment")
        or (store is not None and action.controller.store is not store)
    ):
        raise BackendError("No matching controller-approved experiment is active")
    return action


def dispatch(action, directory, executor, argv, seconds, *, request_id, expires_at, **kwargs):
    """Only the authorized runner interval is excluded from the active CLI limit."""
    trigger = directory / "experiment.request"
    destination = directory / "experiment.response"
    deadline = time.monotonic() + seconds
    stop = Event()
    clock = ExperimentWait(expires_at)
    if executor is run_process:
        kwargs["monitor"] = lambda: "Experiment cancelled" if stop.is_set() else None
        kwargs["experiment_wait"] = clock
    delivered = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(executor, argv, seconds, **kwargs)
        try:
            while not future.done():
                if trigger.exists() and delivered is None:
                    if time.monotonic() >= deadline or time.time() >= expires_at:
                        break
                    try:
                        _require(
                            trigger.is_file()
                            and not trigger.is_symlink()
                            and trigger.stat().st_size == 0
                        )
                        feedback = action.run(clock, request_id)
                        raw = canonical(feedback)
                        _require(len(raw) <= 1024 * 1024)
                        delivered = _trace(action.task, feedback)
                    except Exception as exc:
                        # Re-raise on the controller after accounting for this CLI attempt.
                        action.error = exc
                        raw = canonical(
                            {"error": "The controller could not commit this experiment"}
                        )
                    temporary = directory / "experiment.reply"
                    with temporary.open("xb") as stream:
                        stream.write(raw)
                    temporary.replace(destination)
                    break
                wait([future], timeout=0.05)
            return future.result(), delivered, clock.seconds()
        finally:
            stop.set()


def execute_experiment(controller, key, candidate, phase="full", seeds=None, *, origin_key=None):
    """Only the fixed local experiment role may initiate a live paper measurement."""
    if phase not in {"subset", "full", "rebuttal"} or not key or key.startswith("final/"):
        raise ValueError("The experiment tool is limited to development runs")
    _require(_ACTIVE.get() is None and not _closed(controller.store))
    if controller.backend.synthetic or not controller.paper_mode:
        if seeds is None:
            return controller.runner.execute(key, candidate, phase)
        return controller.runner.execute(key, candidate, phase, seeds=seeds)
    if not getattr(controller.backend, "paper_harness", False):
        raise BackendError("Live development requires a local experiment tool")
    candidate = Candidate.model_validate(candidate.model_dump(mode="json"))
    development = controller.config.development
    if seeds is None:
        if development.benchmark_grid:
            seeds = controller.adapter.grid.phase_seeds(phase)
        else:
            seeds = development.seeds[:1] if phase == "subset" else development.seeds
    _require(seeds and all(type(seed) is int for seed in seeds))
    candidate_hash = digest(canonical(candidate))
    task = _task(controller.store, key, phase, seeds, candidate_hash, origin_key)
    action = _Execution(controller, task, candidate)
    action.preflight()
    token = _ACTIVE.set(action)
    try:
        receipt = controller.ask(
            "execution/" + key, EXECUTION_ROLE, {"experiment": task}, ExecutionReceipt
        )
    except BackendError:
        if action.error is not None:
            raise action.error
        raise
    finally:
        _ACTIVE.reset(token)
    if action.error is not None:
        raise action.error
    return _check(controller.store, task, receipt.model_dump())[0]
