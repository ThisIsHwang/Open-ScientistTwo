"""Submit one pending model operation per figure, keeping deterministic log slots."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from copy import copy
from threading import Lock

from ...live.runtime import Budget
from ...store import IntegrityError, Store
from .runtime import ScriptedTransport, _Abort, _OutputAbort


class _BudgetView:
    """Separate SQLite connections share one admission and completion mutex."""

    def __init__(self, original, store, lock):
        self.budget = copy(original)
        self.budget.store = store
        self.lock = lock

    def remaining(self):
        return self.budget.remaining()

    def reserve(self, *args, **kwargs):
        with self.lock:
            return self.budget.reserve(*args, **kwargs)

    def finish(self, *args, **kwargs):
        with self.lock:
            return self.budget.finish(*args, **kwargs)


def _can_overlap(transport, count):
    from .controller_writer import ControllerTransport

    if count < 2 or type(transport) is ScriptedTransport:
        # A sequential replay tape assigns replies by pop order.
        return False
    if not isinstance(transport, ControllerTransport):
        return transport.synthetic
    controller = transport.controller
    # One admission path for the API sub-budget, including concurrent synthesis.
    if getattr(controller, "mixed_writer", None) is not None:
        return False
    if type(controller.budget) is not Budget or controller.budget.shared is not None:
        return False
    if not transport.synthetic:
        # A queue or an external provider may require exclusive access to its
        # own service ledger. Only direct paper dispatch implements this lock.
        attempts = controller.paper_attempts
        if attempts is None or getattr(controller.backend.executor, "paper_attempts", None) is not attempts:
            return False
    used = controller.store.db.execute(
        "SELECT count(*) FROM live_operations WHERE kind='model'").fetchone()[0]
    return used + count <= controller.config.max_calls


def _bind_controller(channel, store, lock, wave):
    """The parent owns its connection, mutable events, attachment wrapper and active attempt."""
    controller = channel.controller = copy(channel.controller)
    controller.store = store
    controller.budget = _BudgetView(controller.budget, store, lock)
    controller.backend = copy(controller.backend)
    if wave is not None:
        attempts = controller.paper_attempts = copy(controller.paper_attempts)
        attempts.store = store
        attempts.figure_wave = wave
        executor = controller.backend.executor = copy(controller.backend.executor)
        executor.accounting_store = store
        executor.paper_attempts = attempts


def dispatch_figures(plotter, messages):
    """Join every issued call before returning any answer or propagating a failure."""
    runtime, transport = plotter.runtime, plotter.runtime.transport
    count = len(messages)
    if not count:
        return []
    if count > 5:
        raise IntegrityError("PlottingAgent allows at most five active figures")
    if runtime.config.max_tokens is not None and runtime.observed_tokens >= runtime.config.max_tokens:
        raise _Abort("PaperOrchestra observed-token budget exhausted")
    if (not _can_overlap(transport, count)
            or len(runtime.calls) + count > runtime.config.max_model_calls):
        answers = []
        for args, kwargs in messages:
            answer = plotter.call(*args, **kwargs)
            answers.append((answer, runtime.calls[-1]["index"]))
        return answers

    from .controller_writer import ControllerTransport
    accounted = isinstance(transport, ControllerTransport)
    guard = nullcontext()
    if accounted:
        if transport.before_dispatch:
            transport.before_dispatch(upcoming=count)
        if not transport.synthetic:
            guard = transport.controller.paper_attempts.service.figure_wave()
    runtime.remaining()
    lock = Lock()
    branches = []

    def run(worker, args, kwargs):
        branch = worker.runtime
        if not accounted:
            return worker.call(*args, **kwargs)
        with closing(Store(transport.controller.store.root)) as store:
            _bind_controller(branch.transport, store, lock, wave)
            return worker.call(*args, **kwargs)

    with guard as wave, ThreadPoolExecutor(max_workers=count, thread_name_prefix="figure-model") as pool:
        for offset, (args, kwargs) in enumerate(messages):
            worker = copy(plotter)
            branch = worker.runtime = copy(runtime)
            branch.call_offset = len(runtime.calls) + offset
            branch.calls = []
            branch.observed_tokens = 0
            if accounted:
                branch.transport = copy(transport)
                branch.transport.before_dispatch = None
                branch.transport.index += offset
            branches.append((branch, pool.submit(run, worker, args, kwargs)))

    # A slower, earlier plan still owns its earlier numeric key. Each call's
    # immutable artifacts and usage are committed even if its neighbour failed.
    errors = []
    for branch, future in branches:
        runtime.calls.extend(branch.calls)
        runtime.observed_tokens += branch.observed_tokens
        if accounted:
            transport.index += len(branch.calls)
        if (error := future.exception()) is not None:
            errors.append((error, branch.transport.error if accounted else None))
        elif len(branch.calls) != 1 or branch.calls[0]["index"] != branch.call_offset + 1:
            raise IntegrityError("A figure operation lost its reserved log slot")
    if errors:
        # Interrupts and infrastructure failures take precedence over bad model text.
        def priority(pair):
            error = pair[1] or pair[0]
            if isinstance(error, _OutputAbort):
                return 2
            return 1 if isinstance(error, (Exception, _Abort)) else 0

        error, cause = min(errors, key=priority)
        if accounted:
            transport.error = cause
        raise error
    if runtime.config.max_tokens is not None and runtime.observed_tokens > runtime.config.max_tokens:
        raise _Abort("PaperOrchestra observed-token threshold crossed; no further calls allowed")
    runtime.remaining()
    return [(future.result(), branch.call_offset + 1) for branch, future in branches]
