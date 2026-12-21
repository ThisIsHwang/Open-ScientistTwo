"""Eligibility for the initial PaperOrchestra driver's whole-writeup retries."""

from concurrent.futures import CancelledError
import sqlite3
import traceback


def failure_trace(error):
    """Record source locations without prompt, file-system or local variable contents."""
    return {
        "exception": type(error).__name__,
        "trace": [dict(function=f.name, line=f.lineno) for f in traceback.extract_tb(error.__traceback__)],
    }


def retryable_writeup_error(error):
    """Ordinary writer exceptions may restart. Never retry a controller stop.

    Validate the exception chain as well as the recorded operations. In
    particular, an adapter may wrap a budget or permission error in RuntimeError.
    """
    from ...backends import BackendError
    from ...live.context import ContextProtocolError
    from ...live.output_contracts import AgentOutputError
    from ...live.runtime import AmbiguousCall, LiveBudgetExhausted
    from ...research.browser_search import BrowserPending
    from ...research.literature import NetworkDisabledError, RetrievalLimitError
    from ...research.paper import EvidenceUnavailable, UnsupportedContribution
    from ...research.stages import ResearchAdmissionDeferred
    from ...store import IntegrityError
    from ...studies.media_relay import RelayError
    from .pdf_tools import PdfCompilationError, PdfToolsError
    from .runtime import _OutputAbort, _PinnedSourceError

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (_OutputAbort, PdfCompilationError)):
            pass
        elif not isinstance(error, Exception) or isinstance(error, (
            AgentOutputError, AmbiguousCall, BackendError, BrowserPending, CancelledError,
            ContextProtocolError, EvidenceUnavailable, IntegrityError, LiveBudgetExhausted,
            MemoryError, NetworkDisabledError, OSError, PdfToolsError, RelayError,
            ResearchAdmissionDeferred, RetrievalLimitError, UnsupportedContribution, sqlite3.Error,
            _PinnedSourceError,
        )):
            return False
        if isinstance(error, ExceptionGroup) and not all(map(retryable_writeup_error, error.exceptions)):
            return False
        error = error.__cause__ or error.__context__
    return True
