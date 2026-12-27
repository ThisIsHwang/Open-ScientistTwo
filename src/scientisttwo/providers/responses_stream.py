"""Single Responses dispatch. Persist bounded failure categories, never provider prose."""

import json
import time
from http.client import IncompleteRead, RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from ..backends import BackendError, strict_json_loads
from ..store import canonical, digest
from .protocols import RESPONSE_LIMIT, normalize_response, normalize_usage
from .worker import _NoRedirect, _contains_secret

ENDPOINT = "https://api.openai.com/v1/responses"
TRANSIENT_HTTP = {500, 502, 503, 504}
TRANSIENT_CODES = {"server_error", "internal_server_error", "service_unavailable"}
CODES = TRANSIENT_CODES | {"insufficient_quota", "rate_limit_exceeded", "content_filter",
                           "context_length_exceeded", "max_output_tokens", "invalid_request_error",
                           "invalid_api_key", "permission_denied", "billing_hard_limit_reached",
                           "model_not_found", "unsupported_parameter", "invalid_value",
                           "image_too_large", "invalid_image", "invalid_image_format",
                           "invalid_image_url", "invalid_base64_image", "invalid_image_mode",
                           "image_parse_error", "invalid_prompt", "request_too_large",
                           "invalid_json_schema", "unsupported_value", "invalid_request",
                           "authentication_error", "quota_exceeded", "other"}


def _event_failure(event, response):
    """Reduce API errors to safe categories. Never save messages, request IDs or input."""
    kind = event["type"]
    error = response.get("error") or event.get("error") or event
    if not isinstance(error, dict):
        return StreamFailure("malformed_event", status=200)
    code = ((response.get("incomplete_details") or {}).get("reason")
            if kind == "response.incomplete" else error.get("code") or event.get("code"))
    subtype = error.get("type")
    if not code and subtype and subtype != kind:
        code = subtype
    failure = StreamFailure(kind, status=200, code=code, usage=normalize_usage("openai", response.get("usage")))
    if kind == "error" or kind == "response.failed":
        message = str(error.get("message") or event.get("message") or "").lower()
        categories = (
            ("quota", ("quota", "billing", "credit balance", "payment required")),
            ("auth", ("api key", "authentication", "permission", "access denied", "not authorized")),
            ("rate", ("rate limit", "tokens per min", "requests per min")),
            ("safety", ("policy violation", "content filter", "safety system", "safety policy")),
            ("context", ("context length", "context window", "too many tokens")),
            ("image", ("image", "vision", "base64")),
            ("size", ("too large", "maximum size", "payload size")),
            ("schema", ("json schema", "response_format", "text.format")),
            ("server", ("internal server error", "server had an error", "temporarily unavailable")),
        )
        failure.details["category"] = next((label for label, words in categories
                                              if any(w in message for w in words)), "other" if message else "empty")
    return failure


class StreamFailure(BackendError):
    def __init__(self, kind, *, status=None, code=None, usage=None):
        super().__init__("Responses writer: " + kind)
        self.details = {"kind": kind, "status": status,
                        "code": (code if isinstance(code, str) and code in CODES else
                                 "other" if code is not None else None),
                        "usage": usage}


def transient(details):
    kind = details["kind"]
    if kind == "http":
        return details["status"] in TRANSIENT_HTTP
    if kind in {"response.failed", "error"}:
        return (details["code"] in TRANSIENT_CODES
                and details.get("category") not in {"quota", "auth", "rate", "safety"})
    return kind in {"connection_lost", "stream_eof"}


def completed_event(stream, deadline):
    """Require terminal success. Never use partial text as a model response."""
    total = 0
    while time.monotonic() < deadline:
        line = stream.readline(RESPONSE_LIMIT + 1)
        total += len(line)
        if not line:
            raise StreamFailure("stream_eof", status=200)
        if total > 64 * 1024 * 1024 or len(line) > RESPONSE_LIMIT:
            raise StreamFailure("response_size", status=200)
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            raise StreamFailure("missing_completion", status=200)
        event = strict_json_loads(line[5:].decode())
        kind = event["type"]
        if kind == "response.completed" and event["response"].get("status") == "completed":
            return event["response"]
        if kind in ("error", "response.failed", "response.incomplete"):
            response = event.get("response") or {}
            raise _event_failure(event, response)
    raise StreamFailure("deadline", status=200)


def send(body, secret, timeout):
    if (not secret or not secret.isascii() or any(c.isspace() for c in secret)
            or _contains_secret(body, secret) or body.get("store") is not False
            or body.get("stream") is not True or "tools" in body or not 0 < timeout <= 3600):
        raise BackendError("Invalid streaming writer configuration")
    deadline = time.monotonic() + timeout
    request = Request(ENDPOINT, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Accept": "text/event-stream",
        "Authorization": "Bearer " + secret}, method="POST")
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout) as stream:
            if stream.status != 200:
                raise StreamFailure("http", status=stream.status)
            payload = completed_event(stream, deadline)
        if _contains_secret(payload, secret):
            raise StreamFailure("credential_echo", status=200)
        result = normalize_response("openai", payload)
        if result["status"] != "completed" or not result["usage_known"]:
            raise StreamFailure("invalid_completion", status=200, usage=result["usage"])
        return {"output": result["output_text"], "usage": result["usage"],
                "model": result["reported_model"], "id": result["response_id"],
                "response_sha256": digest(canonical(payload))}
    except HTTPError as error:
        error.close()
        raise StreamFailure("http", status=error.code) from None
    except (ConnectionResetError, RemoteDisconnected, IncompleteRead):
        raise StreamFailure("connection_lost") from None
    except URLError as error:
        kind = "connection_lost" if isinstance(error.reason, ConnectionResetError) else "url_error"
        raise StreamFailure(kind) from None
    except TimeoutError:
        raise StreamFailure("timeout") from None
    except OSError:
        raise StreamFailure("io_error") from None
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        raise StreamFailure("malformed_event") from None
