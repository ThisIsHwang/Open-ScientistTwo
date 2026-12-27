"""Single, bounded Responses SSE dispatch. Never return arbitrary error bodies or deltas."""

import json
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from ..backends import BackendError, strict_json_loads
from ..store import canonical, digest
from .protocols import RESPONSE_LIMIT, normalize_response
from .worker import _NoRedirect, _contains_secret

ENDPOINT = "https://api.openai.com/v1/responses"


def completed_event(stream, deadline):
    """Trust only the final event, never stitch a partial JSON response together."""
    total = 0
    while time.monotonic() < deadline:
        line = stream.readline(RESPONSE_LIMIT + 1)
        total += len(line)
        if not line or total > 64 * 1024 * 1024 or len(line) > RESPONSE_LIMIT:
            break
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            break
        event = strict_json_loads(line[5:].decode())
        kind = event["type"]
        if kind == "response.completed" and event["response"].get("status") == "completed":
            return event["response"]
        if kind in ("error", "response.failed", "response.incomplete"):
            raise BackendError("OpenAI stream stopped at " + kind)
    raise BackendError("OpenAI stream ended without a verified completion")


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
                raise BackendError("Unexpected Responses HTTP status")
            payload = completed_event(stream, deadline)
        if _contains_secret(payload, secret):
            raise BackendError("Provider credential echo detected")
        result = normalize_response("openai", payload)
        if result["status"] != "completed" or not result["usage_known"]:
            raise BackendError("Incomplete Responses output or token accounting")
        return {"output": result["output_text"], "usage": result["usage"],
                "model": result["reported_model"], "id": result["response_id"],
                "response_sha256": digest(canonical(payload))}
    except HTTPError as error:
        raise BackendError(f"OpenAI writer HTTP status {error.code}") from None
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError):
        raise BackendError("Invalid or interrupted OpenAI stream") from None
