"""Opt-in bridge to the website's submission form. This is not an official SDK."""

import os
import re
import time
from urllib.parse import urlencode, urlsplit
from urllib.request import Request

from ...store import IntegrityError, canonical, digest
from .retrieval import check_pdf, mapping, multipart, send

SITE = "https://paperreview.ai"
TOKEN = ".paperreview.token"
S3_HOST = re.compile(r"(?:[a-z0-9.-]+\.)?s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com")


def _request(transport, request):
    response = transport(request, timeout=60, max_bytes=4_000_000)
    if response.status not in (200, 201, 204):
        raise ValueError(f"Stanford web submission failed with HTTP {response.status}")
    return response.body


def _upload(pdf, email, store, transport):
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError("Set PAPERREVIEW_EMAIL for hosted reviews")
    start = Request(
        SITE + "/api/get-upload-url",
        canonical({"filename": "paper.pdf", "venue": "ICLR"}),
        {"Content-Type": "application/json"},
    )
    details = mapping(_request(transport, start))
    url, fields, key = (details.get(k) for k in ("presigned_url", "presigned_fields", "s3_key"))
    if (
        details.get("success") is not True
        or not isinstance(url, str)
        or not isinstance(fields, dict)
        or not isinstance(key, str)
        or not key
        or fields.get("key") != key
        or "file" in fields
    ):
        raise ValueError("Invalid Stanford upload binding")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not S3_HOST.fullmatch(parsed.netloc)
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Unexpected Stanford upload destination")
    data, content_type = multipart("file", pdf, fields)
    _request(transport, Request(url, data, {"Content-Type": content_type}))
    confirm = Request(
        SITE + "/api/confirm-upload",
        urlencode({"s3_key": key, "venue": "ICLR", "email": email}).encode(),
        {"Content-Type": "application/x-www-form-urlencoded"},
    )
    # Only confirmation dispatches a review. Never submit again after an uncertain outcome.
    store.set("website/confirming", True)
    response = transport(confirm, timeout=300, max_bytes=1_000_000)
    if 400 <= response.status < 500:
        store.set("website/confirming", False)
        raise ValueError(f"Stanford rejected confirmation with HTTP {response.status}")
    if response.status != 200:
        raise IntegrityError("Uncertain Stanford confirmation. Check the notification email.")
    confirmation = mapping(response.body)
    if confirmation.get("success") is False:
        store.set("website/confirming", False)
        raise ValueError("Stanford rejected the submission")
    token = confirmation.get("token")
    if not isinstance(token, str) or not re.fullmatch(r"[\w.~-]{1,1024}", token, re.ASCII):
        raise IntegrityError(
            "Missing Stanford receipt. Check the submission email before recovery."
        )
    path = store.root / TOKEN
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        stream.write(token)
        stream.flush()
        os.fsync(stream.fileno())
    store.set("website/token_sha256", digest(token.encode()))


def _result(data, token):
    sections = data.get("sections")
    content = data.get("content")
    if not sections and isinstance(content, str) and content.strip():
        sections = {"full_review": content}
    if not isinstance(sections, dict) or not sections or data.get("venue") not in ("ICLR", None):
        raise ValueError("Unrecognized Stanford review format or venue")
    if token.encode() in canonical(sections):
        raise ValueError("Unexpected credential in Stanford review")
    rating = None
    for field in ("numerical_score", "overall_score", "final_score", "score", "rating"):
        value = data.get(field)
        if value is not None:
            try:
                rating = float(value)
            except (TypeError, ValueError):
                raise ValueError("Invalid Stanford ICLR rating") from None
            if isinstance(value, bool) or not 1 <= rating <= 10:
                raise ValueError("Invalid Stanford ICLR rating")
            break
    accepted = data.get("accepted")
    return {
        "source": SITE,
        "venue": "ICLR",
        "review": sections,
        "score": rating,
        "accepted": accepted if isinstance(accepted, bool) else None,
    }


def hosted(store, pdf, *, transport=send, polls=61):
    """Use the returned token for safe repeated reads. Return None while pending."""
    check_pdf(pdf)
    path = store.root / TOKEN
    if not store.get("website/confirming"):
        if path.exists():
            raise IntegrityError("Unbound website receipt")
        _upload(pdf, os.getenv("PAPERREVIEW_EMAIL", "").strip(), store, transport)
    fingerprint = store.get("website/token_sha256")
    if not fingerprint or not path.is_file() or path.is_symlink():
        raise IntegrityError("Uncertain Stanford confirmation. Inspect the notification email.")
    token = path.read_text()
    if digest(token.encode()) != fingerprint:
        raise IntegrityError("Stanford review receipt changed")
    for index in range(polls):
        if index:
            time.sleep(min(300, 30 * 2 ** min(index - 1, 4)))
        response = transport(
            Request(SITE + "/api/review/" + token), timeout=60, max_bytes=4_000_000
        )
        if response.status == 200:
            return _result(mapping(response.body), token)
        if response.status not in (202, 429, 500, 502, 503, 504):
            raise ValueError(f"Stanford review lookup failed with HTTP {response.status}")
    return None
