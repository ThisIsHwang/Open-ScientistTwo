"""Authenticated literature requests. Keep credentials out of frozen search records."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time
from urllib.parse import quote, urlsplit
from urllib.request import Request

OPENALEX = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/search"
KEYS = {OPENALEX: "OPENALEX_API_KEY", SEMANTIC_SCHOLAR: "SEMANTIC_SCHOLAR_API_KEY"}


def configured():
    return all(os.environ.get(name, "").strip() for name in KEYS.values())


def make_request(url):
    endpoint = url.partition("?")[0]
    name = KEYS[endpoint]
    secret = os.environ.get(name, "").strip()
    if not secret:
        raise ValueError(f"Configure {name} to use openalex_s2")
    headers = {"Accept": "application/json", "User-Agent": "ScientistTwo-research/1.0"}
    if endpoint == OPENALEX:
        url += "&api_key=" + quote(secret, safe="")
    else:
        headers["x-api-key"] = secret
    return Request(url, headers=headers), secret


@contextmanager
def rate_slot(url):
    """Serialize S2 across local workers and endpoints, including failed calls."""
    if urlsplit(url).hostname != "api.semanticscholar.org":
        yield
        return
    folder = Path.home() / ".cache" / "scientisttwo"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "semantic-scholar.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        previous = float(stream.read(64) or "0")
        elapsed = time.monotonic() - previous
        if 0 <= elapsed < 1.05:
            time.sleep(1.05 - elapsed)
        stream.seek(0)
        stream.truncate()
        stream.write(str(time.monotonic()))
        stream.flush()
        yield
