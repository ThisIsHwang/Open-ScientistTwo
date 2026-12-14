"""Codex Desktop supplies public paper links. The runner never searches for them."""

from __future__ import annotations

from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import time
from urllib.parse import quote, urlencode

from ..store import canonical, digest

VERSION = "codex-desktop-links-v1"
MAX_LINKS = 60
ARXIV = re.compile(
    r"https://arxiv\.org/(?:abs|pdf)/((?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Z]{2})?/[0-9]{7})(?:v[1-9][0-9]*)?)(?:\.pdf)?"
)
DOI = re.compile(r"https://doi\.org/(10\.[0-9]{4,9}/[-._;()/:A-Za-z0-9]+)")


class BrowserPending(ValueError):
    """An unresolved desktop request is resumable and consumes no model call."""


def directory(store):
    shared = os.environ.get("SCIENTISTTWO_BROWSER_DIR")
    return Path(shared).expanduser().resolve() if shared else store.root / "browser"


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 131072:
        raise ValueError("Expected a bounded regular desktop search file")
    return json.loads(path.read_bytes())


def _publish(path, data):
    """Publish a complete JSON file once, including on a shared filesystem."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(canonical(data) + b"\n")
    try:
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink()


def request_data(path):
    data = _read(path)
    if (
        not isinstance(data, dict)
        or data.get("version") != VERSION
        or type(data.get("minimum")) is not int
        or not 0 <= data["minimum"] <= MAX_LINKS
        or not isinstance(data.get("used"), list)
        or not all(isinstance(item, str) for item in data["used"])
        or path.name != digest(canonical(data)) + ".request.json"
    ):
        raise ValueError("Invalid or modified desktop search request")
    return data


def _identifier(link):
    if isinstance(link, str) and len(link) <= 1024:
        if match := ARXIV.fullmatch(link):
            return "arxiv:" + match[1]
        if match := DOI.fullmatch(link):
            return "doi:" + match[1].lower()
    raise ValueError("Use a direct HTTPS arXiv abs/pdf or doi.org paper link")


def _base(key):
    return re.sub(r"v[0-9]+$", "", key) if key.startswith("arxiv:") else key


def selected(store, source):
    """Check the exact cited identity against a committed desktop answer."""
    for receipt in source.get("provenance", []):
        if receipt.get("status") != "desktop_selected":
            continue
        request, link = receipt["request"], receipt["desktop_link"]
        row = store.db.execute(
            "SELECT output_ref FROM calls WHERE key=?", ("research/browser/" + request,)
        ).fetchone()
        if row:
            answer = store.json(row[0])
            if request == answer["request"] and link in answer["links"]:
                key = _identifier(link)
                if _base(key) == source["id"] and (
                    key == source["id"] or key == "arxiv:" + source["arxiv_id"]
                ):
                    return True
    return False


def _validate(data, result):
    if not isinstance(result, dict) or result.keys() != {"request", "links"}:
        raise ValueError("Invalid desktop link response")
    if result["request"] != digest(canonical(data)):
        raise ValueError("Desktop links belong to a different search request")
    links = result["links"]
    if not isinstance(links, list) or not data["minimum"] <= len(links) <= MAX_LINKS:
        raise ValueError(f"Expected {data['minimum']} to {MAX_LINKS} desktop links")
    ids = [_base(_identifier(link)) for link in links]
    if len(set(ids)) != len(ids) or set(ids).intersection(map(_base, data["used"])):
        raise ValueError("Submit only distinct new paper links")
    return links


def response_path(path):
    return path.with_suffix("").with_suffix(".links.json")


def submit(path, links):
    data = request_data(path)
    result = {"request": digest(canonical(data)), "links": links}
    _validate(data, result)
    target = response_path(path)
    _publish(target, result)
    return target


def _exchange(client, data):
    key = "research/browser/" + digest(canonical(data))
    cached = client.store.cached(key, data)
    if cached is None:
        if client.replay_only:
            raise ValueError("Missing frozen desktop links")
        root = directory(client.store)
        root.mkdir(parents=True, exist_ok=True)
        path = root / (digest(canonical(data)) + ".request.json")
        try:
            _publish(path, data)
        except FileExistsError:
            if request_data(path) != data:
                raise ValueError("Desktop search request changed")
        target = response_path(path)
        wait = int(os.environ.get("SCIENTISTTWO_BROWSER_WAIT_SECONDS", "1800"))
        if wait < 0:
            raise ValueError("Desktop wait must be nonnegative")
        deadline = time.monotonic() + (wait if client.remaining else 0)
        if wait and client.remaining and not target.exists():
            print(f"Waiting for $scientisttwo-browser at {path}", file=sys.stderr, flush=True)
        while not target.exists():
            left = deadline - time.monotonic()
            if left <= 0:
                raise BrowserPending(f"Waiting for $scientisttwo-browser at {path}")
            time.sleep(min(2, left, client.remaining()))
        if client.remaining:
            client.remaining()
        result = _read(target)
        _validate(data, result)
        cached = client.store.cache(key, data, result)
    links = _validate(data, cached)
    client.discovery.append(cached)
    return links


def metadata_requests(links, batch):
    """Only the exact identifier lookups authorized by one desktop answer."""
    ids = [_identifier(link) for link in links]
    arxiv = [key[6:] for key in ids if key.startswith("arxiv:")]
    for start in range(0, len(arxiv), batch):
        group = arxiv[start : start + batch]
        url = "https://export.arxiv.org/api/query?" + urlencode(
            {"id_list": ",".join(group), "max_results": len(group)}
        )
        yield url, {_base("arxiv:" + ident) for ident in group}, False
    for key in ids:
        if key.startswith("doi:"):
            yield "https://api.crossref.org/works/" + quote(key[4:], safe=""), {key}, True


def _resolve(client, links, lower, cutoff):
    from .literature import ArxivLiteratureProvider, CrossrefLiteratureProvider
    from .scholarpeer.public import dated_pairs

    by_id = {}
    for url, requested, doi in metadata_requests(links, client.config.max_results_per_provider):
        provider = CrossrefLiteratureProvider if doi else ArxivLiteratureProvider
        rows = provider(client)._query(url)
        receipt = client.receipts[-1]
        if receipt.get("http_status") == 404:
            continue
        if receipt["status"] != "retrieved" or receipt.get("parse_status"):
            reason = receipt.get("parse_status") or receipt["status"]
            raise ValueError("Desktop paper metadata unavailable: " + reason)
        rows = [row for row in rows if row.id in requested]
        for source, entry in dated_pairs(
            [] if doi else rows, rows if doi else [], client, lower, cutoff
        ):
            by_id[source.id] = (source, entry)

    for link in links:
        key = _identifier(link)
        base = _base(key)
        if base not in by_id:
            continue
        source, entry = by_id[base]
        if base != key and key != "arxiv:" + source.arxiv_id:
            continue
        source.provenance.insert(
            0,
            {
                "status": "desktop_selected",
                "request": client.discovery[-1]["request"],
                "desktop_link": link,
            },
        )
        yield source, entry


def results(client, queries, cutoff, *, lower=None, minimum=1, exclude=()):
    from .scholarpeer.search import _terms, normalize

    words = list(dict.fromkeys(_terms(q) for q in queries))
    if not words or len(words) > 20 or not 0 <= minimum <= MAX_LINKS:
        raise ValueError("Invalid desktop search scope")
    seen = {normalize(title) for title in exclude}
    campaign = client.store.get("research/browser_id")
    if not campaign:
        if client.replay_only:
            raise ValueError("Missing frozen desktop search identity")
        campaign = secrets.token_hex(16)
        client.store.set("research/browser_id", campaign)
    scope = {
        "version": VERSION,
        "campaign": campaign,
        "queries": words,
        "cutoff": cutoff.isoformat(),
        "since": lower.isoformat() if lower else None,
        "excluded_sha256": digest(canonical(sorted(seen))),
    }
    found, used, dois = {}, [], set()
    while True:
        links = _exchange(client, {**scope, "minimum": minimum - len(found), "used": used})
        used.extend(_identifier(link) for link in links)
        for row, entry in _resolve(client, links, lower, cutoff):
            title = normalize(row.title)
            if row.id in found or title in seen or (row.doi and row.doi in dois):
                continue
            found[row.id] = (row, entry)
            seen.add(title)
            if row.doi:
                dois.add(row.doi)
        if len(found) >= minimum:
            return list(found.values())


class BrowserLiteratureProvider:
    def __init__(self, requests):
        self.requests = requests

    def search(self, query):
        match = re.fullmatch(r"(.+) before:(\d{4}-\d{2}-\d{2})", query)
        if not match:
            raise ValueError("Desktop search needs a frozen publication cutoff")
        cutoff = date.fromisoformat(match[2]) - timedelta(days=1)
        config = self.requests.config
        minimum = min(config.max_sources, config.minimum_references)
        return [s for s, _ in results(self.requests, [match[1]], cutoff, minimum=minimum)]
