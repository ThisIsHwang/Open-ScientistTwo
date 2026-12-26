"""Public source discovery. Only bounded, declarative projections may reach scoring."""

import csv
import gzip
import io
import json
import re
import tarfile
import zipfile
import zlib
from http.client import HTTPException
from typing import Literal
from urllib.parse import urlsplit, urljoin

from pydantic import Field

from ..live import public_data
from ..live.download_sets import _records
from ..models import Record
from ..store import digest
from .source import Landing, links_in, normalize, safe_url


class Request(Record):
    url: str = Field(max_length=2048)
    kind: Literal[
        "documentation",
        "github_tree",
        "zip_index",
        "tar_index",
        "csv",
        "tsv",
        "json",
        "jsonl",
        "fasttext",
    ]
    # Some public JSON distributions group the official splits under separate keys.
    json_key: str | None = Field(default=None, max_length=200)
    member: str | None = Field(default=None, max_length=500)
    # For headerless distributions, names are assigned by position.
    header: list[str] = Field(default_factory=list, max_length=512)


class Downloads:
    """One bounded transport for paper, reference documents and data."""

    def __init__(self, remaining):
        self.remaining = remaining
        self.requests = 0
        self.bytes = 0
        self.cache = {}

    def __call__(self, url):
        url = safe_url(url)
        if url in self.cache:
            return self.cache[url]
        if self.requests >= 32 or self.bytes >= 256 * 1024**2:
            raise ValueError("Public download budget exhausted")
        self.requests += 1
        try:
            data = public_data.download(url, seconds=self.remaining())
        except (OSError, HTTPException, ValueError) as error:
            raise ValueError(
                "Public HTTPS resource unavailable or outside download policy"
            ) from error
        self.bytes += len(data)
        if self.bytes > 256 * 1024**2:
            raise ValueError("Public byte limit exceeded")
        self.cache[url] = data
        return data


def _unpack(data, req):
    if data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(public_data.MAX_BYTES + 1)
        if len(data) > public_data.MAX_BYTES:
            raise ValueError("Oversized gzip stream")
    if req.kind == "tar_index" or (req.member and not data.startswith(b"PK")):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
            entries = []
            for item in archive:
                if len(entries) >= 20000:
                    raise ValueError("Too many archive members")
                entries.append(item)
            if req.kind == "tar_index":
                return [item.name for item in entries if item.isfile()][:1500]
            matches = [item for item in entries if item.name == req.member]
            if len(matches) != 1 or not matches[0].isfile() or matches[0].issparse():
                raise ValueError("Missing, ambiguous or nonregular TAR member")
            if not 0 < matches[0].size <= public_data.MAX_BYTES:
                raise ValueError("Invalid TAR member size")
            with archive.extractfile(matches[0]) as file:
                return file.read(public_data.MAX_BYTES + 1)
    if req.kind == "zip_index" or req.member:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 20_000:
                raise ValueError("Too many archive members")
            if req.kind == "zip_index":
                return [item.filename for item in entries if not item.is_dir()][:1500]
            matches = [i for i in entries if i.filename == req.member]
            if len(matches) != 1 or matches[0].is_dir() or matches[0].flag_bits & 1:
                raise ValueError("Missing, ambiguous or encrypted ZIP member")
            if matches[0].file_size > public_data.MAX_BYTES:
                raise ValueError("Oversized ZIP member")
            # Never extract a path to disk.
            with archive.open(matches[0]) as stream:
                return stream.read(public_data.MAX_BYTES + 1)
    return data


def _headers(data, req):
    if not req.header:
        return data
    if req.kind not in {"csv", "tsv"} or any(
        re.search(r'[\r\n,"\t]', column) for column in req.header
    ):
        raise ValueError("Invalid header assignment")
    delimiter = "," if req.kind == "csv" else "\t"
    return (delimiter.join(req.header) + "\n").encode() + data.removeprefix(b"\xef\xbb\xbf")


def _fasttext(data):
    for line in io.StringIO(data.decode("utf-8-sig")):
        parts = line.strip().split(maxsplit=1)
        if (
            len(parts) != 2
            or not parts[0].startswith("__label__")
            or not parts[0][9:]
            or parts[1].startswith("__label__")
        ):
            raise ValueError("Only single-label fastText rows are supported")
        yield {"label": parts[0][9:], "text": parts[1]}


def rows(data, req):
    items = _fasttext(data) if req.kind == "fasttext" else _records(data, req.kind)
    for i, record in enumerate(items):
        if not isinstance(record, dict) or not record or i >= 500_000:
            raise ValueError("Expected at most 500000 nonempty tabular records")
        yield record


class Inventory:
    def __init__(self, paper, fetch):
        self.fetch = fetch
        self.urls = set(paper["links"])
        self.catalog = {}
        self.tables = {}
        self.unpacked = 0

    def location(self, req):
        url = safe_url(req.url)
        parsed = urlsplit(url)
        host = parsed.hostname
        # Permit a dataset named without a hyperlink to be resolved on a public registry.
        # Elsewhere require a URL actually seen in the paper or retrieved documentation.
        registry = host in {
            "github.com",
            "raw.githubusercontent.com",
            "huggingface.co",
            "archive.ics.uci.edu",
            "zenodo.org",
        }
        if url not in self.urls and (not registry or parsed.query):
            raise ValueError("Use a linked URL or an unsigned public registry path")
        if req.kind == "documentation":
            target = req.member or parsed.path
            if re.search(r"\.(?:csv|tsv|jsonl?|parquet|data|pkl|npy|npz|gz|zip)$", target, re.I):
                raise ValueError("Data files cannot be requested as documentation")
        if req.kind == "github_tree":
            if host != "github.com" or not re.fullmatch(r"/[\w.-]+/[\w.-]+/?", parsed.path):
                raise ValueError("github_tree needs https://github.com/owner/project")
            return (
                "https://api.github.com/repos"
                + parsed.path.rstrip("/")
                + "/git/trees/HEAD?recursive=1"
            )
        if host == "github.com" and "/blob/" in parsed.path:
            return "https://raw.githubusercontent.com" + parsed.path.replace("/blob/", "/", 1)
        return url

    def inspect(self, req):
        url = self.location(req)
        key = "s" + str(len(self.catalog) + 1)
        raw = self.fetch(url)
        entry = {"request": req.model_dump(), "url": url, "sha256": digest(raw)}
        try:
            data = _unpack(raw, req)
            if req.kind in {"zip_index", "tar_index"}:
                entry["members"] = data
            else:
                self.unpacked += len(data)
                if len(data) > public_data.MAX_BYTES or self.unpacked > 256 * 1024**2:
                    raise ValueError("Expanded input limit exceeded")
                if req.json_key is not None:
                    from ..backends import strict_json_loads

                    if req.kind != "json":
                        raise ValueError("JSON key requires a JSON source")
                    obj = strict_json_loads(data.decode("utf-8-sig"))
                    if not isinstance(obj, dict) or not isinstance(obj.get(req.json_key), list):
                        raise ValueError("Invalid JSON split key")
                    data = json.dumps(
                        obj[req.json_key], allow_nan=False, ensure_ascii=False
                    ).encode()
                entry["content_sha256"] = digest(data)
                if req.kind == "documentation":
                    text = data[:256_000].decode("utf-8", errors="replace")
                    if "\x00" in text:
                        raise ValueError("Binary documentation")
                    more = []
                    if text.lstrip().lower().startswith(("<!doctype html", "<html")):
                        landing = Landing()
                        landing.feed(text)
                        text = " ".join(landing.text)
                        more = [urljoin(url, item) for item in landing.links]
                    entry["text"] = normalize(text)[:12000]
                    entry["links"] = links_in(text, more)[:60]
                    self.urls.update(entry["links"])
                elif req.kind == "github_tree":
                    listing = json.loads(data)
                    entry["commit"] = listing["sha"]
                    entry["paths"] = [
                        item["path"] for item in listing["tree"] if item.get("type") == "blob"
                    ][:1500]
                else:
                    data = _headers(data, req)
                    sample = next(rows(data, req), None)
                    if (
                        not sample
                        or len(sample) > 512
                        or any(not k or len(k) > 256 or "\0" in k for k in sample)
                    ):
                        raise ValueError("Empty table or invalid header")
                    # Send the schema, never answer rows, to the planning agent.
                    entry["columns"] = list(sample)
                    entry["rows"] = sum(1 for _ in rows(data, req))
                    self.tables[key] = (req, data)
        except (
            OSError,
            EOFError,
            zipfile.BadZipFile,
            tarfile.TarError,
            csv.Error,
            zlib.error,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
        ) as error:
            raise ValueError("Cannot parse that resource with this format or member") from error
        self.catalog[key] = entry

    def records(self, key):
        if key not in self.tables:
            raise ValueError("Select a previously inspected table by its s-number")
        req, data = self.tables[key]
        return rows(data, req)
