"""Public source discovery, bounded tabular projection and opaque offline assets."""

import csv
import gzip
import io
import json
import re
import shutil
import time
import tarfile
import zipfile
import zlib
from http.client import HTTPException, HTTPSConnection
from typing import Literal
from urllib.parse import urlsplit, urljoin

from pydantic import Field

from ..benchmarks.files import file_hash
from ..live import public_data
from ..live.download_sets import _records
from ..models import Record
from ..store import digest
from .appendix import publication
from .source import Landing, links_in, normalize, safe_url


class Request(Record):
    url: str = Field(max_length=2048)
    kind: Literal[
        "asset",
        "documentation",
        "github_tree",
        "huggingface_tree",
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

    def __init__(self, remaining, *, asset_mb=256):
        self.remaining = remaining
        self.requests = 0
        self.bytes = 0
        self.cache = {}
        self.asset_requests = 0
        self.asset_bytes = asset_mb * 1024**2

    def __call__(self, url):
        url = safe_url(url)
        if url in self.cache:
            return self.cache[url]
        if self.requests >= 32 or self.bytes >= 256 * 1024**2:
            raise ValueError("Public download budget exhausted")
        self.requests += 1
        try:
            if publication(url):
                # Some official proceedings hosts take over 20s to begin a large PDF.
                with io.BytesIO() as output:
                    self._stream(
                        url,
                        time.monotonic() + min(self.remaining(), 240),
                        output,
                        limit=min(128 * 1024**2, 256 * 1024**2 - self.bytes),
                    )
                    data = output.getvalue()
            else:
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

    def asset(self, url, path):
        """Stream raw data directly to a private file. Never expose redirected URLs."""
        if self.asset_requests >= 128 or self.asset_bytes < 1:
            raise ValueError("Source asset budget exhausted")
        self.asset_requests += 1
        deadline = time.monotonic() + self.remaining()
        stream = path.open("xb")
        try:
            with stream as output:
                self._stream(safe_url(url), deadline, output)
            path.chmod(0o644)
        except (OSError, HTTPException, ValueError) as error:
            path.unlink(missing_ok=True)
            raise ValueError(
                "Public asset unavailable, incomplete or larger than the disk or asset budget"
            ) from error

    def _stream(self, url, deadline, output, *, limit=None):
        def read_timeout():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Download deadline reached")
            return min(120, left)

        for _ in range(public_data.MAX_REDIRECTS + 1):
            parsed = public_data.endpoint(url)
            conn = HTTPSConnection(parsed.hostname, timeout=public_data.remaining(deadline))
            try:
                sock = conn.sock = public_data.connect(parsed.hostname, deadline)
                sock.settimeout(read_timeout())
                target = (parsed.path or "/") + (("?" + parsed.query) if parsed.query else "")
                conn.request(
                    "GET",
                    target,
                    headers={
                        "Accept-Encoding": "identity",
                        "User-Agent": "ScientistTwo-datasets/1",
                    },
                )
                with conn.getresponse() as response:
                    if response.status in {301, 302, 303, 307, 308} and response.getheader(
                        "Location"
                    ):
                        url = urljoin(url, response.getheader("Location"))
                        continue
                    available = (
                        limit
                        if limit is not None
                        else min(
                            self.asset_bytes, shutil.disk_usage(output.name).free - 256 * 1024**2
                        )
                    )
                    if (
                        response.status != 200
                        or response.getheader("Content-Encoding", "identity") != "identity"
                        or available <= 0
                        or (response.length or 0) > available
                    ):
                        raise ValueError("Unsupported asset response")
                    while True:
                        timeout = read_timeout()
                        if sock.fileno() >= 0:
                            sock.settimeout(timeout)
                        chunk = response.read1(min(1 << 20, available + 1))
                        if not chunk:
                            break
                        if limit is None:
                            self.asset_bytes -= len(chunk)
                        available -= len(chunk)
                        if available < 0:
                            raise ValueError("Oversized asset")
                        output.write(chunk)
                    if response.length or not output.tell():
                        raise ValueError("Missing asset bytes")
                    return
            finally:
                conn.close()
        raise ValueError("Too many asset redirects")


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
    def __init__(self, paper, fetch, asset_dir=None):
        self.asset_dir = asset_dir
        self.assets = {}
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
        if req.kind == "huggingface_tree":
            match = re.fullmatch(r"/(datasets/)?([\w.-]+/[\w.-]+)/?", parsed.path)
            if (
                host != "huggingface.co"
                or not match
                or parsed.query
                or any(part in {".", ".."} for part in parsed.path.split("/"))
            ):
                raise ValueError("Use a Hugging Face model or dataset repository root")
            section = "datasets" if match[1] else "models"
            return f"https://huggingface.co/api/{section}/{match[2]}"
        if host == "huggingface.co" and "/blob/" in parsed.path:
            return parsed._replace(path=parsed.path.replace("/blob/", "/resolve/", 1)).geturl()
        if host == "github.com" and "/blob/" in parsed.path:
            return "https://raw.githubusercontent.com" + parsed.path.replace("/blob/", "/", 1)
        return url

    def inspect(self, req):
        url = self.location(req)
        key = "s" + str(len(self.catalog) + 1)
        if req.kind == "asset":
            if self.asset_dir is None or req.member or req.header or req.json_key:
                raise ValueError("An asset must be a complete file")
            if any(self.catalog[item]["url"] == url for item in self.assets):
                raise ValueError("Already downloaded this asset. Reuse its s-number")
            path = self.asset_dir / key
            self.fetch.asset(url, path)
            self.catalog[key] = {
                "request": req.model_dump(),
                "url": url,
                "sha256": file_hash(path),
                "bytes": path.stat().st_size,
            }
            self.assets[key] = path
            return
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
                elif req.kind == "huggingface_tree":
                    listing = json.loads(data)
                    if (
                        listing.get("private") is not False
                        or listing.get("gated")
                        or listing.get("disabled")
                        or not re.fullmatch(r"[0-9a-f]{40}", listing["sha"])
                    ):
                        raise ValueError("Expected a public revision")
                    entry["commit"] = listing["sha"]
                    entry["paths"] = [item["rfilename"] for item in listing["siblings"][:1500]]
                    entry["resolve"] = req.url.rstrip("/") + "/resolve/" + entry["commit"] + "/"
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
