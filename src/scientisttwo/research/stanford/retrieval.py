"""Narrow network boundary for held-out reviews. No URLs from model output are visited."""

from datetime import date
from io import BytesIO
import json
import os
import re
import secrets
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import build_opener, ProxyHandler, Request

from pypdf import PdfReader, PdfWriter
from pypdf.errors import PyPdfError

from ...store import IntegrityError, canonical, digest
from ..literature import HTTPResponse, _NoRedirect, _normalize_arxiv
from ..scholarpeer.search import arxiv_entries, normalize, _terms

ADE = "https://api.va.landing.ai/v1/ade/parse"
TAVILY = "https://api.tavily.com/search"
ARXIV = "https://export.arxiv.org/api/query?"
MAX_BYTES = 10 * 1024**2


def check_pdf(pdf):
    if not pdf.startswith(b"%PDF-") or len(pdf) > MAX_BYTES:
        raise ValueError("Stanford submission requires a PDF up to 10 MB")


def first_pages(pdf):
    check_pdf(pdf)
    try:
        reader = PdfReader(BytesIO(pdf))
        if reader.is_encrypted or not len(reader.pages):
            raise ValueError("Provide a readable PDF")
        if len(reader.pages) <= 15:
            return pdf, len(reader.pages)
        writer = PdfWriter()
        for page in reader.pages[:15]:
            writer.add_page(page)
        result = BytesIO()
        writer.write(result)
        return result.getvalue(), 15
    except PyPdfError:
        raise ValueError("Cannot parse the submitted PDF") from None


def multipart(field, pdf, fields=None):
    boundary = secrets.token_hex(24)
    parts = []
    for name, value in (fields or {}).items():
        if not re.fullmatch(r"[\w.-]+", name) or not isinstance(value, str):
            raise ValueError("Malformed upload field")
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.extend(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="paper.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n".encode(),
            pdf,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(parts), "multipart/form-data; boundary=" + boundary


def send(request, *, timeout, max_bytes):
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError("Review response exceeds the byte limit")
            return HTTPResponse(response.status, data)
    except HTTPError as exc:
        exc.close()
        return HTTPResponse(exc.code, b"")
    except (OSError, ValueError):
        raise ValueError("Review service unavailable or response too large") from None


def mapping(data):
    try:
        result = json.loads(data)
    except (UnicodeError, ValueError):
        result = None
    if not isinstance(result, dict):
        raise ValueError("Malformed review service response")
    return result


def _credential(name):
    key = os.environ.get(name, "").strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise ValueError("Missing or invalid " + name)
    return "Bearer " + key


def _identifier(item):
    url = item.get("url") if isinstance(item, dict) else None
    if not isinstance(url, str) or len(url) > 1024:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme not in ("https", "http") or parts.netloc not in ("arxiv.org", "www.arxiv.org"):
        return None
    match = re.fullmatch(r"/(?:abs|pdf|html)/(.+)", parts.path)
    ident = _normalize_arxiv(match[1]) if match else None
    return re.sub(r"v\d+$", "", ident) if ident else None


class Retrieval:
    def __init__(self, store, remaining, transport=send):
        self.store, self.remaining, self.transport = store, remaining, transport
        self.trace = []

    def _fetch(self, kind, payload, *, limit=4_000_000):
        # A cache key binds the content without storing credentials or private upload URLs.
        protected = kind in {"ade", "tavily"}
        inputs = {"kind": kind, "sha256": digest(payload), "limit": limit}
        key = "retrieval/" + digest(canonical(inputs))
        prior = self.store.cached(key, inputs)
        if prior:
            self.trace.append(prior)
            return self.store.read(prior["response"])
        if self.transport is None:
            raise IntegrityError("Missing frozen Stanford retrieval")
        if protected and self.store.get(key) == "pending":
            raise IntegrityError("Uncertain paid request. Automatic duplicate submission blocked.")
        if kind == "ade":
            data, content_type = multipart("document", payload)
            request = Request(
                ADE,
                data,
                {
                    "Authorization": _credential("VISION_AGENT_API_KEY"),
                    "Content-Type": content_type,
                },
            )
        elif kind == "tavily":
            request = Request(
                TAVILY,
                payload,
                {
                    "Authorization": _credential("TAVILY_API_KEY"),
                    "Content-Type": "application/json",
                },
            )
        else:
            # Built solely from IDs validated against arXiv metadata or the ID grammar.
            request = Request(payload.decode(), headers={"User-Agent": "ScientistTwo-research/1.0"})
        for attempt in range(3):
            if not protected:
                wait = 3 - (time.time() - self.store.get("arxiv_last", 0))
                if wait > 0:
                    time.sleep(wait)
                self.store.set("arxiv_last", time.time())
            timeout = min(300 if kind == "ade" else 60, self.remaining())
            self.store.set(key, "pending")
            response = self.transport(request, timeout=timeout, max_bytes=limit)
            if response.status == 200:
                break
            if protected and response.status >= 500:
                raise IntegrityError("Uncertain paid request after server error")
            self.store.set(key, "rejected")
            if attempt == 2 or (response.status != 429 and (protected or response.status < 500)):
                raise ValueError(f"{kind} request failed with HTTP {response.status}")
            time.sleep(min(5 * 2**attempt, self.remaining()))
        body = response.body
        if not body or len(body) > limit:
            raise ValueError("Empty or oversized review response")
        # Keep only necessary results from the billed APIs.
        if kind == "ade":
            text = mapping(body).get("markdown")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("ADE did not supply Markdown")
            body = text.encode()
        elif kind == "tavily":
            items = mapping(body).get("results")
            if not isinstance(items, list):
                raise ValueError("Missing Tavily search results")
            body = canonical(list(dict.fromkeys(i for v in items[:10] if (i := _identifier(v)))))
        receipt = {**inputs, "response": self.store.put(body, "bin", "review-source")}
        self.store.cache(key, inputs, receipt)
        self.trace.append(receipt)
        return body

    def markdown(self, pdf):
        return self._fetch("ade", pdf, limit=24_000_000).decode()

    def discover(self, queries, title):
        ids = {}
        for query in queries:
            request = {
                "query": _terms(query),
                "search_depth": "basic",
                "max_results": 10,
                "include_domains": ["arxiv.org"],
                "include_answer": False,
            }
            for ident in json.loads(self._fetch("tavily", canonical(request))):
                ids.setdefault(ident, []).append(query)
        papers, seen = [], {normalize(title)}
        for offset in range(0, len(ids), 20):
            batch = list(ids)[offset : offset + 20]
            url = ARXIV + urlencode({"id_list": ",".join(batch), "max_results": len(batch)})
            entries = arxiv_entries(self._fetch("metadata", url.encode()), batch, None, date.max)
            for ident in batch:
                row = entries.get(ident)
                if not row or not row["authors"] or normalize(row["title"]) in seen:
                    continue
                seen.add(normalize(row["title"]))
                papers.append({**row, "queries": ids[ident]})
        if not papers:
            raise ValueError("No relevant arXiv records with authors and abstracts were resolved")
        return papers

    def full_text(self, paper):
        ident = _normalize_arxiv(paper["url"])
        if not ident or paper["id"] != "arxiv:" + re.sub(r"v\d+$", "", ident):
            raise ValueError("Unbound arXiv version")
        pdf = self._fetch("pdf", ("https://arxiv.org/pdf/" + ident).encode(), limit=40_000_000)
        if not pdf.startswith(b"%PDF-"):
            raise ValueError("Expected a related arXiv PDF")
        return self.markdown(pdf)
