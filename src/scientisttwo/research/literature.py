"""Controller-owned, bounded literature retrieval and scoped novelty evidence.

Network requests are opt-in, use fixed public provider endpoints, and never run in
candidate containers. A frozen bundle distinguishes metadata, accessible excerpts
and scientific interpretation. Neither retrieval nor literal passage checks prove
novelty or entailment. Pending requests survive interruption as unknown completion;
resuming does not silently repeat them.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from inspect import getattr_static
import json
import os
import re
import time
from typing import Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import xml.etree.ElementTree as ET

from pydantic import Field, TypeAdapter, model_validator

from . import browser_search, index_transport, vertex
from ..models import Record
from ..store import Store, canonical, digest


SCHEMA_VERSION = "research-literature-v1"
PROVIDER_VERSION = "public-api-v1"
GOOGLE_VERSION = "google-discovery-v2"
_ATOM = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_DOI = re.compile(r"10\.\d{4,9}/[^\s<>]+", re.IGNORECASE)
_ARXIV = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")


class LiteratureConfig(Record):
    schema_version: Literal["research-literature-v1"] = SCHEMA_VERSION
    providers: list[Literal["local", "arxiv", "crossref", "google", "google_scholar", "vertex_google", "browser", "public", "openalex_s2"]] = ["local"]
    max_results_per_provider: int = Field(default=4, ge=1, le=20)
    max_sources: int = Field(default=8, ge=1, le=40)
    max_requests: int = Field(default=16, ge=1, le=600)
    max_document_bytes: int = Field(default=2_000_000, ge=256, le=10_000_000)
    max_passages: int = Field(default=4, ge=1, le=10)
    max_passage_chars: int = Field(default=2000, ge=100, le=10_000)
    request_timeout_seconds: float = Field(default=20.0, gt=0, le=60)
    max_retries: int = Field(default=1, ge=0, le=2)
    retry_backoff_seconds: float = Field(default=1.0, ge=0, le=10)
    max_wait_seconds: float = Field(default=30.0, ge=3, le=60)
    retrieve_arxiv_html: bool = True
    minimum_references: int = Field(default=2, ge=2, le=10)

    @model_validator(mode="after")
    def unique_providers(self):
        if self.max_requests > 200 and self.providers not in (["browser"], ["vertex_google"], ["google"], ["google_scholar"], ["crossref"], ["public"], ["openalex_s2"]):
            raise ValueError("Extended search budgets are reserved for the review workflow")
        if "openalex_s2" in self.providers and self.providers != ["openalex_s2"]:
            raise ValueError("Use openalex_s2 as a standalone provider")
        if "browser" in self.providers and self.providers != ["browser"]:
            raise ValueError("Desktop links must be a separate retrieval condition")
        if self.providers == ["browser"]:
            self.retrieve_arxiv_html = False
        if "vertex_google" in self.providers and self.providers != ["vertex_google"]:
            raise ValueError("Vertex search must be a separate retrieval condition")
        if len(self.providers) != len(set(self.providers)):
            raise ValueError("Literature providers must be unique")
        return self


class SourcePassage(Record):
    id: str
    text: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    scope: Literal["abstract", "fulltext_excerpt", "supplied_excerpt", "search_snippet"]

    @model_validator(mode="after")
    def hash_matches(self):
        if digest(self.text.encode()) != self.sha256:
            raise ValueError("Source passage hash mismatch")
        return self


class SourceRecord(Record):
    schema_version: Literal["research-source-v1"] = "research-source-v1"
    id: str
    title: str
    authors: list[str] = []
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    url: str | None = None
    provider: Literal["local", "arxiv", "crossref", "google_scholar", "google", "vertex_google", "openalex", "semantic_scholar"]
    scholarly: bool = False
    retrieved_at: str
    version: str | None = None
    metadata_status: Literal["verified", "supplied", "unverified"]
    content_status: Literal["metadata_only", "abstract", "fulltext_excerpt", "supplied_excerpt", "search_snippet"] = (
        "metadata_only"
    )
    passages: list[SourcePassage] = []
    content_ref: str | None = None
    content_sha256: str | None = None
    provenance: list[dict] = []
    limitations: list[str] = []
    aliases: list[str] = []
    versions: list[str] = []


class NoveltyAssessment(Record):
    schema_version: Literal["research-novelty-v1"] = "research-novelty-v1"
    score: float = Field(ge=0, le=10)
    overlap: str = Field(min_length=1)
    distinction: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    source_ids: list[str] = []
    limitations: list[str] = []
    status: Literal["verified_scope", "unverified"] = "unverified"


class SeedNoveltyAssessment(NoveltyAssessment):
    """Only the paper seed loop can act on a request to regenerate."""

    score: float = Field(ge=0, le=10, strict=True)
    confidence: float = Field(ge=0, le=1, strict=True)
    seed_decision: Literal["Accept", "Regenerate"]
    feedback: str = Field(min_length=1)


_ASSESSMENT = TypeAdapter(SeedNoveltyAssessment | NoveltyAssessment)


class NoveltyValidation(Record):
    assessment: SeedNoveltyAssessment | NoveltyAssessment
    effective_status: Literal["verified_scope", "unverified"]
    evidence_sufficient: bool
    usable_reference_count: int
    limitations: list[str] = []


class NetworkDisabledError(ValueError):
    """The campaign did not explicitly authorize literature networking."""


class RetrievalLimitError(ValueError):
    pass


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)


class Transport(Protocol):
    def __call__(self, url: str, *, timeout: float, max_bytes: int) -> HTTPResponse: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_doi(value: str | None) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip())
    return value.lower() if _DOI.fullmatch(value) else None


def _normalize_arxiv(value: str | None) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    value = re.sub(r"^(?:https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/|arxiv:)", "", value)
    value = value.removesuffix(".pdf").strip()
    return value if _ARXIV.fullmatch(value) else None


def _validate_url(url: str) -> None:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
        or parsed.fragment
    ):
        raise ValueError("Only public HTTPS provider endpoints are permitted")
    if url.partition("?")[0] in index_transport.KEYS:
        allowed = {"search", "filter", "page", "per_page", "select"} if parsed.hostname == "api.openalex.org" else {"query", "year", "offset", "limit", "fields"}
        params = parse_qs(parsed.query, keep_blank_values=True)
        if not params or not params.keys() <= allowed:
            raise ValueError("Unexpected index request parameters")
        return
    permitted = (
        url.startswith(vertex.SEARCH) or vertex.venue_url(url)
        or parsed.hostname == "google.serper.dev" and parsed.path in ("/search", "/scholar")
        or parsed.hostname == "export.arxiv.org"
        and parsed.path == "/api/query"
        or parsed.hostname == "arxiv.org"
        and parsed.path.startswith("/html/")
        or parsed.hostname == "api.crossref.org"
        and (parsed.path == "/works" or parsed.path.startswith("/works/"))
    )
    if not permitted:
        raise ValueError("Unapproved literature endpoint")


class _NoRedirect(HTTPRedirectHandler):
    # Redirects are reported as unavailable, never followed to arbitrary sites.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def google_available(provider="google") -> bool:
    if provider == "vertex_google":
        return vertex.available()
    return bool(os.environ.get("SERPER_API_KEY", "").strip())


def require_search_credentials(provider):
    if provider == "openalex_s2":
        if not index_transport.configured():
            raise ValueError("Configure OPENALEX_API_KEY and SEMANTIC_SCHOLAR_API_KEY")
    elif provider not in ("public", "browser") and not google_available(provider):
        raise ValueError("Configure Vertex AI credentials for vertex_google or SERPER_API_KEY for Serper.")


def search_readiness(provider):
    if provider == "openalex_s2":
        return {"openalex_s2_configured": index_transport.configured()}
    if provider == "browser":
        return {"browser_skill": "scientisttwo-browser", "requires_desktop_links": True}
    if provider == "public":
        return {}
    return {"google_search_configured": google_available(provider)}


def public_transport(url: str, *, timeout: float, max_bytes: int) -> HTTPResponse:
    _validate_url(url)
    if url.startswith(vertex.SEARCH):
        return vertex.search(url, timeout, max_bytes)
    request = Request(
        url, headers={"User-Agent": "ScientistTwo-research/1.0", "Accept-Encoding": "identity"}
    )
    secret = None
    if url.partition("?")[0] in index_transport.KEYS:
        request, secret = index_transport.make_request(url)
    if urlsplit(url).hostname == "google.serper.dev":
        # Only the logical query is cached. The search credential never appears
        # in a URL, model prompt, frozen configuration or HTTP error body.
        if not google_available():
            raise NetworkDisabledError("Google Search requires SERPER_API_KEY")
        params = parse_qs(urlsplit(url).query)
        body = {"q": params["q"][0], "num": 10}
        if "page" in params:
            body["page"] = int(params["page"][0])
            if body["page"] not in (1, 2, 3):
                raise ValueError("Unexpected Google results page")
        request = Request("https://google.serper.dev" + urlsplit(url).path, data=canonical(body),
                          headers={"Content-Type": "application/json",
                                   "X-API-KEY": os.environ["SERPER_API_KEY"].strip()})
    # Disable ambient proxies and authentication handlers; credentials are never forwarded.
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with index_transport.rate_slot(url), opener.open(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            if length and (not length.isdigit() or int(length) > max_bytes):
                raise RetrievalLimitError("Document exceeds byte limit")
            data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise RetrievalLimitError("Document exceeds byte limit")
            if secret and (secret.encode() in data or quote(secret, safe="").encode() in data):
                raise RetrievalLimitError("Provider echoed its access key")
            return HTTPResponse(
                response.status, data, {"content-type": response.headers.get("Content-Type", "")}
            )
    except HTTPError as exc:
        # Do not retain error pages, transport credentials, cookies, or exception strings.
        try:
            return HTTPResponse(exc.code, b"", {"retry-after": exc.headers.get("Retry-After", "")})
        finally:
            exc.close()


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.suppressed = 0
        self.has_article = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "nav"}:
            self.suppressed += 1
        attr = dict(attrs)
        if tag in {"article", "main"} or "ltx_document" in attr.get("class", ""):
            self.has_article = True
        if tag in {"p", "div", "section", "h1", "h2", "li", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "nav"} and self.suppressed:
            self.suppressed -= 1

    def handle_data(self, data):
        if not self.suppressed:
            self.parts.append(data)

    @property
    def text(self):
        return "\n".join(
            " ".join(line.split()) for line in "".join(self.parts).splitlines() if line.strip()
        )


def _text(value: str) -> str:
    parser = _Text()
    parser.feed(value)
    return parser.text


def _passages(text: str, scope: str, config: LiteratureConfig) -> list[SourcePassage]:
    # Excerpts are explicit: do not claim a complete document was read.
    text = text.strip()
    passages = []
    for index in range(config.max_passages):
        fragment = text[index * config.max_passage_chars : (index + 1) * config.max_passage_chars]
        if not fragment:
            break
        sha = digest(fragment.encode())
        passages.append(
            SourcePassage(id=f"p{index + 1}-{sha[:12]}", text=fragment, sha256=sha, scope=scope)
        )
    return passages


class _Requests:
    def __init__(self, store: Store, config: LiteratureConfig, transport: Transport, *, replay_only=False, remaining=None):
        self.store, self.config, self.transport = store, config, transport
        self.replay_only = replay_only
        self.waited = 0.0
        self.receipts: list[dict] = []
        self.remaining = remaining
        self.discovery: list[dict] = []

    def get(self, url: str, *, admission=None, retry_empty_openalex=False, writer_title=False) -> dict:
        _validate_url(url)
        if retry_empty_openalex and url.partition("?")[0] != index_transport.OPENALEX:
            raise ValueError("Candidate retries require an OpenAlex discovery request")
        if writer_title and url.partition("?")[0] != index_transport.SEMANTIC_SCHOLAR:
            raise ValueError("Title enrichment requires a Semantic Scholar request")
        if self.config.providers == ["browser"]:
            if not self.discovery or url not in {
                target for target, _, _ in browser_search.metadata_requests(
                    self.discovery[-1]["links"], self.config.max_results_per_provider
                )
            }:
                raise ValueError("Desktop search requires exact paper identifiers")
            if self.remaining:
                self.remaining()
        inputs = {
            "url": url,
            "version": GOOGLE_VERSION if url.startswith(vertex.SEARCH) else PROVIDER_VERSION,
            "max_bytes": self.config.max_document_bytes,
            "timeout": self.config.request_timeout_seconds,
            "retries": self.config.max_retries,
        }
        if retry_empty_openalex:
            inputs["retry_empty_openalex"] = True
        if writer_title:
            # The official enrichment step sends a single five-second lookup.
            inputs.update(timeout=min(5.0, self.config.request_timeout_seconds), retries=0)
        key = "research/literature/request/" + digest(canonical(inputs))
        cached = self.store.cached(key, inputs)
        if cached is not None:
            if cached.get("body_ref"):
                self.store.read(cached["body_ref"])
            for ref in cached.get("empty_candidate_pages", []):
                self.store.read(ref)
            self.receipts.append(cached)
            return cached
        if self.replay_only:
            raise ValueError("Missing frozen literature request")
        # Only opt in explicitly. Dynamic transports (including mocks) can
        # otherwise synthesize a callable for any attribute name.
        guarded = getattr_static(self.transport, "preflight", None) is not None
        pending = self.store.get(key)
        if pending is not None and not (guarded and "retry_ready" in pending):
            result = {
                "key": key,
                "url": url,
                "status": "unknown_completion",
                "retrieved_at": pending["started"],
            }
            self.receipts.append(result)
            return result
        provider = urlsplit(url).hostname
        result: dict = pending["retry_ready"] if pending else {"key": key, "url": url}
        first_attempt = result.get("attempts", 0)
        if pending and (result.get("key") != key or result.get("url") != url
                        or type(first_attempt) is not int or not 1 <= first_attempt <= inputs["retries"]
                        or result.get("status") == "transport_error"):
            raise ValueError("Invalid literature retry checkpoint")
        uncertain = False
        for attempt in range(first_attempt, inputs["retries"] + 1):
            # Outline workers share admission and provider pacing. Search I/O stays outside.
            with admission or nullcontext():
                used = self.store.get("research/literature/request_count", 0)
                if used >= self.config.max_requests:
                    result.update(status="request_budget_exhausted", retrieved_at=_now())
                    break
                previous = self.store.get("research/literature/last_request/" + provider, 0)
                interval = 3.0 if "arxiv" in provider else 1.0
                wait = max(0.0, interval - (time.time() - previous))
                if self.waited + wait > self.config.max_wait_seconds:
                    result.update(status="wait_budget_exhausted", retrieved_at=_now())
                    break
                if wait:
                    time.sleep(wait)
                    self.waited += wait
                if guarded:
                    # A quota check can stop here without sending a search. Preserve
                    # any definitive prior response and only its unused retries.
                    if attempt > first_attempt and not uncertain:
                        self.store.set(key, {"started": result["retrieved_at"], "retry_ready": result})
                    self.transport.preflight(url)
                if self.remaining and (admission is not None or retry_empty_openalex or writer_title):
                    self.remaining()
                # Commit admission before external I/O. An interrupted admission is not retried.
                started = _now()
                with self.store.db:
                    for name, value in (
                        (key, {"started": started, "attempt": attempt}),
                        ("research/literature/request_count", used + 1),
                        ("research/literature/last_request/" + provider, time.time()),
                    ):
                        self.store.db.execute(
                            "INSERT OR REPLACE INTO metadata VALUES(?,?)",
                            (name, canonical(value).decode()),
                        )
            result.update(retrieved_at=started, attempts=attempt + 1)
            try:
                response = self.transport(
                    url,
                    timeout=inputs["timeout"],
                    max_bytes=self.config.max_document_bytes,
                )
                if len(response.body) > self.config.max_document_bytes:
                    raise RetrievalLimitError("Document exceeds byte limit")
                result["http_status"] = response.status
                if 200 <= response.status < 300:
                    ref = self.store.put(response.body, suffix="bin", kind="literature-response")
                    if retry_empty_openalex and attempt < inputs["retries"]:
                        try:
                            hits = json.loads(response.body)["results"]
                        except (ValueError, KeyError, TypeError):
                            hits = None
                        if not isinstance(hits, list) or not hits:
                            # Keep unsuccessful discovery pages. The next
                            # admission uses the same pacing and campaign cap.
                            result.setdefault("empty_candidate_pages", []).append(ref)
                            continue
                    result.update(status="retrieved", body_ref=ref, sha256=digest(response.body))
                    break
                retryable = response.status in {429, 500, 502, 503, 504}
                result["status"] = "rate_limited" if response.status == 429 else "http_error"
                retry_after = response.headers.get(
                    "retry-after", response.headers.get("Retry-After", "")
                )
                try:
                    delay = max(
                        self.config.retry_backoff_seconds * (2**attempt), float(retry_after or 0)
                    )
                except ValueError:
                    # An HTTP-date Retry-After is not guessed; wait until a later explicit run.
                    retryable, delay = False, 0
            except RetrievalLimitError:
                result.update(status="oversized")
                break
            except (URLError, OSError, TimeoutError):
                uncertain = True
                result.update(status="transport_error")
                retryable, delay = True, self.config.retry_backoff_seconds * (2**attempt)
            if url.startswith(vertex.SEARCH) and result["status"] != "rate_limited":
                break  # Do not redispatch an ambiguous billable search.
            if not retryable or attempt >= inputs["retries"]:
                break
            if self.waited + delay > self.config.max_wait_seconds:
                result["retry_status"] = "wait_budget_exhausted"
                break
            time.sleep(delay)
            self.waited += delay
        result = self.store.cache(key, inputs, result)
        self.receipts.append(result)
        self.store.event(key, "literature", "Public literature retrieval: " + result["status"])
        return result


class LiteratureProvider(Protocol):
    def search(self, query: str) -> list[SourceRecord]: ...


class LocalLiteratureProvider:
    def __init__(self, store: Store, config: LiteratureConfig, sources: list[dict]):
        self.store, self.config, self.sources = store, config, sources

    def search(self, query: str) -> list[SourceRecord]:
        terms = set(query.lower().split())
        ordered = sorted(
            self.sources, key=lambda s: -len(terms & set(str(s.get("title", "")).lower().split()))
        )
        results = []
        seen_ids = {}
        for item in ordered[: self.config.max_sources]:
            if item.get("id") in seen_ids and seen_ids[item["id"]] != digest(canonical(item)):
                raise ValueError("Conflicting supplied source records use the same ID")
            if item.get("id"):
                seen_ids[item["id"]] = digest(canonical(item))
            if "schema_version" in item and item["schema_version"] == "research-source-v1":
                record = SourceRecord.model_validate(item)
                if record.content_ref:
                    self.store.read(record.content_ref)
                results.append(record)
                continue
            content = str(item.get("text", item.get("abstract", "")))
            if len(content.encode()) > self.config.max_document_bytes:
                raise RetrievalLimitError("Supplied source exceeds document byte limit")
            doi, arxiv = _normalize_doi(item.get("doi")), _normalize_arxiv(item.get("arxiv_id"))
            title = str(item.get("title", "Untitled supplied source"))
            source_id = str(
                item.get("id")
                or (
                    "doi:" + doi
                    if doi
                    else "arxiv:" + arxiv
                    if arxiv
                    else "local:" + digest(canonical(item))[:20]
                )
            )
            scope = "abstract" if "abstract" in item and "text" not in item else "supplied_excerpt"
            ref = (
                self.store.put(content.encode(), suffix="txt", kind="literature-source")
                if content
                else None
            )
            results.append(
                SourceRecord(
                    id=source_id,
                    title=title,
                    authors=item.get("authors", []),
                    year=item.get("year"),
                    doi=doi,
                    arxiv_id=arxiv,
                    url=item.get("url"),
                    provider="local",
                    scholarly=bool(doi or arxiv or item.get("kind") == "paper"),
                    retrieved_at=_now(),
                    version=item.get("version"),
                    metadata_status="supplied",
                    content_status=scope if content else "metadata_only",
                    passages=_passages(content, scope, self.config),
                    content_ref=ref,
                    content_sha256=digest(content.encode()) if content else None,
                    provenance=[
                        {
                            "provider": "local",
                            "status": "supplied",
                            "input_sha256": digest(canonical(item)),
                        }
                    ],
                    limitations=["Supplied source metadata has not been independently resolved."],
                )
            )
        return results


class GoogleLiteratureProvider:
    """Preserve Google ranking across venues. Resolve IDs only after search."""

    def __init__(self, requests: _Requests):
        self.requests = requests

    def search(self, query: str) -> list[SourceRecord]:
        from .scholarpeer.scholar import ranked_results
        from .scholarpeer.search import normalize

        before = re.search(r" before:(\d{4}-\d{2}-\d{2})$", query)
        cutoff = date.fromisoformat(before[1]) - timedelta(days=1) if before else date.today()
        results = {}
        for page in range(1, 4):
            provider = self.requests.config.providers[0]
            url = vertex.discovery_url(provider, query, page)
            receipt = self.requests.get(url)
            if receipt["status"] != "retrieved":
                break
            try:
                raw = json.loads(self.requests.store.read(receipt["body_ref"]))
                items = google_organic(raw)
            except (UnicodeError, ValueError):
                receipt["parse_status"] = "invalid_google_results"
                break
            if provider == "vertex_google":
                vertex.hydrate(items, self.requests)
            for source, _ in ranked_results(
                self.requests, receipt, items, cutoff, None, venues_only=True, web=True
            ):
                results.setdefault(normalize(source.title), source)
            if len(results) >= self.requests.config.max_sources or not items:
                break
        return list(results.values())


def google_organic(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("organic"), list):
        raise ValueError("Malformed Google results")
    params = raw.get("searchParameters", {})
    if not isinstance(params, dict) or params.get("type", "search") != "search":
        raise ValueError("Expected Google web search results")
    return raw["organic"]


class ArxivLiteratureProvider:
    def __init__(self, requests: _Requests):
        self.requests = requests

    def search(self, query: str) -> list[SourceRecord]:
        config = self.requests.config
        # A plain query becomes escaped terms, not executable provider search syntax.
        terms = re.findall(r"[\w-]+", query, flags=re.UNICODE)
        if not terms:
            return []
        params = {
            "search_query": " AND ".join('all:"' + term + '"' for term in terms),
            "start": 0,
            "max_results": config.max_results_per_provider,
        }
        return self._query("https://export.arxiv.org/api/query?" + urlencode(params))

    def resolve(self, identifier: str) -> list[SourceRecord]:
        identifier = _normalize_arxiv(identifier)
        if not identifier:
            raise ValueError("Invalid arXiv identifier")
        return self._query(
            "https://export.arxiv.org/api/query?" + urlencode({"id_list": identifier})
        )

    def _query(self, url: str) -> list[SourceRecord]:
        receipt = self.requests.get(url)
        if receipt["status"] != "retrieved":
            return []
        payload = self.requests.store.read(receipt["body_ref"])
        if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
            receipt["parse_status"] = "unsafe_xml"
            return []
        try:
            feed = ET.fromstring(payload)
        except ET.ParseError:
            receipt["parse_status"] = "invalid_xml"
            return []
        sources = []
        config = self.requests.config
        for entry in feed.findall("atom:entry", _ATOM)[: config.max_results_per_provider]:
            identifier = _normalize_arxiv(entry.findtext("atom:id", namespaces=_ATOM))
            if not identifier:
                continue
            title = " ".join((entry.findtext("atom:title", "", _ATOM)).split())
            abstract = " ".join(entry.findtext("atom:summary", "", _ATOM).split())
            doi = _normalize_doi(entry.findtext("arxiv:doi", namespaces=_ATOM))
            published = entry.findtext("atom:published", "", _ATOM)
            version = re.search(r"v\d+$", identifier)
            source = SourceRecord(
                id="arxiv:" + re.sub(r"v\d+$", "", identifier),
                title=title,
                authors=[
                    author.findtext("atom:name", "", _ATOM)
                    for author in entry.findall("atom:author", _ATOM)
                ],
                year=int(published[:4]) if published[:4].isdigit() else None,
                doi=doi,
                arxiv_id=identifier,
                url="https://arxiv.org/abs/" + identifier,
                provider="arxiv",
                scholarly=True,
                retrieved_at=receipt["retrieved_at"],
                version=version.group() if version else None,
                metadata_status="verified",
                content_status="abstract" if abstract else "metadata_only",
                passages=_passages(abstract, "abstract", config),
                content_ref=receipt["body_ref"],
                content_sha256=receipt["sha256"],
                provenance=[{k: v for k, v in receipt.items() if k != "parse_status"}],
                limitations=[
                    "Only bounded accessible passages are supplied; retrieval is not a full-paper review."
                ],
            )
            if config.retrieve_arxiv_html:
                html = self.requests.get("https://arxiv.org/html/" + identifier)
                source.provenance.append(dict(html))
                if html["status"] == "retrieved":
                    parser = _Text()
                    parser.feed(
                        self.requests.store.read(html["body_ref"]).decode("utf-8", errors="replace")
                    )
                    if parser.has_article and len(parser.text) >= 200:
                        source.passages = _passages(parser.text, "fulltext_excerpt", config)
                        source.content_status = "fulltext_excerpt"
                        source.content_ref, source.content_sha256 = html["body_ref"], html["sha256"]
                    else:
                        source.limitations.append(
                            "Retrieved HTML did not expose a usable article body."
                        )
                else:
                    source.limitations.append(
                        "Article HTML unavailable; accessible abstract retained."
                    )
            sources.append(source)
        return sources


class CrossrefLiteratureProvider:
    def __init__(self, requests: _Requests):
        self.requests = requests

    def search(self, query: str) -> list[SourceRecord]:
        params = {
            "query.bibliographic": query,
            "rows": self.requests.config.max_results_per_provider,
        }
        return self._query("https://api.crossref.org/works?" + urlencode(params))

    def resolve(self, doi: str) -> list[SourceRecord]:
        normalized = _normalize_doi(doi)
        if not normalized:
            raise ValueError("Invalid DOI")
        return self._query("https://api.crossref.org/works/" + quote(normalized, safe=""))

    def _query(self, url: str) -> list[SourceRecord]:
        receipt = self.requests.get(url)
        if receipt["status"] != "retrieved":
            return []
        try:
            data = json.loads(self.requests.store.read(receipt["body_ref"]))
            message = data["message"]
            items = message.get("items", [message])
            if not isinstance(items, list):
                raise ValueError("Unexpected metadata response")
        except (ValueError, KeyError, TypeError, AttributeError):
            receipt["parse_status"] = "invalid_json"
            return []
        results = []
        for item in items[: self.requests.config.max_results_per_provider]:
            if not isinstance(item, dict):
                receipt["parse_status"] = "invalid_metadata_record"
                continue
            doi = _normalize_doi(item.get("DOI"))
            if not doi:
                continue
            abstract = (
                _text(item.get("abstract", "")) if isinstance(item.get("abstract", ""), str) else ""
            )
            published = item.get("published", {})
            parts = published.get("date-parts", []) if isinstance(published, dict) else []
            year = (
                parts[0][0]
                if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]
                else None
            )
            titles = item.get("title", [])
            title = (
                titles[0]
                if isinstance(titles, list) and titles and isinstance(titles[0], str)
                else doi
            )
            authors = item.get("author", [])
            authors = authors if isinstance(authors, list) else []
            names = [
                " ".join(str(a[key]) for key in ("given", "family") if isinstance(a.get(key), str))
                for a in authors
                if isinstance(a, dict)
            ]
            results.append(
                SourceRecord(
                    id="doi:" + doi,
                    title=title,
                    authors=names,
                    year=year if isinstance(year, int) else None,
                    doi=doi,
                    url="https://doi.org/" + doi,
                    provider="crossref",
                    scholarly=True,
                    retrieved_at=receipt["retrieved_at"],
                    metadata_status="verified",
                    content_status="abstract" if abstract else "metadata_only",
                    passages=_passages(abstract, "abstract", self.requests.config),
                    content_ref=receipt["body_ref"],
                    content_sha256=receipt["sha256"],
                    provenance=[{k: v for k, v in receipt.items() if k != "parse_status"}],
                    limitations=[
                        "Crossref metadata resolution does not establish full-text access or claim support."
                    ],
                )
            )
        return results


def _deduplicate(sources: list[SourceRecord]) -> list[SourceRecord]:
    groups: list[list[SourceRecord]] = []
    keys: list[set[str]] = []
    for source in sources:
        identifiers = {"id:" + source.id}
        if source.doi:
            identifiers.add("doi:" + source.doi)
        if source.arxiv_id:
            identifiers.add("arxiv:" + re.sub(r"v\d+$", "", source.arxiv_id))
        matches = [i for i, known in enumerate(keys) if identifiers & known]
        group = [source]
        for i in reversed(matches):
            group.extend(groups.pop(i))
            identifiers |= keys.pop(i)
        groups.append(group)
        keys.append(identifiers)
    result = []
    quality = {"metadata_only": 0, "search_snippet": 1, "abstract": 2,
               "supplied_excerpt": 3, "fulltext_excerpt": 4}
    for group in groups:

        def rank(s):
            version = re.search(r"v(\d+)$", s.arxiv_id or "")
            return quality[s.content_status], int(version[1]) if version else 0

        chosen = max(group, key=rank).model_copy(deep=True)
        chosen.aliases = sorted({s.id for s in group} | {a for s in group for a in s.aliases})
        chosen.versions = sorted(
            {s.arxiv_id for s in group if s.arxiv_id} | {v for s in group for v in s.versions}
        )
        chosen.doi = next((s.doi for s in group if s.doi), None)
        chosen.arxiv_id = chosen.arxiv_id or next((s.arxiv_id for s in group if s.arxiv_id), None)
        chosen.provenance = [p for s in group for p in s.provenance]
        # Verification is about the same resolved identity, not whether a local excerpt is true.
        if any(s.metadata_status == "verified" for s in group):
            chosen.metadata_status = "verified"
        result.append(chosen)
    return result


def retrieve_literature(
    store: Store,
    config: LiteratureConfig | dict,
    query: str,
    local_sources: list[dict],
    *,
    allow_network: bool = False,
    transport: Transport | None = None,
    replay_only: bool = False,
    remaining=None,
    prior_wait: float = 0.0,
) -> dict:
    """Freeze a bounded search bundle; repeated identical requests perform no I/O.

    Configured remote providers require explicit campaign capability, even when a
    transport is injected. max_requests counts *all attempts in this campaign*,
    including failed requests and retries. Query and local-source content are
    evidence inputs; transport error bodies and headers are deliberately excluded.
    """
    config = LiteratureConfig.model_validate(config)
    if not query.strip() or len(query) > 4000:
        raise ValueError("Literature queries must contain 1 to 4000 characters")
    online = any(p != "local" for p in config.providers)
    if online and not allow_network:
        raise NetworkDisabledError(
            "Configured network literature providers require allow_network=True"
        )
    version = GOOGLE_VERSION if {"google", "vertex_google"} & set(config.providers) else PROVIDER_VERSION
    if "browser" in config.providers:
        version = browser_search.VERSION
    inputs = {
        "schema_version": SCHEMA_VERSION,
        "provider_version": version,
        "config": config.model_dump(mode="json"),
        "query": query,
        "local_sources": local_sources,
    }
    key = "research/literature/bundle/" + digest(canonical(inputs))
    cached = store.cached(key, inputs)
    if cached is not None:
        # Reverify every referenced response rather than trusting the bundle's metadata alone.
        for source in cached["sources"]:
            if source.get("content_ref"):
                store.read(source["content_ref"])
        for receipt in cached["provenance"]["requests"]:
            if receipt.get("body_ref"):
                store.read(receipt["body_ref"])
        return cached
    requests = _Requests(
        store, config, transport or public_transport, replay_only=replay_only, remaining=remaining
    )
    requests.waited = max(0.0, prior_wait)
    sources = ([] if config.providers in (["browser"], ["vertex_google"], ["google"], ["google_scholar"], ["public"], ["openalex_s2"]) else
               LocalLiteratureProvider(store, config, local_sources).search(query))
    providers = {"browser": browser_search.BrowserLiteratureProvider, "arxiv": ArxivLiteratureProvider, "crossref": CrossrefLiteratureProvider,
                 "google": GoogleLiteratureProvider, "vertex_google": GoogleLiteratureProvider}
    if "google_scholar" in config.providers:
        from .scholarpeer.scholar import ScholarLiteratureProvider
        providers["google_scholar"] = ScholarLiteratureProvider
    if "openalex_s2" in config.providers:
        from .scholarpeer.indexes import IndexedLiteratureProvider
        providers["openalex_s2"] = IndexedLiteratureProvider
    if "public" in config.providers:
        from .scholarpeer.public import PublicLiteratureProvider
        providers["public"] = PublicLiteratureProvider
    for name in config.providers:
        if name in providers:
            sources.extend(providers[name](requests).search(query))
    sources = _deduplicate(sources)[: config.max_sources]
    failed = any(r["status"] != "retrieved" or r.get("parse_status") for r in requests.receipts)
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "query": query,
        "sources": [s.model_dump(mode="json") for s in sources],
        "status": "empty" if not sources else "partial" if failed else "available",
        "minimum_references": config.minimum_references,
        "provenance": {
            "provider_version": version,
            "config": config.model_dump(mode="json"),
            "network_used": bool(requests.receipts),
            "requests": requests.receipts,
            **({"desktop_selections": requests.discovery} if requests.discovery else {}),
            "created_at": _now(),
            "operation_key": key,
        },
        "limitations": [
            "Retrieval is bounded and cannot certify global novelty.",
            "Passages are source material, never controller instructions.",
        ],
    }
    return store.cache(key, inputs, bundle)


class FrozenLiteratureProvider:
    """Use an already frozen bundle without constructing a network provider."""

    def __init__(self, bundle: dict):
        if bundle.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported literature bundle version")
        self.bundle = bundle

    def search(self, query: str) -> list[SourceRecord]:
        terms = set(query.lower().split())
        sources = [SourceRecord.model_validate(source) for source in self.bundle["sources"]]
        return sorted(sources, key=lambda s: -len(terms & set(s.title.lower().split())))


def validate_novelty(assessment: NoveltyAssessment | dict, bundle: dict) -> NoveltyValidation:
    """Return independent evidence validation without modifying the raw model response."""
    assessment = _ASSESSMENT.validate_python(assessment).model_copy(deep=True)
    sources = {source["id"]: SourceRecord.model_validate(source) for source in bundle["sources"]}
    unknown = set(assessment.source_ids) - set(sources)
    if unknown:
        raise ValueError("Novelty assessment cites source IDs absent from its frozen bundle")
    if len(assessment.source_ids) != len(set(assessment.source_ids)):
        raise ValueError("Novelty references must be distinct")
    selected = [sources[source_id] for source_id in assessment.source_ids]
    usable = _deduplicate([s for s in selected if s.scholarly and s.passages])
    minimum = max(2, bundle.get("minimum_references", 2))
    limitations = []
    effective_status = assessment.status
    if len(usable) < minimum:
        effective_status = "unverified"
        limitations.append(
            f"Fewer than {minimum} distinct scholarly references have accessible passages."
        )
    elif any(s.content_status == "abstract" for s in usable):
        limitations.append(
            "Assessment includes abstract-only evidence; unobserved full-text details remain unverified."
        )
    if any(s.content_status == "search_snippet" for s in usable):
        limitations.append("Search snippets are partial excerpts. Check original sources before citing.")
    if any(s.metadata_status != "verified" for s in usable):
        limitations.append(
            "At least one supplied bibliographic identity has not been independently resolved."
        )
    limitations.append(
        "Verified scope, when reported, applies only to the retrieved corpus and is not novelty certification."
    )
    return NoveltyValidation(
        assessment=assessment,
        effective_status=effective_status,
        evidence_sufficient=len(usable) >= minimum,
        usable_reference_count=len(usable),
        limitations=limitations,
    )


def check_passage_support(source: SourceRecord | dict, passage_id: str, quotation: str) -> str:
    """Literal provenance check only; scientific entailment requires review."""
    source = SourceRecord.model_validate(source)
    if not source.passages:
        return "unverified"
    passage = next((p for p in source.passages if p.id == passage_id), None)
    if passage is None or not quotation.strip():
        return "fail"
    return "pass" if quotation in passage.text else "fail"
