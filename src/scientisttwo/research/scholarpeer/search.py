"""Dated, replayable ScholarPeer searches. Resolve only allowlisted scholarly sources."""

from datetime import date, timedelta
import json
import re
import unicodedata
from urllib.parse import urlencode, urlsplit
import xml.etree.ElementTree as ET

from ...store import digest
from .. import browser_search, vertex
from ..policy import DEFAULT_SEARCH, search_options
from ..literature import (
    LiteratureConfig,
    google_organic,
    _Requests,
    _ATOM,
    _normalize_arxiv,
    public_transport,
    NetworkDisabledError,
)

# Use the official proceedings paths. A Google before: filter alone is not a publication date.
VENUES = {
    "proceedings.neurips.cc": ("NeurIPS", r"^/paper(?:_files)?/paper/(\d{4})/"),
    "papers.nips.cc": ("NeurIPS", r"^/paper(?:_files)?/paper/(\d{4})/"),
    "openaccess.thecvf.com": ("CVF", r"^/(?:content[_/])?(?:CVPR|ICCV)_?(\d{4})/"),
    "aclanthology.org": (
        "ACL Anthology",
        r"^/(\d{4})\.(?:acl|emnlp|naacl|eacl|tacl|findings|coling|aacl)",
    ),
    "ecva.net": ("ECCV", r"^/papers/eccv_(\d{4})/"),
    "www.ijcai.org": ("IJCAI", r"^/proceedings/(\d{4})/"),
    "icml.cc": ("ICML", r"^/virtual/(\d{4})/(?:poster|oral|spotlight)/"),
    "iclr.cc": ("ICLR", r"^/virtual/(\d{4})/(?:poster|oral|spotlight)/"),
}
SITES = ["arxiv.org/abs", *VENUES, "proceedings.mlr.press", "openreview.net/forum"]


def normalize(title):
    return "".join(c for c in unicodedata.normalize("NFKD", title).casefold() if c.isalnum())


def _review_source(entry, conferences):
    """ScholarPeer §3.1/G.7 accepts established and domain-specific venues."""
    from .scholar import CONFERENCE

    if entry["id"].startswith("arxiv:"):
        return True
    venue = entry["venue"].strip()
    if venue.casefold() in {"openalex", "semantic scholar", "crossref"} or re.search(
        r"\b(?:workshops?|journal|transactions)\b", venue, re.I
    ):
        return False
    return bool(CONFERENCE.search(venue)) or any(
        name.strip() and re.search(r"(?<!\w)" + re.escape(name.strip()) + r"(?!\w)", venue, re.I)
        for name in conferences
    )


def _iso(value):
    try:
        return date.fromisoformat(value[:10])
    except (TypeError, ValueError):
        return None


def _proceedings(item, lower, cutoff):
    link = item.get("link", "")
    parts = urlsplit(link)
    title, snippet = item.get("title"), item.get("snippet")
    if not all(isinstance(v, str) and v.strip() for v in (title, snippet)):
        return None
    host = parts.netloc
    if host in VENUES:
        venue, pattern = VENUES[host]
        match = re.search(pattern, parts.path, re.I)
    elif host in {"openreview.net", "proceedings.mlr.press"}:
        # Reject generic submissions, workshop and anonymous forum results.
        if host == "openreview.net" and parts.path != "/forum":
            return None
        match = re.search(
            r"(?:published (?:at|as (?:a )?(?:conference )?paper (?:at|in)) |proceedings of (?:the )?(?:\d+\w+ )?)"
            r"(ICLR|NeurIPS|ICML|International Conference on Machine Learning|AISTATS)"
            r"[, (]+(20\d{2})\b",
            item.get("venue_text", snippet),
            re.I,
        )
        if not match:
            return None
        venue = match.group(1)
    else:
        return None
    if not match:
        return None
    year = int(match.groups()[-1])
    if not 1900 <= year <= cutoff.year:
        return None
    # For year-only records require the entire interval to fall inside the window.
    earliest, latest = date(year, 1, 1), date(year, 12, 31)
    exact = _iso(item.get("publication_date"))
    if exact:
        if exact.year != year or exact > cutoff or (lower and exact < lower):
            return None
    elif latest > cutoff or (lower and earliest < lower):
        return None
    return {
        "id": "venue:" + digest(link.encode())[:24],
        "url": link,
        "title": title[:600],
        "venue": venue,
        "published": exact.isoformat() if exact else str(year),
        "precision": "day" if exact else "year",
        "scope": "proceedings abstract"
        if item.get("is_abstract")
        else "proceedings search snippet",
        "text": snippet[: 4000 if item.get("is_abstract") else 2000],
    }


def arxiv_entries(body, ids, lower, cutoff):
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("Unsafe arXiv response")
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise ValueError("Malformed arXiv response") from exc
    records = {}
    for entry in root.findall("atom:entry", _ATOM):

        def get(tag):
            return " ".join(entry.findtext("atom:" + tag, "", _ATOM).split())

        full = _normalize_arxiv(get("id"))
        if not full:
            continue
        ident = re.sub(r"v\d+$", "", full)
        if ident not in ids:
            continue
        published, updated = _iso(get("published")), _iso(get("updated"))
        # Never serve a revision made after the cutoff, even for an old first submission.
        if (
            not published
            or published > cutoff
            or (lower and published < lower)
            or (updated and (updated > cutoff or updated < published))
            or (not updated and not full.endswith("v1"))
            or not get("title")
            or not get("summary")
        ):
            continue
        records[ident] = {
            "id": "arxiv:" + ident,
            "url": "https://arxiv.org/abs/" + full,
            "title": get("title"),
            "venue": "arXiv",
            "published": published.isoformat(),
            "precision": "day",
            "revision": (updated or published).isoformat(),
            "authors": [n.text for n in entry.findall("atom:author/atom:name", _ATOM) if n.text],
            "scope": "arXiv abstract",
            "text": get("summary")[:4000],
        }
    return records


def _terms(query):
    terms = re.findall(r"[\w-]+", query)[:22]
    if (
        not terms
        or len(query) > 240
        or any(ch in query for ch in ("/", "@", "\\", ":", "\n"))
        or any(len(term) > 60 for term in terms)
    ):
        raise ValueError("Expected short, public search keywords")
    return " ".join(terms)


class ScholarSearch:
    def __init__(
        self,
        store,
        cutoff,
        *,
        allow_network=False,
        transport=None,
        replay=False,
        remaining=None,
        max_requests=600,
        provider=DEFAULT_SEARCH,
    ):
        if not replay and not allow_network:
            raise NetworkDisabledError("ScholarPeer requires explicit literature networking")
        self.store = store
        self.cutoff = date.fromisoformat(cutoff)
        self.replay = replay
        self.transport, self.remaining = transport, remaining
        if provider not in ("browser", "public", "google", "google_scholar", "vertex_google", "openalex_s2"):
            raise ValueError("Unknown ScholarPeer search provider")
        self.provider = provider
        options = search_options(provider)
        # Retry settings participate in frozen request identity, even offline.
        if (provider == "openalex_s2" and hasattr(store, "get")
                and store.get("research/literature/index_policy") == "paced-v1"):
            options.update(max_retries=2, retry_backoff_seconds=3., max_wait_seconds=60.)
        self.config = LiteratureConfig(
            providers=[provider],
            max_requests=max_requests,
            max_results_per_provider=10,
            **options,
            retrieve_arxiv_html=False,
        )
        self.log = []

    def _one(self, query, lower, page, *, fallback=False, review_venues=None):
        if self.remaining:
            self.remaining()
        client = _Requests(
            self.store, self.config, self.transport or public_transport, replay_only=self.replay
        )

        if self.provider in ("openalex_s2", "public", "google_scholar"):
            if self.provider == "openalex_s2" and not fallback:
                from .indexes import index_results as retrieve
            elif self.provider == "public" or fallback:
                from .public import public_results as retrieve
            else:
                from .scholar import scholar_results as retrieve
            options = {}
            if self.provider == "openalex_s2" and not fallback:
                options["review_venues"] = review_venues
            papers = [
                entry for _, entry in retrieve(client, query, self.cutoff, lower, page, **options)
            ]
            if fallback and review_venues is not None:
                papers = [entry for entry in papers if _review_source(entry, review_venues)]
            self.log.append(
                {
                    "provider": "public" if fallback else self.provider,
                    "query": query,
                    "page": page,
                    "requests": [r["key"] for r in client.receipts],
                    "accepted": [v["id"] for v in papers],
                }
            )
            return papers

        def fetch(url):
            receipt = client.get(url)
            if receipt["status"] != "retrieved":
                raise ValueError("ScholarPeer retrieval unavailable: " + receipt["status"])
            body = self.store.read(receipt["body_ref"])
            if digest(body) != receipt["sha256"]:
                raise ValueError("ScholarPeer receipt digest mismatch")
            return body

        restriction = f" before:{self.cutoff + timedelta(days=1)}"
        if lower:
            restriction += f" after:{lower - timedelta(days=1)}"
        domains = " OR ".join("site:" + host for host in SITES)
        q = _terms(query) + restriction + " (" + domains + ")"
        raw = json.loads(fetch(vertex.discovery_url(self.provider, q, page)))
        items = google_organic(raw)
        if self.provider == "vertex_google":
            vertex.hydrate(items, client)
        papers, ids, ranked = {}, [], []
        for item in items[:10]:
            link = item.get("link") if isinstance(item, dict) else None
            if not isinstance(link, str) or not link.startswith("https://") or len(link) > 1024:
                continue
            if link.startswith(("https://arxiv.org/abs/", "https://arxiv.org/pdf/")):
                ident = _normalize_arxiv(link.split("?")[0].split("#")[0])
                if ident:
                    ident = re.sub(r"v\d+$", "", ident)
                    if ident not in ids:
                        ids.append(ident)
                        ranked.append(ident)
            elif record := _proceedings(item, lower, self.cutoff):
                papers[record["id"]] = record
                ranked.append(record["id"])
        if ids:
            url = "https://export.arxiv.org/api/query?" + urlencode(
                {"id_list": ",".join(ids), "max_results": len(ids)}
            )
            papers.update(arxiv_entries(fetch(url), ids, lower, self.cutoff))
        self.log.append(
            {
                "provider": self.provider,
                "query": q,
                "page": page,
                "requests": [r["key"] for r in client.receipts],
                "accepted": [papers[k]["id"] for k in ranked if k in papers],
            }
        )
        return [papers[k] for k in ranked if k in papers]

    def find(self, queries, *, minimum=1, recent=False, exclude=(), review_venues=None):
        lower = None
        if recent:
            try:
                lower = self.cutoff.replace(year=self.cutoff.year - 3)
            except ValueError:
                lower = self.cutoff.replace(year=self.cutoff.year - 3, day=28)
        if self.provider == "browser":
            if self.remaining:
                self.remaining()
            client = _Requests(
                self.store, self.config, self.transport or public_transport,
                replay_only=self.replay, remaining=self.remaining,
            )
            pairs = browser_search.results(
                client, queries, self.cutoff, minimum=minimum, lower=lower, exclude=exclude
            )
            self.log.append({
                "provider": self.provider,
                "queries": [_terms(q) for q in queries],
                "desktop_selections": client.discovery,
                "requests": [r["key"] for r in client.receipts],
                "accepted": [paper["id"] for _, paper in pairs],
            })
            return [paper for _, paper in pairs]
        found = {}
        target = minimum or 2
        seen = {normalize(title) for title in exclude}
        for fallback in ([False, True] if self.provider == "openalex_s2" else [False]):
            for page in range(1, 4):
                for query in dict.fromkeys(queries):
                    for record in self._one(
                        query, lower, page, fallback=fallback, review_venues=review_venues
                    ):
                        title = normalize(record["title"])
                        if title and title not in seen:
                            if self.provider == "openalex_s2" and record["id"] in found:
                                continue
                            found[record["id"]] = record
                            seen.add(title)
                    if (page > 1 or fallback) and len(found) >= target:
                        break
                if len(found) >= target:
                    break
            if len(found) >= target:
                break
        if len(found) < minimum:
            raise ValueError(f"ScholarPeer retrieved {len(found)} eligible records, need {minimum}")
        return list(found.values())
