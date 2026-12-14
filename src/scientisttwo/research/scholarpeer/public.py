"""Optional key-free literature transport using arXiv and Crossref.

This is a different retrieval condition and is always labeled in the protocol.
"""

from calendar import monthrange
from datetime import date, timedelta
import json
import re
from urllib.parse import urlencode

from ..literature import ArxivLiteratureProvider, CrossrefLiteratureProvider, _normalize_doi
from .search import arxiv_entries, normalize, _terms


def _interval(parts):
    if not isinstance(parts, list) or not 1 <= len(parts) <= 3:
        return None
    if any(type(n) is not int for n in parts):
        return None
    try:
        start = date(*(parts + [1] * (3 - len(parts))))
        if len(parts) == 3:
            return start, start, "day"
        if len(parts) == 2:
            return start, start.replace(day=monthrange(*parts)[1]), "month"
        return start, start.replace(month=12, day=31), "year"
    except (ValueError, OverflowError):
        return None


def _crossref_dates(body, lower, cutoff):
    entries = {}
    message = json.loads(body)["message"]
    for row in message.get("items", [message]):
        if not isinstance(row, dict):
            continue
        published = row.get("published")
        parts = published.get("date-parts") if isinstance(published, dict) else None
        interval = _interval(parts[0]) if isinstance(parts, list) and parts else None
        if not interval:
            continue
        start, end, precision = interval
        if end > cutoff or (lower and start < lower):
            continue
        venues = row.get("container-title")
        venue = venues[0] if isinstance(venues, list) and venues else "Crossref"
        entries[_normalize_doi(row.get("DOI"))] = {
            "published": start.isoformat()[: {"day": 10, "month": 7, "year": 4}[precision]],
            "precision": precision,
            "venue": str(venue)[:400],
        }
    return entries


def public_results(requests, query, cutoff, lower=None, page=1):
    """Return pairs of original source records and dated review excerpts."""
    words = _terms(query)
    terms = [
        v
        for v in words.split()
        if v.casefold() not in {"a", "the", "and", "of", "in", "for", "on", "using", "with", "to"}
    ]
    if not terms:
        raise ValueError("Search requires topical keywords")
    # Prioritize the topic while letting the relevance ranker use the full term list.
    search = " AND ".join('all:"' + term + '"' for term in terms[:4])
    if len(terms) > 4:
        search += " AND (" + " OR ".join('all:"' + term + '"' for term in terms[4:]) + ")"
    rows = requests.config.max_results_per_provider
    offset = (page - 1) * rows
    arxiv = ArxivLiteratureProvider(requests)._query(
        "https://export.arxiv.org/api/query?"
        + urlencode(
            {"search_query": search, "start": offset, "max_results": rows, "sortBy": "relevance"}
        )
    )
    filters = ["until-pub-date:" + cutoff.isoformat(), "has-abstract:true"]
    if lower:
        filters.append("from-pub-date:" + lower.isoformat())
    crossref = CrossrefLiteratureProvider(requests)._query(
        "https://api.crossref.org/works?"
        + urlencode(
            {
                "query.bibliographic": words,
                "filter": ",".join(filters),
                "offset": offset,
                "rows": rows,
                "select": "DOI,title,abstract,author,published,container-title",
            }
        )
    )
    if any(r["status"] == "unknown_completion" for r in requests.receipts):
        raise ValueError("Uncommitted public literature request")
    if not any(r["status"] == "retrieved" and not r.get("parse_status") for r in requests.receipts):
        raise ValueError("Neither arXiv nor Crossref supplied a usable response")

    return dated_pairs(arxiv, crossref, requests, lower, cutoff)


def dated_pairs(arxiv, crossref, requests, lower, cutoff):
    dates = {}
    if arxiv:
        ids = [s.id.removeprefix("arxiv:") for s in arxiv]
        dates = arxiv_entries(
            requests.store.read(arxiv[0].provenance[0]["body_ref"]), ids, lower, cutoff
        )
    cr_dates = {}
    if crossref:
        cr_dates = _crossref_dates(requests.store.read(crossref[0].content_ref), lower, cutoff)
    ordered, seen = [], set()
    for row in [*arxiv, *crossref]:
        key = normalize(row.title)
        if not key or key in seen or not row.passages or row.title == row.doi:
            continue
        if row.provider == "arxiv":
            entry = dates.get(row.id.removeprefix("arxiv:"))
            if not entry or entry["url"] != row.url:
                continue
        else:
            metadata = cr_dates.get(row.doi)
            if not metadata:
                continue
            entry = {
                "id": row.id,
                "title": row.title,
                "url": row.url,
                "authors": row.authors,
                "scope": "Crossref abstract",
                "text": "".join(p.text for p in row.passages)[:4000],
                **metadata,
            }
        ordered.append((row, entry))
        seen.add(key)
    return ordered


class PublicLiteratureProvider:
    def __init__(self, requests):
        self.requests = requests

    def search(self, query):
        match = re.fullmatch(r"(.+) before:(\d{4}-\d{2}-\d{2})", query)
        if not match:
            raise ValueError("Public search needs a frozen publication cutoff")
        cutoff = date.fromisoformat(match[2]) - timedelta(days=1)
        return [s for s, _ in public_results(self.requests, match[1], cutoff)]
