"""Dated OpenAlex and Semantic Scholar abstracts, then bounded public fallback."""

from datetime import date, timedelta
from itertools import zip_longest
import json
import re
from urllib.parse import urlencode

from ..literature import SourceRecord, _normalize_arxiv, _normalize_doi, _passages
from ..index_transport import OPENALEX, SEMANTIC_SCHOLAR
from .public import public_results
from .search import _terms, normalize


def _abstract(index):
    """OpenAlex indexes positions rather than returning contiguous strings."""
    if not isinstance(index, dict):
        return ""
    words = {}
    for word, positions in index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            return ""
        for position in positions:
            if type(position) is not int or position < 0 or position in words:
                return ""
            words[position] = word
    return " ".join(words[i] for i in sorted(words))


def _publication(row, lower, cutoff):
    day = row.get("publication_date") or row.get("publicationDate")
    if day:
        start = end = date.fromisoformat(day)
        value, precision = start.isoformat(), "day"
    else:
        year = row.get("year") or row.get("publication_year")
        if type(year) is not int or not 1000 <= year <= 9999:
            return None
        start, end = date(year, 1, 1), date(year, 12, 31)
        value, precision = str(year), "year"
    return None if end > cutoff or (lower and start < lower) else (value, precision)


def _record(client, receipt, provider, row, lower, cutoff):
    when = _publication(row, lower, cutoff)
    title = row.get("title")
    if not when or not isinstance(title, str) or not normalize(title) or row.get("is_retracted"):
        return None
    if provider == "openalex":
        abstract = _abstract(row.get("abstract_inverted_index"))
        doi = _normalize_doi(row.get("doi"))
        arxiv = None
        authors = [
            (a.get("author") or {}).get("display_name") for a in row.get("authorships") or []
        ]
        venue = ((row.get("primary_location") or {}).get("source") or {}).get("display_name")
        label = "OpenAlex"
    else:
        abstract = row.get("abstract")
        ids = row.get("externalIds") or {}
        doi = _normalize_doi(ids.get("DOI"))
        arxiv = _normalize_arxiv(ids.get("ArXiv"))
        authors = [a.get("name") for a in row.get("authors") or []]
        venue, label = row.get("venue"), "Semantic Scholar"
    if not isinstance(abstract, str) or not abstract.strip():
        return None
    if doi and doi.startswith("10.48550/arxiv."):
        arxiv = arxiv or _normalize_arxiv(doi.split("arxiv.", 1)[1])
    if arxiv:
        arxiv = re.sub(r"v\d+$", "", arxiv)
        identifier, link = "arxiv:" + arxiv, "https://arxiv.org/abs/" + arxiv
    elif doi:
        identifier, link = "doi:" + doi, "https://doi.org/" + doi
    else:
        return None
    published, precision = when
    abstract = " ".join(abstract.split())
    source = SourceRecord(
        id=identifier,
        title=title.strip(),
        authors=[a for a in authors if isinstance(a, str) and a],
        year=int(published[:4]),
        doi=doi,
        arxiv_id=arxiv,
        url=link,
        provider=provider,
        scholarly=True,
        retrieved_at=receipt["retrieved_at"],
        metadata_status="verified",
        content_status="abstract",
        passages=_passages(abstract, "abstract", client.config),
        content_ref=receipt["body_ref"],
        content_sha256=receipt["sha256"],
        provenance=[dict(receipt)],
        limitations=[
            f"{label} indexes current metadata. Publication dates do not date abstract revisions."
        ],
    )
    return source, {
        "id": identifier,
        "url": link,
        "title": source.title,
        "authors": source.authors,
        "venue": venue if isinstance(venue, str) and venue else label,
        "published": published,
        "precision": precision,
        "scope": label + " abstract",
        "text": abstract[:4000],
    }


def _read(client, provider, url, lower, cutoff):
    receipt = client.get(url)
    if receipt["status"] == "unknown_completion":
        raise ValueError("Uncommitted literature request")
    if receipt["status"] != "retrieved":
        return []
    try:
        raw = json.loads(client.store.read(receipt["body_ref"]))
        items = raw["results" if provider == "openalex" else "data"]
        if not isinstance(items, list):
            raise ValueError("Expected an array of papers")
    except (ValueError, KeyError, TypeError):
        receipt["parse_status"] = "invalid_index_response"
        return []
    rows = []
    for item in items[: client.config.max_results_per_provider]:
        if not isinstance(item, dict):
            continue
        try:
            pair = _record(client, receipt, provider, item, lower, cutoff)
        except (ValueError, TypeError, AttributeError):
            continue
        if pair:
            rows.append(pair)
    return rows


def index_results(client, query, cutoff, lower=None, page=1):
    words = _terms(query)
    size = client.config.max_results_per_provider
    filters = ["has_abstract:true", "is_retracted:false", f"to_publication_date:{cutoff}"]
    if lower:
        filters.append(f"from_publication_date:{lower}")
    # OpenAlex intersects search terms. Preserve the full topical query for S2 ranking.
    terms = [w for w in words.split() if w.lower() not in {"of", "in", "for", "and", "the", "a"}]
    oa = (
        OPENALEX
        + "?"
        + urlencode(
            {
                "search": " ".join(terms[:6]) or words,
                "filter": ",".join(filters),
                "page": page,
                "per_page": size,
                "select": "id,title,doi,authorships,publication_date,publication_year,primary_location,abstract_inverted_index,is_retracted",
            }
        )
    )
    s2 = (
        SEMANTIC_SCHOLAR
        + "?"
        + urlencode(
            {
                "query": words,
                "year": f"{lower.year if lower else ''}-{cutoff.year}",
                "offset": (page - 1) * size,
                "limit": size,
                "fields": "title,authors,venue,externalIds,year,publicationDate,abstract",
            }
        )
    )
    first = _read(client, "openalex", oa, lower, cutoff)
    second = _read(client, "semantic_scholar", s2, lower, cutoff)
    # Preserve each ranking without letting duplicates exhaust the source budget.
    results, ids, titles = [], set(), set()
    for group in zip_longest(first, second):
        for pair in group:
            if not pair:
                continue
            source, _ = pair
            title = normalize(source.title)
            if title not in titles and source.id not in ids:
                titles.add(title)
                ids.add(source.id)
                results.append(pair)
    return results


class IndexedLiteratureProvider:
    def __init__(self, requests):
        self.requests = requests

    def search(self, query):
        match = re.fullmatch(r"(.+) before:(\d{4}-\d{2}-\d{2})", query)
        if not match:
            raise ValueError("Indexed search needs a frozen publication cutoff")
        cutoff = date.fromisoformat(match[2]) - timedelta(days=1)
        pairs = index_results(self.requests, match[1], cutoff)
        target = min(self.requests.config.max_sources, self.requests.config.minimum_references)
        if len(pairs) < target:
            seen = {normalize(s.title) for s, _ in pairs}
            for source, entry in public_results(self.requests, match[1], cutoff):
                if normalize(source.title) not in seen:
                    pairs.append((source, entry))
        return [source for source, _ in pairs]
