"""Dated OpenAlex and Semantic Scholar abstracts, then bounded public fallback."""

from datetime import date, timedelta
from itertools import zip_longest
import json
import re
from urllib.parse import urlencode

from ..literature import SourceRecord, _normalize_arxiv, _normalize_doi, _passages
from ..index_transport import OPENALEX, SEMANTIC_SCHOLAR
from .public import public_results
from .search import _review_source, _terms, normalize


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


def _read(client, provider, url, lower, cutoff, *, writer=False, limit=None):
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
    for item in items[: limit or client.config.max_results_per_provider]:
        if not isinstance(item, dict):
            continue
        try:
            pair = _record(client, receipt, provider, item, lower, cutoff)
        except (ValueError, TypeError, AttributeError):
            continue
        if pair and writer and provider == "semantic_scholar":
            # Preserve paperId for cross-query deduplication when S2
            # supplies it, alongside normalized titles and external IDs.
            paper_id = item.get("paperId")
            if isinstance(paper_id, str) and paper_id.strip():
                pair[0].aliases.append("s2:" + paper_id)
        if pair:
            rows.append(pair)
    return rows


def _title_score(candidate, match):
    """TheFuzz ratio (normalized insertion/deletion similarity) plus year bonus.

    The pinned writer's utils/scholar_utils.py ranks the first three S2
    matches by this score. Compute LCS with a bit for each character position
    to avoid a quadratic matrix or requiring the upstream SDK dependencies.
    """
    left, right = candidate.title.lower(), match.title.lower()
    positions = {}
    for index, char in enumerate(left):
        positions[char] = positions.get(char, 0) | (1 << index)
    row = 0
    for char in right:
        x = positions.get(char, 0) | row
        row = x & ~(x - ((row << 1) | 1))
    ratio = round(200 * row.bit_count() / (len(left) + len(right)))
    return ratio + (10 if candidate.year and candidate.year == match.year else 0)


_WRITER_FIELDS = "title,authors,venue,externalIds,year,publicationDate,abstract,citationCount,journal"


def _writer_results(client, openalex, semantic_scholar, cutoff):
    """Prefer already verified S2 results, enriching only missing candidates.

    One ranked result page per index. The upstream discovery prompt requests
    10–15 exploration candidates or one targeted match. No need for one extra
    HTTP call per S2 hit. All lookups use the same bounded, cached client.
    """
    results, seen = [], set()
    target = client.config.max_sources

    def add(pair):
        source = pair[0]
        identities = {source.id, *source.aliases, "title:" + normalize(source.title)}
        if source.doi:
            identities.add("doi:" + source.doi)
        if not identities & seen:
            seen.update(identities)
            results.append(pair)

    for pair in semantic_scholar:
        add(pair)
        if len(results) >= target:
            return results
    for candidate, _ in openalex:
        if len(results) >= min(10, target):
            break
        if candidate.id in seen or "title:" + normalize(candidate.title) in seen:
            continue
        # Query only an already public indexed title. Never send the private
        # outline, research context or unreleased manuscript to an index.
        if len(candidate.title) > 4000:
            continue
        url = SEMANTIC_SCHOLAR + "?" + urlencode(
            {"query": candidate.title, "limit": 3, "fields": _WRITER_FIELDS}
        )
        if client.remaining:
            client.remaining()
        matches = _read(client, "semantic_scholar", url, None, cutoff, writer=True, limit=3)
        if matches:
            score, best = max(
                ((_title_score(candidate, pair[0]), pair) for pair in matches),
                key=lambda item: item[0],
            )
            if score > 70:
                add(best)
    return results


def openalex_url(query, cutoff, size, lower=None, page=1):
    words = _terms(query)
    filters = ["has_abstract:true", "is_retracted:false", f"to_publication_date:{cutoff}"]
    if lower:
        filters.append(f"from_publication_date:{lower}")
    # OpenAlex intersects search terms. Preserve the full topical query for S2 ranking.
    terms = [w for w in words.split() if w.lower() not in {"of", "in", "for", "and", "the", "a"}]
    return (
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


def index_results(client, query, cutoff, lower=None, page=1, *, writer=False, review_venues=None):
    words = _terms(query)
    size = client.config.max_results_per_provider
    oa = openalex_url(query, cutoff, size, lower, page)
    s2 = (
        SEMANTIC_SCHOLAR
        + "?"
        + urlencode(
            {
                "query": words,
                "year": f"{lower.year if lower else ''}-{cutoff.year}",
                "offset": (page - 1) * size,
                "limit": size,
                "fields": _WRITER_FIELDS if writer else "title,authors,venue,externalIds,year,publicationDate,abstract",
            }
        )
    )
    first = _read(client, "openalex", oa, lower, cutoff)
    second = _read(client, "semantic_scholar", s2, lower, cutoff, writer=writer)
    if writer:
        return _writer_results(client, first, second, cutoff)
    # Preserve each ranking without letting duplicates exhaust the source budget.
    results, ids, titles = [], set(), set()
    for group in zip_longest(first, second):
        for pair in group:
            if not pair:
                continue
            source, entry = pair
            # A journal hit can precede an eligible arXiv copy with the same
            # title in the other index. Filter before deduplication for G.2/3/7.
            if review_venues is not None and not _review_source(entry, review_venues):
                continue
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
        # Keep the discovery operation in the frozen bundle query so an
        # offline audit can replay it without the original writer process.
        writer = re.fullmatch(r"paperorchestra:(exploration|targeted) (.+)", match[1])
        if writer:
            expected = 1 if writer[1] == "targeted" else 15
            if self.requests.config.max_sources != expected:
                raise ValueError("PaperOrchestra query differs from its frozen result count")
            return [s for s, _ in index_results(self.requests, writer[2], cutoff, writer=True)]
        pairs = index_results(self.requests, match[1], cutoff)
        target = min(self.requests.config.max_sources, self.requests.config.minimum_references)
        if len(pairs) < target:
            seen = {normalize(s.title) for s, _ in pairs}
            for source, entry in public_results(self.requests, match[1], cutoff):
                if normalize(source.title) not in seen:
                    pairs.append((source, entry))
        return [source for source, _ in pairs]
