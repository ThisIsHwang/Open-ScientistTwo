"""Ranked literature from separate Google web and Scholar endpoints.

Keep the result order. Resolve arXiv records when available, and never treat
a search snippet as an independently verified publication or an abstract.
"""

from datetime import date, timedelta
import json
import re
from urllib.parse import urlencode, urlsplit

from ..literature import ArxivLiteratureProvider, SourceRecord, _normalize_arxiv, _passages
from ...store import digest
from .search import arxiv_entries, normalize, _terms, _proceedings

_CONFERENCE_NAMES = (
    r"\b(?:NeurIPS|NIPS|ICLR|ICML|CVPR|ICCV|ECCV|ACL|EMNLP|NAACL|AAAI|IJCAI|AISTATS|KDD|"
    r"SIGIR|ICRA|COLT|Neural Information Processing Systems|"
    r"International Conference on (?:Machine Learning|Learning Representations)|"
    r"Computer Vision and Pattern Recognition|Association for Computational Linguistics)\b"
)
VENUE = re.compile(_CONFERENCE_NAMES + r"|\b(?:PMLR|JMLR|TMLR|TPAMI)\b", re.I)
CONFERENCE = re.compile(
    _CONFERENCE_NAMES + r"|\b(?:(?:International|European) Conference on Computer Vision|"
    r"Empirical Methods in Natural Language Processing)\b",
    re.I,
)


def _arxiv_id(item):
    for field in ("link", "pdfUrl", "pdfLink"):
        link = item.get(field)
        if isinstance(link, str) and link.startswith(("https://arxiv.org/", "http://arxiv.org/")):
            identifier = _normalize_arxiv(re.split(r"[?#]", link)[0])
            if identifier:
                return re.sub(r"v\d+$", "", identifier)
    return None


def _snippet(item, receipt, config, lower, cutoff, *, venues_only, web=False):
    title, link, snippet = (item.get(k) for k in ("title", "link", "snippet"))
    if not all(isinstance(v, str) and v.strip() for v in (title, link, snippet)):
        return None
    if len(link) > 1024 or not link.startswith("https://"):
        return None
    try:
        parts = urlsplit(link)
        if not parts.hostname or parts.username or parts.password or parts.port not in (None, 443):
            return None
    except ValueError:
        return None
    info = item.get("publicationInfo", "")
    if isinstance(info, dict):
        info = info.get("summary", "")
    if not isinstance(info, str):
        info = ""
    proceedings = _proceedings(item, lower, cutoff)
    venue = VENUE.search(info)
    if venues_only and not (venue or proceedings):
        return None
    year = item.get("year")
    if not re.fullmatch(r"(?:19|20)\d{2}", str(year)):
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", info))
        year = (
            proceedings["published"][:4]
            if proceedings
            else next(iter(years))
            if len(years) == 1
            else None
        )
    if not year:
        return None
    year = int(year)
    if (
        not proceedings
        and (date(year, 12, 31) > cutoff or (lower and date(year, 1, 1) < lower))
        or (proceedings and int(proceedings["published"][:4]) != year)
    ):
        return None
    if proceedings:
        label = proceedings["venue"]
    else:
        label = venue[0] if venue else "Google Scholar result"
    scope = "Google Search snippet" if web else "Google Scholar snippet"
    content_type = "search_snippet"
    if web and item.get("is_abstract") and item.get("metadata_receipt"):
        scope, content_type = "proceedings abstract", "abstract"
    identifier = ("google:" if web else "scholar:") + digest(link.encode())[:24]
    content = item.get("metadata_receipt", receipt)
    source = SourceRecord(
        id=identifier,
        title=title[:600],
        year=year,
        url=link,
        provider="vertex_google"
        if "vertex_google" in config.providers
        else "google"
        if web
        else "google_scholar",
        scholarly=True,
        retrieved_at=receipt["retrieved_at"],
        metadata_status="unverified",
        content_status=content_type,
        passages=_passages(snippet, content_type, config),
        content_ref=content["body_ref"],
        content_sha256=content["sha256"],
        provenance=[dict(receipt)] + ([dict(content)] if content is not receipt else []),
        limitations=[f"{scope}. Verify the publication before citing."],
    )
    return source, {
        "id": identifier,
        "title": source.title,
        "url": link,
        "venue": label,
        "published": proceedings["published"] if proceedings else str(year),
        "precision": proceedings["precision"] if proceedings else "year",
        "publication_info": info[:750],
        "scope": scope,
        "text": snippet[:2000],
    }


def scholar_results(requests, query, cutoff, lower=None, page=1, *, venues_only=True):
    q = _terms(query)
    url = "https://google.serper.dev/scholar?" + urlencode({"q": q, "page": page})
    receipt = requests.get(url)
    if receipt["status"] != "retrieved":
        raise ValueError("Google Scholar retrieval unavailable: " + receipt["status"])
    raw = json.loads(requests.store.read(receipt["body_ref"]))
    if not isinstance(raw, dict):
        raise ValueError("Malformed Google Scholar response")
    options = raw.get("searchParameters", {})
    if not isinstance(options, dict) or options.get("type", "scholar") != "scholar":
        raise ValueError("Search provider did not return Google Scholar results")
    items = raw.get("organic", raw.get("scholar"))
    if not isinstance(items, list):
        raise ValueError("Malformed Google Scholar results")
    return ranked_results(requests, receipt, items, cutoff, lower, venues_only=venues_only)


def ranked_results(requests, receipt, items, cutoff, lower, *, venues_only, web=False):
    items = [
        item for item in items[: requests.config.max_results_per_provider] if isinstance(item, dict)
    ]
    ids = list(dict.fromkeys(i for item in items if (i := _arxiv_id(item))))
    by_id = {}
    if ids:
        rows = ArxivLiteratureProvider(requests)._query(
            "https://export.arxiv.org/api/query?"
            + urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
        )
        if not rows and (
            requests.receipts[-1]["status"] != "retrieved"
            or requests.receipts[-1].get("parse_status")
        ):
            raise ValueError("Google result arXiv lookup failed")
        if rows:
            dates = arxiv_entries(
                requests.store.read(rows[0].provenance[0]["body_ref"]), ids, lower, cutoff
            )
            for row in rows:
                ident = row.id.removeprefix("arxiv:")
                if ident in dates and dates[ident]["url"] == row.url and row.passages:
                    row.provenance.insert(0, dict(receipt))
                    by_id[ident] = (row, dates[ident])
    ranked, seen = [], set()
    for item in items:
        ident = _arxiv_id(item)
        pair = (
            by_id.get(ident)
            if ident
            else _snippet(
                item, receipt, requests.config, lower, cutoff, venues_only=venues_only, web=web
            )
        )
        if not pair:
            continue
        title = normalize(pair[0].title)
        if title and title not in seen:
            seen.add(title)
            ranked.append(pair)
    return ranked


class ScholarLiteratureProvider:
    def __init__(self, requests):
        self.requests = requests

    def search(self, query):
        match = re.fullmatch(r"(.+) before:(\d{4}-\d{2}-\d{2})", query)
        if not match:
            raise ValueError("Google Scholar needs a frozen publication cutoff")
        cutoff = date.fromisoformat(match[2]) - timedelta(days=1)
        results = {}
        for page in range(1, 4):
            for source, _ in scholar_results(
                self.requests, match[1], cutoff, page=page, venues_only=False
            ):
                results.setdefault(normalize(source.title), source)
            if len(results) >= self.requests.config.max_sources:
                break
        return list(results.values())
