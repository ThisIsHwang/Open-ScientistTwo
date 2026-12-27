"""Resolve the 107 Appendix A.1 sources by paper identity, never by topic similarity."""

from functools import lru_cache
import json
from pathlib import Path
import unicodedata
from urllib.parse import parse_qs, urlsplit

from ..research.policy import benchmark_titles
from ..store import digest


def title_key(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text).casefold() if c.isalnum())


def _link(url):
    parsed = urlsplit(url)
    query = parse_qs(parsed.query)
    if parsed.hostname == "openreview.net":
        if parsed.path == "/attachment" and query.get("name") == ["pdf"]:
            query.pop("name")
        elif parsed.path not in {"/pdf", "/forum"}:
            return url
        if set(query) <= {"id", "noteId", "referrer"} and len(query.get("id", [])) == 1:
            return "https://openreview.net/forum?id=" + query["id"][0]
    if query and all(k.startswith("utm_") for k in query):
        return parsed._replace(query="").geturl().rstrip("/")
    return url.rstrip("/")


@lru_cache(maxsize=1)
def catalog():
    papers = json.loads(Path(__file__).with_name("appendix.json").read_text(encoding="utf-8"))
    expected = benchmark_titles()
    if len(papers) != 107 or {p["benchmark_id"] for p in papers} != set(expected):
        raise ValueError("Incomplete Appendix A.1 catalog")
    links = {}
    for paper in papers:
        if digest(title_key(paper["title"]).encode()) != expected[paper["benchmark_id"]]:
            raise ValueError("Appendix title does not match the report")
        for field in ("abstract", "pdf", "openreview", "event"):
            key = _link(paper[field])
            if key in links:
                raise ValueError("Ambiguous paper URL")
            links[key] = paper
    return papers, links


def publication(url):
    return catalog()[1].get(_link(url))


def matches(paper, text):
    # Short titles such as Deep Flow Networks can occur inside unrelated abstracts.
    # Only recognize a leading title, allowing a small conference header.
    return any(
        0 <= text.find(title_key(t)) <= 240
        for t in [paper["title"], *paper.get("title_variants", [])]
    )


def identify(url, pages):
    """Check a catalog URL against the downloaded text, also recognize alternate PDFs."""
    heading = title_key(" ".join(pages[:2])[:3000])
    if paper := publication(url):
        if not matches(paper, heading):
            raise ValueError("The PDF title does not match the requested Appendix A.1 paper")
        return paper
    found = [p for p in catalog()[0] if matches(p, heading)]
    return found[0] if len(found) == 1 else None
