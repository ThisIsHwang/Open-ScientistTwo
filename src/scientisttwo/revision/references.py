"""Resolve active bibliography keys against independently cached scholarly records."""
from datetime import date, timedelta
import re

from ..integrations.paperorchestra.citations import citation_keys, without_comments
from ..live.output_contracts import AgentOutputError
from ..research.literature import LiteratureConfig, retrieve_literature
from ..research.live_pilot_cli import locked_store
from ..research.paper import PAPER_PROMPTS, ReferenceFinding, finding_cleared
from ..research.scholarpeer.search import _terms, normalize
from ..store import IntegrityError
from .ledger import guarded_transport
from .project import public_text

_ITEM = re.compile(r"\\bibitem\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}")
_ENTRY = re.compile(r"(?im)^\s*@\w+\s*[{(]\s*([^,\s]+)\s*,")


def _entries(text, pattern):
    found = list(pattern.finditer(text))
    for i, match in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        yield match[1].strip(), text[match.start():end].strip()


def _title(item):
    if item.startswith("@"):
        match = re.search(r'(?is)\btitle\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|"[^"]*")', item)
        title = match[1][1:-1] if match else ""
    else:
        parts = item.split(r"\newblock")
        title = parts[1] if len(parts) > 1 else ""
        title = re.sub(r"\\href\s*\{[^{}]*\}\s*", "", title)
    return " ".join(re.sub(r"\\[A-Za-z]+|[{}]", "", title.replace("~", " ")).split()).rstrip(".")


def bibliography(inputs, tex, *, overlay=None):
    text = without_comments(tex)
    entries = {}
    for group in re.findall(r"\\bibliography\s*\{([^{}]+)\}", text):
        for name in group.split(","):
            path = name.strip().removesuffix(".bib") + ".bib"
            if path in inputs.assets:
                body = overlay[path] if overlay and path in overlay else public_text((inputs.paper / path).read_text())
                for key, item in _entries(body, _ENTRY):
                    entries.setdefault(key, []).append(item)
    for block in re.findall(r"\\begin\{thebibliography\}(.*?)\\end\{thebibliography\}", text, re.S):
        for key, item in _entries(block, _ITEM):
            entries.setdefault(key, []).append(item)
    return {k: entries.get(k, []) for k in sorted(citation_keys(tex, entries))}


def _title_query(title):
    """Keep valid cache keys. Only derive alternate terms from safe public titles."""
    if not normalize(title) or len(title) > 1000:
        return None
    try:
        _terms(title)
        return title
    except ValueError:
        # Never turn a rejected address, path, URL or opaque identifier into public terms.
        if (any(ch in title for ch in ("/", "@", "\\", "\n", "\r"))
                or re.search(r"(?i)\b(?:mailto|file|data|https?|ftp|before|after|site):", title)):
            return None
    words = re.findall(r"[\w-]+", title)
    if any(len(word) > 60 for word in words):
        return None
    query = " ".join(words[:22])
    while len(query) > 240:
        query = query.rsplit(" ", 1)[0]
    return _terms(query) if query else None


def lookup(ledger, cache, title):
    query = _title_query(title)
    if not query:
        return None
    cutoff = date.fromisoformat(ledger.config.cutoff_date) + timedelta(days=1)
    offline = ledger.replay or getattr(getattr(ledger, "backend", None), "cached_literature_only", False)
    bundle = retrieve_literature(
        cache, LiteratureConfig(providers=["openalex_s2"], max_requests=400, max_sources=10,
                                max_results_per_provider=5, retrieve_arxiv_html=False),
        f"{query} before:{cutoff}", [], allow_network=True, replay_only=offline,
        remaining=None if offline else ledger.budget.remaining,
        transport=guarded_transport if ledger.config.free_index_only else None)
    for row in bundle["sources"]:
        if (row["metadata_status"] == "verified" and row["scholarly"] and (row["doi"] or row["arxiv_id"])
                and normalize(row["title"]) == normalize(title)):
            return dict(search=bundle["provenance"]["operation_key"], **{
                k: row[k] for k in ("title", "authors", "year", "doi", "arxiv_id", "url", "content_sha256")},
                abstract=[p["text"] for p in row["passages"]][:1])
    return None


def references(ledger, inputs, folder, key, tex, *, authorities=None, overlay=None):
    items = bibliography(inputs, tex, overlay=overlay)
    if not items:
        return dict(status="unverified", missing=[], verified={}, review=None)
    path = folder / "search"
    if path.is_symlink() or (path / "campaign.sqlite").is_symlink():
        raise IntegrityError("Invalid citation cache")
    # A sealed parent's exact bibliography can provide index observations offline.
    # The reviewer still checks the complete new manuscript. Never reuse the verdict.
    snapshot = getattr(ledger, "reference_snapshot", None)
    if snapshot and snapshot["items"] == items and snapshot["authorities"] == (authorities or {}):
        verified = snapshot["verified"]
    else:
        verified = _lookup_all(ledger, path, items, authorities)

    return _judge(ledger, key, tex, items, verified, authorities)


def _lookup_all(ledger, path, items, authorities):
    if ledger.replay and not (path / "campaign.sqlite").is_file():
        raise IntegrityError("Invalid citation cache")
    verified = {}
    with locked_store(path) as cache:
        if cache.verify():
            raise IntegrityError("Damaged citation cache")
        for name, entries in items.items():
            title = _title(entries[0]) if len(entries) == 1 else ""
            if normalize(title) and len(title) <= 1000:
                hit = lookup(ledger, cache, title)
                if hit:
                    verified[name] = hit

    if authorities:
        from .authority import resolve
        for name, identifier in sorted(authorities.items()):
            if len(items.get(name, [])) != 1:
                raise ValueError("Expected a unique active authority key")
            entry = items[name][0]
            record = resolve(ledger, identifier, _title(entry), entry)
            if record:
                verified[name] = dict(cited_version=record, index_record=verified.get(name))

    return verified


def _judge(ledger, key, tex, items, verified, authorities):
    def validate(review):
        if sorted(review.checked_keys) != list(items):
            raise AgentOutputError("Inspect every active key once")

    missing = sorted(items.keys() - verified.keys())
    review = ledger.ask(key + "/references", "paper_references", dict(
        instruction=PAPER_PROMPTS["paper_references"] + (
            " For conflicting bylines prefer a verified cited version over index metadata. "
            "An artifact repository is not a paper. Check its owner and version." if authorities else ""), manuscript=tex, bibliography=items,
        cited_keys=list(items), verified=verified, unresolved=missing), ReferenceFinding,
        validator=validate).model_dump()
    status = "unverified" if missing else "pass" if finding_cleared(review) else "fail"
    return dict(status=status, missing=missing, verified=verified, review=review)
