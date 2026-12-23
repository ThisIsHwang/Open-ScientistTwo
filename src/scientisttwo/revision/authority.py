"""Optional version-specific lookups for explicitly selected public bibliography IDs."""
from html import unescape
import json
import re
from urllib.request import ProxyHandler, build_opener

from ..research.scholarpeer.search import normalize
from ..store import IntegrityError, digest
from .ledger import NoRedirect
from .project import public_text


def endpoint(identifier):
    # No free-form destinations, queries, redirects, manuscript text or API credentials.
    if re.fullmatch(r"https://arxiv\.org/abs/\d{4}\.\d{4,5}(v\d+)?", identifier):
        return identifier
    if re.fullmatch(r"https://aclanthology\.org/\d{4}\.[a-zA-Z0-9-]+\.\d+/", identifier):
        return identifier[:-1] + ".bib"
    if re.fullmatch(r"https://huggingface\.co/[\w-]+/[\w-]+", identifier, re.ASCII):
        return identifier.replace(".co/", ".co/api/models/")
    if re.fullmatch(r"10\.\d{4,9}/[A-Za-z0-9._()-]{1,150}", identifier):
        return "https://api.crossref.org/works/" + identifier
    raise ValueError("Unsupported public bibliography identifier")


def parse(identifier, title, raw):
    from .references import _title

    url = endpoint(identifier)
    body = public_text(raw.decode())
    if url.startswith("https://arxiv.org/"):
        def tags(name):
            return [unescape(t) for t in re.findall(
                rf'<meta\s+name="citation_{name}"\s+content="([^"]+)"', body)]
        found, authors = tags("title")[0], tags("author")
    elif url.startswith("https://aclanthology.org/"):
        found = _title(body)
        authors = re.search(r'(?is)\bauthor\s*=\s*"([^"]+)"', body)[1].split(" and")
        authors = [" ".join(a.split()) for a in authors]
    elif url.startswith("https://api.crossref.org/"):
        row = json.loads(body)["message"]
        if row["DOI"].lower() != identifier.lower():
            return None
        found = row["title"][0]
        authors = [(a.get("given", "") + " " + a["family"]).strip() for a in row["author"]]
    else:
        row = json.loads(body)
        repo = row["id"]
        if (row["private"] or not identifier.endswith("/" + repo)
                or normalize(repo.split("/")[-1]) not in normalize(title)):
            return None
        return dict(url=identifier, repository=repo, created=row["createdAt"], version=row["sha"],
                    notice="Repository identity only. Check attribution, dates and claims separately.")
    if not authors or normalize(found) != normalize(title):
        return None
    return dict(title=found, authors=authors, url=url)


def receipt_for(ledger, url):
    key = "revision/authority/" + digest(url.encode())
    store = ledger.store
    ref = store.get(key)
    if not ref:
        if ledger.replay or getattr(getattr(ledger, "backend", None), "cached_literature_only", False):
            raise IntegrityError("Missing authority receipt")
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(
                    url, timeout=min(20, ledger.budget.remaining())) as response:
                raw = response.read(1_000_001)
            if len(raw) > 1_000_000:
                raise ValueError("Public record too large")
            ref = store.put_json(dict(url=url, record=store.put(raw, "data")))
        except (OSError, ValueError):
            ref = store.put_json(dict(url=url, record=None))
        store.set(key, ref)
    receipt = store.json(ref)
    if receipt["url"] != url:
        raise IntegrityError("Authority receipt changed")
    return ref, receipt["record"]


def resolve(ledger, identifier, title, item):
    prefix = r"(?:https://doi\.org/)?" if identifier.startswith("10.") else ""
    if not re.search(r'[{"]\s*' + prefix + re.escape(identifier) + r'\s*[}"]', item):
        raise ValueError("Requested identifier is absent from the active bibliography entry")
    url = endpoint(identifier)
    ref, raw = receipt_for(ledger, url)
    if not raw:
        return None
    try:
        record = parse(identifier, title, ledger.store.read(raw))
        if record and "repository" in record:
            history, payload = receipt_for(ledger, url + "/commits/main")
            if payload:
                commits = json.loads(ledger.store.read(payload))
                first = min(commits, key=lambda c: c["date"])
                record.update(earliest_returned_commit=first["id"], committed=first["date"],
                              history_receipt=history)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    return dict(**record, receipt=ref) if record else None
