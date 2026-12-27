"""Resolve an article to public full text using the same transport as public data."""

import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urldefrag

from ..live import public_data
from ..store import digest
from .appendix import identify, publication


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).replace("\x00", "").split())


def safe_url(url):
    if not url.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("Use an encoded public HTTPS URL")
    url = urldefrag(url).url
    public_data.public_url(url)
    if len(url) > 2048:
        raise ValueError("Paper URL is too long")
    return url


def paper_link(url):
    url = safe_url(url)
    if original := publication(url):
        return original["pdf"]
    parts = urlsplit(url)
    if parts.hostname in {"doi.org", "dx.doi.org"}:
        arxiv = re.fullmatch(r"/10\.48550/arxiv\.(.+)", parts.path, re.I)
        if arxiv:
            return paper_link("https://arxiv.org/abs/" + arxiv[1])
    if (
        parts.hostname == "github.com"
        and "/blob/" in parts.path
        and parts.path.lower().endswith(".pdf")
    ):
        return "https://raw.githubusercontent.com" + parts.path.replace("/blob/", "/", 1)
    if parts.hostname in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
        found = re.fullmatch(
            r"/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[\w.-]+/\d{7})(?:v\d+)?)(?:\.pdf)?/?",
            parts.path,
        )
        if not found:
            raise ValueError("Supply one arXiv abstract, HTML or PDF URL")
        return "https://arxiv.org/pdf/" + found[1]
    if parts.hostname == "aclanthology.org" and re.fullmatch(r"/[\w.-]+/?", parts.path):
        article = parts.path.rstrip("/")
        return parts._replace(path=article.removesuffix(".pdf") + ".pdf", query="").geturl()
    if parts.hostname == "openreview.net" and parts.path == "/forum":
        return parts._replace(path="/pdf").geturl()
    return url


class Landing(HTMLParser):
    def __init__(self):
        super().__init__()
        self.pdfs = []
        self.primary = set()
        self.links = []
        self.text = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"style", "script", "noscript"}:
            self.hidden += 1
        fields = dict(attrs)
        if tag == "meta" and (fields.get("name") or "").lower() == "citation_pdf_url":
            if fields.get("content"):
                self.primary.add(fields["content"])
        if tag in {"link", "a"} and (link := fields.get("href")):
            if fields.get("type") == "application/pdf" or link.split("?")[0].endswith(".pdf"):
                self.pdfs.append(link)
            if tag == "a":
                self.links.append(link)

    def handle_endtag(self, tag):
        if tag in {"style", "script", "noscript"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)


def links_in(text, more=()):
    urls = {}
    for link in [*more, *re.findall(r"""https://[^\s<>"'\\]+""", text)]:
        try:
            urls[safe_url(link.rstrip(".,;)]}"))] = None
        except (ValueError, UnicodeError):
            continue
        if len(urls) == 512:
            break
    return list(urls)


def extract_pdf(path):
    try:
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(Path(__file__).with_name("pdf_worker.py")),
                    str(path.resolve()),
                ],
                cwd=cwd,
                env={"LANG": "en_US.UTF-8"},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=60,
                check=True,
            )
        return json.loads(result.stdout)
    except (subprocess.SubprocessError, ValueError) as error:
        raise ValueError("Cannot read paper PDF within the extraction limits") from error


def read_paper(root, url, fetch):
    source = paper_link(url)
    data = fetch(source)
    if not data.startswith(b"%PDF-"):
        if len(data) > 8 * 1024**2:
            raise ValueError("Oversized article landing page")
        landing = Landing()
        landing.feed(data.decode("utf-8", errors="replace"))
        candidates = list(landing.primary or dict.fromkeys(landing.pdfs))
        if not candidates:
            raise ValueError("No public full text found. Use a direct HTTPS PDF link.")
        # Never choose an arbitrary cited paper or supplement on a multi-paper page.
        if len(candidates) > 1:
            raise ValueError("Ambiguous PDF links. Use the article's direct PDF link.")
        source = safe_url(urljoin(source, candidates[0]))
        data = fetch(source)
    if not data.startswith(b"%PDF-"):
        raise ValueError("Expected a public scientific PDF, not a login or download page")
    path = root / "paper.pdf"
    path.write_bytes(data)
    extracted = extract_pdf(path)
    pages = [normalize(page) for page in extracted["pages"]]
    text = "\n".join(pages)
    if len(text.strip()) < 300:
        raise ValueError("Insufficient extractable full text. Scanned documents require OCR.")
    original = identify(url, pages)
    return {
        **({"appendix": original} if original else {}),
        "url": safe_url(url),
        "pdf_url": source,
        "sha256": digest(data),
        "pages": pages,
        "links": links_in(text, extracted["links"]),
    }
