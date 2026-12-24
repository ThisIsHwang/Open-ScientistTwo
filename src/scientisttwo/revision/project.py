"""Freeze user-selected, shareable materials and a self-contained TeX project."""
from pathlib import Path
import re

from pydantic import Field

from ..backends import strict_json_loads
from ..models import Record
from ..research.scholarpeer.evaluation import Submission
from ..store import IntegrityError, file_digest


class Project(Record):
    title: str = Field(min_length=1)
    cutoff_date: str
    review_guidelines: str | None = None
    author_guidelines: str = Field(min_length=1, max_length=12000)
    abstract_start: str = r"\begin{abstract}"
    abstract_end: str = r"\end{abstract}"
    pages: int | None = Field(default=None, ge=1, le=200)
    model: str = Field(default="gpt-6.3-astra", pattern=r"^[a-zA-Z0-9._-]+$")
    python_image: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    tex_image: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    docker_context: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9._-]+$")
    campaign_seconds: int = Field(ge=60, le=604800)
    max_calls: int = Field(ge=21, le=2000)
    max_experiments: int = Field(ge=1, le=300)
    token_stop_threshold: int = Field(ge=1, le=60_000_000)
    # Ledger.experiment takes the minimum with the live remaining budget.
    # Materialize a numeric value for prompts, frozen identities and replay.
    experiment_seconds: int = Field(default_factory=lambda data: data.get("campaign_seconds", 0),
                                    ge=5, le=604800)
    model_seconds: int = Field(default=1800, ge=30, le=7200)
    free_index_only: bool = True

    def job(self, tex):
        first, last = self.abstract_start, self.abstract_end
        if not first or not last or tex.count(first) != 1 or last not in tex.split(first)[1]:
            raise ValueError("Supply unambiguous abstract delimiters")
        abstract = tex.split(first, 1)[1].split(last, 1)[0].strip().replace(r"\%", "%")
        if not abstract or not all(v in tex for v in (r"\begin{document}", r"\end{document}")):
            raise ValueError("A complete manuscript with abstract is required")
        return Submission(task="review", title=self.title, paper_text=tex, abstract=abstract,
                          search_provider="openalex_s2", cutoff_date=self.cutoff_date,
                          review_guidelines=self.review_guidelines)


def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected regular project directory")
    files = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        if path.is_symlink() or path.name.startswith(".") or path.suffix.lower() in (
                ".pem", ".env", ".key", ".p12", ".pfx"):
            raise ValueError("Remove links, hidden files and credentials from the project")
        if not path.is_dir():
            if not path.is_file():
                raise ValueError("Unexpected project entry")
            files[key] = file_digest(path)
    if not files:
        raise ValueError("Empty project directory")
    return files


def public_text(text):
    if re.search(r"(?i)(?:s2k-|sk-proj-|bearer\s+)[a-z0-9_-]{16,}|[?&]api_key=\S+", text):
        raise ValueError("Possible credential in shareable material")
    return text


class _HistoricalProject(Project):
    """Read existing call-and-time-only and larger explicitly bound archives."""
    token_stop_threshold: int | None = Field(ge=1, le=100_000_000)


class Inputs:
    def __init__(self, manifest: Path, *, historical=False, campaign: Path | None = None):
        schema = _HistoricalProject if historical else Project
        values = strict_json_loads(manifest.read_text())
        self.config = schema.model_validate(values)
        # Pre-upgrade ledgers materialized the old implicit limit. Restore
        # only that default, never import arbitrary limits from a database.
        if (campaign is not None and "experiment_seconds" not in values
                and not campaign.is_symlink() and (campaign / "campaign.sqlite").is_file()):
            from ..integrations.paperorchestra.cli import readonly_campaign
            with readonly_campaign(campaign) as previous:
                ref = previous.get("revision/input")
                if ref and previous.json(ref)["project"]["config"].get("experiment_seconds") == 900:
                    self.config = schema.model_validate(dict(values, experiment_seconds=900))
        self.root = manifest.resolve().parent
        self.paper = self.root / "paper"
        self.data = self.root / "materials"
        self.assets = inventory(self.paper)
        self.files = inventory(self.data)
        self.tex = public_text((self.paper / "manuscript.tex").read_text())
        self.config.job(self.tex)
        self.identity = dict(config=self.config.model_dump(), paper=self.assets, materials=self.files)
        if (self.root / "fonts").exists():
            self.identity["fonts"] = inventory(self.root / "fonts")
        self.catalog = [p for p in self.files if p.endswith((".md", ".py", ".txt", ".csv", ".json", ".R"))]
        if sum(map(len, self.files)) > 160000:
            raise ValueError("Provide a smaller curated materials directory")

    def check(self):
        fonts = self.root / "fonts"
        if (inventory(fonts) if fonts.exists() else None) != self.identity.get("fonts"):
            raise IntegrityError("Font inputs changed during execution")
        if inventory(self.paper) != self.assets or inventory(self.data) != self.files:
            raise IntegrityError("Project inputs changed during execution")

    def excerpts(self, names, limit=120000):
        # Exact catalogue membership prevents a model-selected path escaping the project.
        result = {}
        for name in names:
            if name not in self.catalog or name in result or limit <= 0:
                continue
            with (self.data / name).open(encoding="utf-8", errors="replace") as f:
                text = public_text(f.read(min(limit, 34000)))
                result[name] = text
                limit -= len(text)
        return result
