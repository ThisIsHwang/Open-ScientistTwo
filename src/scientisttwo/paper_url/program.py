"""Original-protocol tasks whose observations cannot be represented by CSV scoring."""

from pathlib import Path
import tempfile
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field

from ..artifacts import ArtifactSpec
from ..benchmarks.files import file_hash, tree_manifest
from ..live.benchmark_grid import BenchmarkCell
from ..live.evaluation import normalize_scores
from ..live.models import Candidate, DevelopmentSpec, MetricSpec, SourceFile
from ..models import Record
from ..store import canonical, digest
from .isolation import isolated
from .protocol import Publication, Quote, finish_grid
from .source import normalize


class Experiment(Record):
    dataset: str = Field(min_length=1, max_length=256)
    split: str = Field(min_length=1, max_length=256)
    count: int = Field(gt=0, le=10_000_000)
    weight: float = Field(default=1, gt=0)
    assets: list[str] = Field(default_factory=list, max_length=128)
    # A paper-defined simulation may need no external files.
    generator_evidence: Quote | None = None


class Measurement(Record):
    name: str = Field(min_length=1, max_length=120)
    direction: Literal["maximize", "minimize"]
    definition: str = Field(min_length=10, max_length=3000)


class ResultSource(Record):
    """An exact value from the authors' published results for a cited figure."""

    source: str = Field(pattern=r"^s[0-9]+$")
    excerpt: str = Field(min_length=12, max_length=2000)

    def passage(self, paper, inventory):
        entry = inventory.catalog.get(self.source, {}) if inventory else {}
        if not entry.get("text") or entry["request"]["kind"] != "documentation":
            raise ValueError("The published result needs inspected author documentation")
        url = entry["url"]
        parsed = urlsplit(url)
        # Accept the paper's direct link, or a commit-pinned artifact in a repository
        # the paper links. A similarly named repository cannot set the target.
        allowed = url in paper["links"]
        if parsed.hostname == "raw.githubusercontent.com":
            parts = parsed.path.strip("/").split("/")
            if len(parts) >= 4:
                project = "https://github.com/" + "/".join(parts[:2])
                linked = any(
                    link.rstrip("/") == project or link.startswith(project + "/")
                    for link in paper["links"]
                )
                pinned = any(
                    record.get("commit") == parts[2]
                    and record["request"]["url"].rstrip("/") == project
                    and "/".join(parts[3:]) in record["paths"]
                    for record in inventory.catalog.values()
                )
                allowed = allowed or (linked and pinned)
        row = normalize(self.excerpt)
        if not allowed or len(row) < 12 or row not in entry["text"]:
            raise ValueError(
                "Cite an exact result directly linked by the paper or its pinned repository"
            )
        return row, entry["text"]


class Program(Publication):
    result_source: ResultSource | None = None
    measurements: list[Measurement] = Field(min_length=1, max_length=20)
    cells: list[Experiment] = Field(min_length=1, max_length=128)
    contract: str = Field(min_length=50, max_length=12000)
    binary: bool = False
    # Only the offline worker evaluates this source. The candidate never receives it.
    protocol_python: str = Field(min_length=100, max_length=180000)
    baseline_python: str = Field(min_length=80, max_length=240000)

    def result_passage(self, paper, inventory):
        passage = super().result_passage(paper, inventory)
        if self.result_source:
            return self.result_source.passage(paper, inventory)
        return passage

    def validate_source(self, paper, inventory=None):
        value = super().validate_source(paper, inventory)
        metrics = {m.name for m in self.measurements}
        if len(metrics) != len(self.measurements) or self.metric not in metrics:
            raise ValueError("Declare every metric exactly once, including the primary metric")
        if len(self.cells) == 1 and self.cells[0].count < 2:
            raise ValueError("Need at least two original cases or cells for screening")
        for cell in self.cells:
            if len(set(cell.assets)) != len(cell.assets):
                raise ValueError("Duplicate source asset")
            if not cell.assets and not cell.generator_evidence:
                raise ValueError("Missing original assets or a cited, paper-defined generator")
            if cell.generator_evidence:
                cell.generator_evidence.find(paper["pages"])
        return value

    def development(self, paper):
        specs = {m.name: MetricSpec(direction=m.direction) for m in self.measurements}
        return DevelopmentSpec(
            adapter="paper_program",
            metric=self.metric,
            direction=specs[self.metric].direction,
            metric_specs=specs,
            seeds=self.seeds,
            epsilon=0,
            prediction_columns=["id", "value"],
            target="value",
            text_column="",
            settings={
                "family": paper.get("appendix", {}).get("family", "original_protocol"),
                "contract": self.contract,
                "binary": self.binary,
                "definitions": {m.name: m.definition for m in self.measurements},
                "counts": {f"cell-{i}": c.count for i, c in enumerate(self.cells, 1)},
                "protocol_sha256": digest(self.protocol_python.encode()),
                "baseline_sha256": digest(self.baseline_python.encode()),
            },
        )


def scaffold_for(design):
    return Candidate(
        files=[SourceFile(path="train.py", content=design.baseline_python)],
        command=["python", "train.py"],
        description="Source-based implementation for reconstruction",
    )


def _hashes(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Protocol did not materialize a regular input directory")
    for path in directory.rglob("*"):
        if (
            path.is_symlink()
            or path.name.startswith(".")
            or (not path.is_dir() and (not path.is_file() or path.stat().st_nlink != 1))
        ):
            raise ValueError("Program inputs must be separate, visible regular files")
    manifest = tree_manifest(directory)
    if not manifest or not any(f["size"] for f in manifest.values()):
        raise ValueError("Empty input or reference tree")
    return {k: v["sha256"] for k, v in manifest.items()}


def _build(root, key, cell, design, inventory, profile, remaining):
    folder = root / key
    public, answers = folder / "public", folder / "answers"
    public.mkdir(parents=True)
    answers.mkdir()
    # Only these empty output directories are writable by the unprivileged builder.
    for path in (public, answers):
        path.chmod(0o777)
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        scratch = Path(scratch)
        protocol = scratch / "protocol.py"
        protocol.write_bytes(design.protocol_python.encode())
        sources = scratch / "sources"
        sources.mkdir()
        for src in cell.assets:
            if src not in inventory.assets:
                raise ValueError("Reference a previously downloaded asset by its s-number")
            asset = inventory.assets[src]
            if file_hash(asset) != inventory.catalog[src]["sha256"]:
                raise ValueError("Downloaded asset changed")
            # Hard links are confined to the private staging tree. Never mount the catalog.
            (sources / src).hardlink_to(asset)
        result = isolated(
            profile,
            {"action": "build", "cell": cell.model_dump()},
            {"protocol.py": protocol, "sources": sources},
            output=folder,
            remaining=remaining,
        )
        if result != {"count": cell.count}:
            raise ValueError("Prepared case count does not match the publication")
    public_hashes, answer_hashes = _hashes(public), _hashes(answers)
    if set(public_hashes.values()) & set(answer_hashes.values()):
        raise ValueError("Public inputs contain a copy of a protected reference file")
    if (
        {"cases.json", "protocol.py"} & set(public_hashes)
        or "protocol.py" in answer_hashes
        or digest(design.protocol_python.encode()) in public_hashes.values()
    ):
        raise ValueError("Reserved protocol file in prepared inputs")
    (public / "cases.json").write_bytes(canonical(list(range(cell.count))))
    (answers / "protocol.py").write_bytes(design.protocol_python.encode())
    for directory in (public, answers):
        directory.chmod(0o755)
    return BenchmarkCell(
        id=key,
        dataset=cell.dataset,
        split=cell.split,
        weight=cell.weight,
        public={**public_hashes, "cases.json": file_hash(public / "cases.json")},
        answers={**answer_hashes, "protocol.py": file_hash(answers / "protocol.py")},
    )


def _check_controls(adapter, public, answers, remaining, *, selection=None):
    settings = adapter.config.settings
    inputs = {"protocol.py": answers / "protocol.py", "inputs": public, "answers": answers}
    if selection is not None:
        inputs["inputs/cases.json"] = selection
    results = isolated(
        adapter.native,
        {"action": "controls", "binary": settings["binary"]},
        inputs,
        remaining=remaining,
    )
    if (
        not isinstance(results, list)
        or len(results) != 2
        or not all(isinstance(r, dict) for r in results)
    ):
        raise ValueError("Need both scoring controls")
    better, worse = [
        normalize_scores(adapter.config, row)[adapter.config.metric] for row in results
    ]
    if adapter.config.direction == "minimize":
        better, worse = -better, -worse
    if better <= worse:
        raise ValueError("The scorer failed to distinguish the reference from the negative control")


def prepare_program(root, design, paper, inventory, profile, remaining):
    value = design.validate_source(paper, inventory)
    dev = design.development(paper)
    adapter = ProgramDevelopment(profile, dev)
    adapter.validate(scaffold_for(design))
    cells = []
    for i, cell in enumerate(design.cells, 1):
        key = f"cell-{i}"
        cells.append(_build(root, key, cell, design, inventory, profile, remaining))
        _check_controls(adapter, root / key / "public", root / key / "answers", remaining)
    rows = None
    if len(cells) == 1:
        count = design.cells[0].count
        # A fixed ordered prefix also works for online tasks where shuffling is invalid.
        rows = list(range(min(count - 1, max(2, count // 5))))
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            selection = Path(tmp) / "cases.json"
            selection.write_bytes(canonical(rows))
            _check_controls(
                adapter,
                root / "cell-1/public",
                root / "cell-1/answers",
                remaining,
                selection=selection,
            )
    source = next(
        (inventory.catalog[k]["url"] for c in design.cells for k in c.assets), paper["url"]
    )
    return finish_grid(root, design, paper, dev, cells, rows, value, source, adapter)


class ProgramDevelopment:
    """A grid adapter that scores raw observations in a fresh offline process per cell."""

    def __init__(self, native, config):
        self.native, self.config = native, config
        self.settings = config.settings

    def identity(self):
        paths = ("program.py", "isolation.py", "worker.py")
        return {
            **{name: file_hash(Path(__file__).with_name(name)) for name in paths},
            "protocol": self.settings["protocol_sha256"],
            "worker": self.native.image,
        }

    def context(self):
        return {
            "problem_type": self.settings["family"],
            "contract": (
                "Use /data/public read-only and SCIENTISTTWO_SEED. Read the ordered original "
                "IDs in /data/public/cases.json. Write predictions.jsonl in the working directory "
                'with one {"id": integer, "value": raw observation} per ID in that order. '
                "Never submit aggregate scores, times or test answers. "
                + ("Also write payload.bin as described. " if self.settings["binary"] else "")
                + self.settings["contract"]
            ),
            "metrics": self.settings["definitions"],
            "prediction_artifacts": self.prediction_artifacts(None),
            "scaling_paths": ["train.py"],
            "scaling_scope": "Change memory management and batching only. Preserve all cases, model and scoring.",
        }

    def baseline(self):
        source = self.native.candidate_dir / "train.py"
        if file_hash(source) != self.settings["baseline_sha256"]:
            raise ValueError("Changed paper baseline")
        return Candidate(
            files=[SourceFile(path="train.py", content=source.read_text())],
            command=["python", "train.py"],
            description="Published method",
        )

    def validate(self, candidate):
        paths = {f.path for f in candidate.files}
        if candidate.command != ["python", "train.py"] or "train.py" not in paths:
            raise ValueError("Use the original Python entry point")
        if paths.intersection({"cases.json", "predictions.jsonl", "payload.bin", "protocol.py"}):
            raise ValueError("Do not supply precomputed predictions or protocol files")

    def prepare(self, phase, destination):
        raise ValueError("This adapter requires a pinned original benchmark grid")

    def benchmark_cell(self, cell, public, answers):
        count = self.settings["counts"].get(cell.id)
        if (
            not count
            or cell.public.get("cases.json") != digest(canonical(list(range(count))))
            or cell.answers.get("protocol.py") != self.settings["protocol_sha256"]
        ):
            raise ValueError("Cell disagrees with the reviewed experiment")
        return {"answers": str(answers), "answer_hashes": cell.answers, "count": count}

    def benchmark_subset(self, state, public, rows):
        if len(rows) >= state["count"] or rows != list(range(len(rows))):
            raise ValueError("Use an ordered, proper screening prefix")
        return {**state, "count": len(rows)}, {"cases.json": canonical(rows)}

    def execution(self, prepared, seed):
        return {"kind": "command", "environment": {"SCIENTISTTWO_SEED": str(seed)}}

    def prediction_artifacts(self, prepared):
        return ["predictions.jsonl"] + (["payload.bin"] if self.settings["binary"] else [])

    def artifacts(self, prepared):
        return [
            ArtifactSpec(path=path, max_files=1, max_bytes=self.native.resources.output_max_bytes)
            for path in self.prediction_artifacts(prepared)
        ]

    def score(self, phase, prepared, workspace, seconds):
        answers = Path(prepared["answers"])
        public = Path(prepared["public"])
        if _hashes(answers) != prepared["answer_hashes"]:
            raise ValueError("Private scoring inputs changed")
        if file_hash(answers / "protocol.py") != self.settings["protocol_sha256"] or file_hash(
            public / "cases.json"
        ) != digest(canonical(list(range(prepared["count"])))):
            raise ValueError("Protocol or requested case IDs changed")
        inputs = {"protocol.py": answers / "protocol.py", "answers": answers, "inputs": public}
        for name in self.prediction_artifacts(prepared):
            path = workspace / name
            if (
                not path.is_file()
                or path.is_symlink()
                or path.stat().st_nlink != 1
                or not path.stat().st_size
            ):
                raise ValueError("Missing or invalid prediction artifact")
            inputs[name] = path
        result = isolated(
            self.native,
            {"action": "score", "seconds": seconds, "binary": self.settings["binary"]},
            inputs,
        )
        if not isinstance(result, dict):
            raise ValueError("Expected a complete metric mapping")
        return normalize_scores(self.config, result)
