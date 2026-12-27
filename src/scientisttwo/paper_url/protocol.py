"""Validate publication evidence and build only trusted, measurable experiment inputs."""

import csv
from decimal import Decimal
import math
import re
from typing import Literal

from pydantic import Field

from ..benchmarks.files import file_hash
from ..live.benchmark_grid import BenchmarkGrid, BenchmarkCell, GridAdapter, analysis_sha256
from ..live.models import DevelopmentSpec, MetricSpec, BenchmarkGridRef
from ..live.tabular import REGRESSION, CLASSIFICATION, CSVDevelopment
from ..live.workspace_task import freeze_workspace
from ..models import Record
from ..research.policy import PaperProblem
from ..store import canonical, digest
from .appendix import title_key
from .source import normalize


FRACTIONS = (CLASSIFICATION - {"log_loss"}) | {"r2"}


class Quote(Record):
    page: int = Field(ge=1)
    text: str = Field(min_length=12, max_length=3000)

    def find(self, pages):
        quote = normalize(self.text)
        if len(quote) < 12 or self.page > len(pages) or quote not in pages[self.page - 1]:
            raise ValueError("Use a verbatim, contiguous passage on the specified 1-based PDF page")
        return quote


class Cell(Record):
    dataset: str = Field(min_length=1, max_length=256)
    split: str = Field(min_length=1, max_length=256)
    train: str
    test: str
    # An official split column is also acceptable in lieu of separate files.
    split_column: str | None = None
    train_tag: str | None = None
    test_tag: str | None = None
    answers: str | None = None
    weight: float = Field(default=1, gt=0)
    train_count: int = Field(gt=0, le=500000)
    test_count: int = Field(gt=0, le=500000)


class Publication(Record):
    title: str = Field(min_length=4, max_length=1000)
    method: str = Field(min_length=20, max_length=12000)
    evidence: Quote
    protocol: Quote
    table: str = Field(min_length=4, max_length=1000)
    printed_number: str = Field(
        pattern=r"^[+−-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+−-]?[0-9]{1,3})?$", max_length=40
    )
    units: Literal["native", "percent"]
    metric: str
    seeds: list[int] = Field(min_length=1, max_length=100)
    seed_source: str = Field(min_length=4, max_length=500)
    aggregation: Literal["mean", "weighted_mean"]
    provenance: str = Field(min_length=12, max_length=2000)

    def result_passage(self, paper, inventory):
        return self.evidence.find(paper["pages"]), paper["pages"][self.evidence.page - 1]

    def validate_source(self, paper, inventory=None):
        pages = paper["pages"]
        if original := paper.get("appendix"):
            if title_key(self.title) not in {
                title_key(t) for t in [original["title"], *original.get("title_variants", [])]
            }:
                raise ValueError("Title must identify this Appendix A.1 study")
        elif (
            len(normalize(self.title)) < 4
            or normalize(self.title).casefold() not in normalize(" ".join(pages[:2])).casefold()
        ):
            raise ValueError("Title must match the beginning of the PDF")
        row, page = self.result_passage(paper, inventory)
        self.protocol.find(pages)
        number = re.escape(self.printed_number)
        # A cropped quote ending in "83" must not support a source value of 83.5.
        token = re.compile(r"(?<![\w.+−-])" + number + r"(?!\w|\.\d)")
        if not any(
            token.match(page, cited.start() + number_in_row.start())
            for cited in re.finditer(re.escape(row), page)
            for number_in_row in token.finditer(row)
        ):
            raise ValueError("Printed value is not a complete number in the cited row")
        if (
            min(self.seeds) < 0
            or max(self.seeds) >= 2**32
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("Use distinct seeds in the supported range")
        value = Decimal(self.printed_number.replace("−", "-")) / (
            100 if self.units == "percent" else 1
        )
        if not math.isfinite(float(value)) or (value and not float(value)):
            raise ValueError("The published measurement is outside the representable range")
        return float(value)


class Design(Publication):
    other_metrics: list[str] = Field(default_factory=list, max_length=10)
    target: str
    numeric: list[str]
    categorical: list[str]
    text: list[str]
    ids: list[str]
    classes: list[str] = Field(default_factory=list)
    cells: list[Cell] = Field(min_length=1, max_length=32)

    def validate_source(self, paper):
        value = super().validate_source(paper)
        allowed = REGRESSION if self.metric in REGRESSION else CLASSIFICATION
        metrics = [self.metric, *self.other_metrics]
        if len(set(metrics)) != len(metrics) or not set(metrics) <= allowed:
            raise ValueError("Unsupported, mixed or repeated scoring metrics")
        if {"log_loss", "roc_auc"}.intersection(metrics) and len(metrics) > 1:
            raise ValueError("Probability metrics need their own submission format")
        if self.metric == "log_loss" and (
            not self.classes or len(set(self.classes)) != len(self.classes)
        ):
            raise ValueError("Log loss needs distinct class names")
        if self.metric != "log_loss" and self.classes:
            raise ValueError("Only log loss needs classes")
        if set(self.classes) & set(self.ids):
            raise ValueError("Prediction columns cannot replace identifiers")
        if self.units == "percent" and self.metric not in FRACTIONS:
            raise ValueError("Do not rescale metrics already expressed in scorer units")
        if self.metric != "r2" and value < 0 or self.metric in FRACTIONS and value > 1:
            raise ValueError("Reported score outside metric units")
        if self.metric == "smape" and value > 200:
            raise ValueError("Expected SMAPE in 0–200 scorer units")
        fields = [self.target, *self.ids, *self.numeric, *self.categorical, *self.text]
        if (
            not self.numeric + self.categorical + self.text
            or len(set(fields)) != len(fields)
            or any(not item.strip() or len(item) > 256 or not item.isprintable() for item in fields)
        ):
            raise ValueError("Use nonempty, disjoint feature, identifier and target columns")
        return float(value)

    def development(self):
        metrics = {
            key: MetricSpec(
                direction="minimize"
                if key in {"mae", "rmse", "mse", "smape", "log_loss"}
                else "maximize"
            )
            for key in [self.metric, *self.other_metrics]
        }
        pred = self.classes if self.metric == "log_loss" else [self.target]
        return DevelopmentSpec(
            adapter="csv",
            target=self.target,
            classes=self.classes,
            prediction_columns=pred,
            text_column=self.text[0] if self.text else "",
            seeds=self.seeds,
            metric=self.metric,
            direction=metrics[self.metric].direction,
            metric_specs=metrics,
            epsilon=0,
            settings={
                "submission_columns": self.ids + pred,
                "id_columns": self.ids,
                "features": {
                    "text": self.text,
                    "numeric": self.numeric,
                    "categorical": self.categorical,
                },
            },
        )


def _project(inventory, key, names, tag=None, match=None):
    for obj in inventory.records(key):
        if tag and tag not in obj:
            raise ValueError("Split field missing")
        if tag and str(obj[tag]) != match:
            continue
        values = [obj.get(name) for name in names]
        if any(type(v) not in {str, int, float, bool} for v in values):
            raise ValueError("Missing or non-scalar field in selected columns")
        yield values


def _prepare_cell(root, key, cell, design, inventory):
    features = design.numeric + design.categorical + design.text
    inputs = design.ids + features
    columns = inputs + [design.target]
    tag = cell.split_column

    def fingerprint(file_id):
        return inventory.catalog[file_id]["content_sha256"]

    shared = fingerprint(cell.train) == fingerprint(cell.test)
    if tag is not None:
        if (
            not shared
            or not tag
            or tag in columns
            or not cell.train_tag
            or not cell.test_tag
            or cell.train_tag == cell.test_tag
        ):
            raise ValueError("Use distinct official split tags in one table")
    elif shared or cell.train_tag is not None or cell.test_tag is not None:
        raise ValueError("Separate training and test inputs are required")
    if cell.answers and (
        not design.ids
        or fingerprint(cell.answers) in {fingerprint(cell.train), fingerprint(cell.test)}
    ):
        raise ValueError("Separate answers require matching identifiers in a distinct file")
    folder = root / key
    public, answers = folder / "public", folder / "answers"
    public.mkdir(parents=True)
    answers.mkdir()
    train = _project(inventory, cell.train, columns, tag, cell.train_tag)
    count = 0
    # An identical copy of the target under a different header must not be a feature.
    possible_aliases = set(range(len(design.ids), len(inputs)))
    with (public / "train.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for count, row in enumerate(train, 1):
            possible_aliases = {i for i in possible_aliases if row[i] == row[-1]}
            writer.writerow(row)
    if count != cell.train_count:
        raise ValueError(f"Training count {count} differs from the plan for {key}")
    test = _project(inventory, cell.test, inputs if cell.answers else columns, tag, cell.test_tag)
    labels = design.ids + [design.target]
    if cell.answers:
        paired = zip(test, _project(inventory, cell.answers, labels), strict=True)
    else:
        paired = ((row[:-1], row[: len(design.ids)] + [row[-1]]) for row in test)
    count = 0
    with (
        (public / "test.csv").open("x", newline="", encoding="utf-8") as f,
        (answers / "labels.csv").open("x", newline="", encoding="utf-8") as g,
    ):
        x, y = csv.writer(f), csv.writer(g)
        x.writerow(inputs)
        y.writerow(labels)
        for count, (row, truth) in enumerate(paired, 1):
            if row[: len(design.ids)] != truth[:-1]:
                raise ValueError("Separate labels do not match test IDs in order")
            possible_aliases = {i for i in possible_aliases if row[i] == truth[-1]}
            x.writerow(row)
            y.writerow(truth)
    if count != cell.test_count:
        raise ValueError(f"Test count {count} differs from the plan for {key}")
    if possible_aliases:
        raise ValueError("A feature duplicates the target across both splits")
    return BenchmarkCell(
        id=key,
        dataset=cell.dataset,
        split=cell.split,
        weight=cell.weight,
        public={name: file_hash(public / name) for name in ("train.csv", "test.csv")},
        answers={"labels.csv": file_hash(answers / "labels.csv")},
    )


def prepare_grid(root, design, paper, inventory):
    value = design.validate_source(paper)
    dev = design.development()
    if sum(c.train_count + c.test_count for c in design.cells) > 2_000_000:
        raise ValueError("Too many benchmark rows")
    cells = []
    for idx, cell in enumerate(design.cells):
        for key in (cell.train, cell.test, cell.answers):
            if key is not None and key not in inventory.tables:
                raise ValueError("Use inspected table identifiers only")
        cells.append(_prepare_cell(root, f"cell-{idx + 1}", cell, design, inventory))
    rows = None
    if len(cells) == 1:
        import numpy as np

        n = design.cells[0].test_count
        if n < 2:
            raise ValueError("Screening requires a proper subset")
        # Only screen on a subsample of the original test split. Never change training.
        rng = np.random.default_rng(0)
        rows = sorted(rng.choice(n, size=min(n - 1, max(2, n // 5)), replace=False).tolist())
        if design.metric == "roc_auc" or "balanced_accuracy" in dev.metric_specs:
            import pandas as pd

            labels = pd.read_csv(root / cells[0].id / "answers/labels.csv")[design.target]
            first = labels.drop_duplicates().index.tolist()
            required = set(first)
            rows = sorted(
                first + [r for r in rows if r not in required][: max(0, len(rows) - len(first))]
            )
    return finish_grid(
        root, design, paper, dev, cells, rows, value, inventory.catalog[design.cells[0].test]["url"]
    )


def finish_grid(root, design, paper, dev, cells, rows, value, source, adapter=None):
    grid = BenchmarkGrid(
        schema_version=1,
        paper_url=paper["url"],
        table=design.table,
        reported_value=value,
        data_source=source,
        protocol_reference=design.protocol.text,
        metric=dev.metric,
        direction=dev.direction,
        analysis_sha256=analysis_sha256(dev),
        seeds=dev.seeds,
        seed_aggregation="mean",
        cell_aggregation=design.aggregation,
        cells=cells,
        subset=[cells[0].id],
        subset_seeds=dev.seeds[:1],
        subset_rows=rows,
        subset_rows_sha256=digest(canonical(rows)) if rows else None,
    )
    # Exercise the production scorer contract now, while the planner can still repair
    # schema mistakes. Never return raw labels or parser diagnostics to a model.
    try:
        if adapter is None:
            adapter = CSVDevelopment(None, dev, benchmark_public=root / cells[0].id / "public")
        GridAdapter(adapter, None, dev, grid, root)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        raise ValueError("Scorer rejected the split, columns, types or class coverage") from error
    manifest = root / "benchmark.json"
    manifest.write_bytes(canonical(grid))
    dev.benchmark_grid = BenchmarkGridRef(directory=root.name, manifest_sha256=file_hash(manifest))
    return dev, grid


def freeze(root, design, paper, dev, grid, profile, receipt):
    public, candidate = root / "public", root / "candidate"
    public.mkdir()
    candidate.mkdir()
    (public / "provenance.json").write_bytes(canonical(receipt))
    # This is an I/O scaffold. The paper profile reconstructs the scientific baseline.
    if dev.adapter == "paper_program":
        from .program import scaffold_for

        scaffold = scaffold_for(design)
    else:
        scaffold = CSVDevelopment(
            None, dev, benchmark_public=root / "original/cell-1/public"
        ).baseline()
    (candidate / "train.py").write_text(scaffold.files[0].content, encoding="utf-8")
    name = "paper-" + paper["sha256"][:16]
    native = freeze_workspace(
        dict(
            name=name,
            task_id=name,
            public_dir=public.resolve(),
            candidate_dir=candidate.resolve(),
            command=scaffold.command,
            metric=dev.metric,
            direction=dev.direction,
            image=profile.image,
            resources=profile.resources,
        )
    )
    details = (
        f"{design.method}\nPublication evidence: {design.evidence.text}\n"
        f"Evaluation: {design.protocol.text}\nSources: {design.provenance}\n"
        f"Seeds: {design.seed_source}\nPublication units: {design.printed_number} "
        f"({design.units}).\nOriginal PDF text follows.\n"
    )
    if result := getattr(design, "result_source", None):
        entry = receipt["sources"][result.source]
        details = (
            f"Published result data ({entry['url']}, SHA-256 {entry['sha256']})\n"
            f"{result.excerpt}\n" + details
        )
    original = paper.get("appendix", {})
    problem = PaperProblem(
        title=original.get("title", design.title),
        benchmark_id=original.get("benchmark_id"),
        url=paper["url"],
        table=grid.table,
        metric=dev.metric,
        direction=dev.direction,
        reported_value=grid.reported_value,
        benchmark_grid_sha256=dev.benchmark_grid.manifest_sha256,
        search_provider=profile.search,
        problem=(details + "\n".join(paper["pages"]))[:100000],
    )
    for name, item in (("problem", problem), ("native", native), ("development", dev)):
        with (root / f"{name}.json").open("x") as f:
            f.write(item.model_dump_json(indent=2) + "\n")
