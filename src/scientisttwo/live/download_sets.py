"""Acquire and freeze reviewer-selected tabular data outside the main benchmark."""

import csv
from http.client import HTTPException
from io import StringIO
from pathlib import Path
import tempfile
from typing import Literal

from pydantic import Field, model_validator

from ..artifacts import safe_path
from ..backends import strict_json_loads
from ..models import Record
from ..store import IntegrityError, canonical, digest
from . import public_data
from .benchmark_grid import BenchmarkCell, ReviewSet, _verify_files

PREFIX = "download-"
MAX_SOURCES = 8


class Column(Record):
    source: str = Field(min_length=1, max_length=256)
    destination: str = Field(min_length=1, max_length=256)


class Download(Record):
    """One public labeled source, optionally with separate training data."""

    url: str = Field(max_length=2048)
    format: Literal["csv", "tsv", "jsonl", "json"]
    dataset: str = Field(min_length=1, max_length=160)
    columns: list[Column] = Field(default_factory=list, max_length=256)
    train_url: str | None = Field(default=None, max_length=2048)
    train_cell: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$", max_length=96)

    @model_validator(mode="after")
    def check(self):
        public_data.public_url(self.url)
        if self.train_url:
            public_data.public_url(self.train_url)
        if self.train_url is not None and (
            not self.train_url or self.train_cell or self.train_url == self.url
        ):
            raise ValueError("Provide a distinct training URL or an original training cell")
        for key in ("source", "destination"):
            if len({getattr(c, key) for c in self.columns}) != len(self.columns):
                raise ValueError("Duplicate column mapping")
        return self

    @property
    def name(self):
        return PREFIX + digest(canonical(self))


def contract(adapter):
    base = adapter.cell_adapter
    return {
        "formats": ["csv", "tsv", "jsonl", "json"],
        "max_bytes_per_source": public_data.MAX_BYTES,
        "features": base.features,
        "target": base.config.target,
        "ids": base.id_columns,
        "training_cells": [c.id for c in adapter.grid.cells],
        "max_sources": MAX_SOURCES,
    }


def _records(data, kind):
    text = data.decode("utf-8-sig")
    if "\0" in text:
        raise ValueError("Binary dataset")
    if kind in ("csv", "tsv"):
        reader = csv.reader(
            StringIO(text, newline=""), delimiter="," if kind == "csv" else "\t", strict=True
        )
        header = next(reader, [])
        if not header or len(header) != len(set(header)):
            raise ValueError("Ambiguous dataset columns")
        for row in reader:
            yield dict(zip(header, row, strict=True))
    elif kind == "json":
        rows = strict_json_loads(text)
        if not isinstance(rows, list):
            raise ValueError("Expected JSON array")
        yield from rows
    else:
        for line in text.split("\n"):
            if line.strip():
                yield strict_json_loads(line)


def _frame(data, spec, adapter):
    import pandas as pd

    features = [name for group in adapter.features.values() for name in group]
    fields = [*features, adapter.config.target]
    mapping = {col.destination: col.source for col in spec.columns}
    sources = [mapping.get(k, k) for k in fields]
    if not mapping.keys() <= set(fields) or len(set(sources)) != len(sources):
        raise ValueError("Features and labels must come from distinct fields")
    rows = []
    for obj in _records(data, spec.format):
        if not isinstance(obj, dict) or len(rows) >= min(500_000, 8_000_000 // len(fields)):
            raise ValueError("Invalid dataset size or record")
        row = [obj.get(k) for k in sources]
        if any(type(v) not in (str, float, int, bool) for v in row):
            raise ValueError("Expected complete scalar features and target")
        rows.append(row)
    if not rows:
        raise ValueError("Empty dataset")
    return pd.DataFrame(rows, columns=fields)


def _project(adapter, spec, data):
    from sklearn.model_selection import train_test_split

    base = adapter.cell_adapter
    cfg = base.config
    frame = _frame(data[spec.url], spec, base)
    if spec.train_cell:
        cell = next((c for c in adapter.grid.cells if c.id == spec.train_cell), None)
        if cell is None:
            raise ValueError("Unknown original training cell")
        train_bytes = (adapter.root / cell.id / "public" / cfg.train_file).read_bytes()
        if digest(train_bytes) != cell.public[cfg.train_file]:
            raise IntegrityError("Original training cell changed")
        test, train = frame, None
        split = "External evaluation using original training cell " + cell.id
    elif spec.train_url:
        train, test = _frame(data[spec.train_url], spec, base), frame
        if digest(data[spec.url]) == digest(data[spec.train_url]):
            raise ValueError("Identical training and evaluation sources")
        split = "Separate external training and evaluation sources"
    else:
        labels = frame[cfg.target] if base.problem_type == "classification" else None
        train, test = train_test_split(
            frame, test_size=0.2, random_state=cfg.split_seed, stratify=labels
        )
        split = f"External 80/20 row split, seed {cfg.split_seed}"
    if train is not None:
        train = train.copy()
        for name in base.id_columns:
            train[name] = range(len(train))
        train_bytes = train.to_csv(index=False).encode()
    test = test.copy()
    start = 1 + len(train if train is not None else base.frame)
    for name in base.id_columns:
        test[name] = range(start, start + len(test))
    features = [n for group in base.features.values() for n in group]
    public = {
        cfg.train_file: train_bytes,
        cfg.test_file: test[[*base.id_columns, *features]].to_csv(index=False).encode(),
    }
    for name in base.sample_paths:
        sample = test[base.id_columns].copy()
        for col in cfg.prediction_columns:
            sample[col] = 0
        public[name] = sample[base.submission_columns].to_csv(index=False).encode()
    answers = {"labels.csv": test[[*base.id_columns, cfg.target]].to_csv(index=False).encode()}
    files = {"public": public, "answers": answers}
    hashes = {
        kind: {safe_path(name): digest(raw) for name, raw in entries.items()}
        for kind, entries in files.items()
    }
    cell = BenchmarkCell(id=spec.name, dataset=spec.dataset, split=split, **hashes)
    summary = "Reviewer-requested data. Independence not established. SHA-256 " + digest(
        data[spec.url]
    )
    if spec.train_url:
        summary += " Train SHA-256 " + digest(data[spec.train_url])
    group = ReviewSet(id=spec.name, data_source=spec.url, description=summary, cells=[cell])
    return group, files


def _root(store):
    path = store.root / "review-data"
    if path.is_symlink():
        raise IntegrityError("Linked review directory")
    return path


def _sources(spec):
    return [spec.url, *([spec.train_url] if spec.train_url else [])]


def _load(store, spec, remaining):
    data = {}
    for url in _sources(spec):
        key = "public-dataset/" + digest(url.encode())
        cached = store.cached(key, {"url": url})
        if cached is None:
            for attempt in range(4):
                try:
                    blob = public_data.download(url, seconds=remaining())
                    break
                except (OSError, HTTPException):
                    if attempt == 3:
                        raise
            cached = store.cache(
                key, {"url": url}, {"ref": store.put(blob, "data", "external-dataset")}
            )
        data[url] = store.read(cached["ref"])
    return data


def acquire(store, adapter, spec, remaining):
    """Only the planner can request a fetch. Freeze failures as unfulfilled."""
    name = spec.name
    key = "download-set/" + name
    if store.get(key):
        return
    if name in adapter.grid.review_catalog() or name in {c.id for c in adapter.grid.cells}:
        raise IntegrityError("Conflicting external dataset identifier")
    try:
        data = _load(store, spec, remaining)
        group, files = _project(adapter, spec, data)
        root = _root(store)
        root.mkdir(exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            folder = Path(temp) / name
            for kind, entries in files.items():
                for filename, blob in entries.items():
                    path = folder / kind / safe_path(filename)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(blob)
            adapter.cell_adapter.benchmark_cell(
                group.cells[0], folder / "public", folder / "answers"
            )
            target = root / name
            if not target.exists():
                folder.rename(target)
        result = {"spec": spec.model_dump(), "group": group.model_dump(), "status": "ready"}
    except (ValueError, OSError, HTTPException, csv.Error, OverflowError, RecursionError) as error:
        result = {
            "spec": spec.model_dump(),
            "status": "unavailable",
            "failure": type(error).__name__,
        }
    store.set(key, store.put_json(result, "review-download-receipt"))


def resolve(store, name):
    """Rebuild a sealed data declaration without an HTTP request."""
    ref = store.get("download-set/" + name)
    if not ref:
        raise IntegrityError("Missing download receipt")
    saved = store.json(ref)
    spec = Download.model_validate(saved["spec"])
    if spec.name != name:
        raise IntegrityError("External data selection changed")
    if saved["status"] == "unavailable":
        return None
    group = ReviewSet.model_validate(saved["group"])
    if group.id != name or group.data_source != spec.url or [c.id for c in group.cells] != [name]:
        raise IntegrityError("External review set differs from its source")
    for url in _sources(spec):
        item = store.cached("public-dataset/" + digest(url.encode()), {"url": url})
        if not item or digest(store.read(item["ref"])) not in group.description:
            raise IntegrityError("External source digest changed")
    _verify_files(_root(store), group)
    return group


def review_grid(grid, name, store):
    if name in grid.review_catalog():
        return grid.for_review(name)
    if not name.startswith(PREFIX) or store is None:
        raise ValueError("Unknown review set")
    group = resolve(store, name)
    if not group:
        raise IntegrityError("Unavailable download cannot be executed")
    return grid.model_copy(update={"review_sets": [*grid.review_sets, group]}).for_review(name)


def review_adapter(adapter, name, store):
    if name in adapter.grid.review_catalog():
        return adapter.for_review(name)
    from .benchmark_grid import GridAdapter
    from .workspace import with_baseline

    grid = review_grid(adapter.grid, name, store)
    receipt = store.json(store.get("download-set/" + name))
    spec = Download.model_validate(receipt["spec"])
    data = {
        url: store.read(store.cached("public-dataset/" + digest(url.encode()), {"url": url})["ref"])
        for url in _sources(spec)
    }
    group, _ = _project(adapter, spec, data)
    if canonical(group) != canonical(receipt["group"]):
        raise IntegrityError("External split does not reproduce the downloaded source")
    scoped = GridAdapter(adapter.cell_adapter, adapter.native, adapter.config, grid, _root(store))
    return with_baseline(scoped, adapter.config, adapter.native)


def plan_fields(plan):
    fields = plan.model_dump(exclude={"change_plan", "download"})
    if spec := getattr(plan, "download", None):
        fields["review_set"] = spec.name
    return fields


def catalog(store, designs, supplied, *, fetch=None):
    result = dict(supplied or {})
    for task in designs.plans:
        spec = getattr(task, "download", None)
        if spec is None:
            continue
        if spec.name in (supplied or {}):
            raise IntegrityError("Download collides with a supplied set")
        if fetch:
            fetch(spec)
        group = resolve(store, spec.name)
        if group:
            result[spec.name] = group.public_entry()
    return result
