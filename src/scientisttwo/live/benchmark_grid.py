"""Bind a paper's published result to a fixed grid of original benchmark splits.

Only the trusted scorer sees the separate benchmark answers. Neither a protected
native grader nor a train/validation repartition supplies the paper measurements.
"""
from pathlib import Path
import shutil
from statistics import fmean
from typing import Annotated, Literal

from pydantic import Field, PrivateAttr, model_validator

from ..artifacts import safe_path
from ..benchmarks.files import native_identity, tree_manifest, verify_tree
from ..models import Record
from ..research.policy import PAPER_PROFILE
from ..store import canonical, digest
from .evaluation import aggregate_scores, metric_specs, normalize_scores
from .workspace import artifact_contracts, execution_descriptor


SHA = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Seed = Annotated[int, Field(strict=True, ge=0)]
Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


class BenchmarkCell(Record):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    dataset: Name
    split: Name
    public: dict[str, SHA] = Field(min_length=1)
    answers: dict[str, SHA] = Field(min_length=1)
    weight: float = Field(default=1.0, strict=True, gt=0)

    @model_validator(mode="after")
    def paths(self):
        for name in (*self.public, *self.answers):
            safe_path(name)
        return self


class ReviewSet(Record):
    """A predeclared development-only evaluation, outside the published benchmark."""

    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,96}$")
    description: Name
    data_source: Name
    cells: list[BenchmarkCell] = Field(min_length=1)
    cell_aggregation: Literal["mean", "weighted_mean"] = "mean"

    def all_cells(self):
        return self.cells

    def public_entry(self):
        return {"description": self.description, "data_source": self.data_source,
                "cell_aggregation": self.cell_aggregation,
                "cells": [c.model_dump(include={"id", "dataset", "split", "weight"}) for c in self.cells]}


class BenchmarkGrid(Record):
    schema_version: Literal[1]
    paper_url: str = Field(pattern=r"^https://[^\s]+$")
    table: Name
    data_source: str = Field(pattern=r"^https://[^\s]+$")
    protocol_reference: Name
    metric: Name
    direction: Literal["maximize", "minimize"]
    reported_value: float = Field(strict=True)
    analysis_sha256: SHA
    cell_aggregation: Literal["mean", "weighted_mean"]
    seed_aggregation: Literal["mean"]
    seeds: list[Seed] = Field(min_length=1)
    cells: list[BenchmarkCell] = Field(min_length=1)
    subset: list[str] = Field(min_length=1)
    subset_seeds: list[Seed] = Field(min_length=1)
    subset_rows: list[Seed] | None = Field(default=None, min_length=1)
    subset_rows_sha256: SHA | None = None
    review_sets: list[ReviewSet] = Field(default_factory=list, exclude_if=lambda v: not v)
    _review: dict | None = PrivateAttr(default=None)
    _original: dict | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def coverage(self):
        names = [cell.id for cell in self.cells]
        # Cell IDs share one filesystem namespace, including on case-insensitive hosts.
        all_cells = self.all_cells()
        if len({c.id.casefold() for c in all_cells}) != len(all_cells):
            raise ValueError("Duplicate benchmark cell across evaluation sets")
        seen = set()
        for group in self.review_sets:
            if group.id.casefold() in seen or group.id.lower().startswith("cell-"):
                raise ValueError("Duplicate or reserved review set ID")
            seen.add(group.id.casefold())
            if (len({canonical(c.public) for c in group.cells}) != len(group.cells)
                    or len({(c.dataset, c.split) for c in group.cells}) != len(group.cells)
                    or group.cell_aggregation == "mean" and any(c.weight != 1 for c in group.cells)):
                raise ValueError("Duplicate cells or inconsistent review set weights")
        if (len(set(names)) != len(names)
                or len({(c.dataset, c.split) for c in self.cells}) != len(names)
                or len({canonical(c.public) for c in self.cells}) != len(names)):
            raise ValueError("Duplicate benchmark cell, split or public inputs")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Benchmark seeds must be distinct")
        if self.subset_rows is not None or self.subset_rows_sha256 is not None:
            if (len(names) != 1 or not self.subset_rows
                    or self.subset_rows != sorted(set(self.subset_rows))
                    or digest(canonical(self.subset_rows)) != self.subset_rows_sha256):
                raise ValueError("A single benchmark cell requires a pinned, ordered row subset")
        if (self.subset != [key for key in names if key in self.subset]
                or self.subset_seeds != [s for s in self.seeds if s in self.subset_seeds]
                or (self.subset == names and not self.subset_rows)):
            raise ValueError("Screening must use an ordered, proper subset of the benchmark grid")
        if self.cell_aggregation == "mean" and any(cell.weight != 1 for cell in self.cells):
            raise ValueError("Nonuniform weights require weighted_mean")
        return self

    def all_cells(self):
        return [*self.cells, *(c for group in self.review_sets for c in group.cells)]

    def _groups(self):
        yield from self.review_sets
        if len(self.cells) > 1:
            for cell in self.cells:
                if len(cell.id) <= 91:
                    yield ReviewSet(id="cell-" + cell.id, description="Original benchmark slice",
                                    data_source=self.data_source, cells=[cell], cell_aggregation=self.cell_aggregation)

    def review_catalog(self):
        # Never serialize filesystem paths, answer manifests or cell scoring state.
        return {g.id: g.public_entry() for g in self._groups()}

    def for_review(self, name):
        group = next((g for g in self._groups() if g.id == name), None)
        if group is None or self._review is not None:
            raise ValueError("Unknown or nested review set")
        view = self.model_copy(update={"cells": group.cells, "review_sets": [], "subset": [],
                                       "subset_rows": None, "subset_rows_sha256": None,
                                       "cell_aggregation": group.cell_aggregation})
        view._original = self.public_grid()
        view._review = {"id": name, **self.review_catalog()[name]}
        return view

    def selected(self, phase):
        if self._review and phase != "rebuttal":
            raise ValueError("Review sets cannot replace primary benchmark results")
        return [c for c in self.cells if phase != "subset" or c.id in self.subset]

    def phase_seeds(self, phase):
        return self.subset_seeds if phase == "subset" else self.seeds

    def combine(self, phase, development, scores):
        cells = self.selected(phase)
        if len(cells) != len(scores):
            raise ValueError("Incomplete set of benchmark scores")
        # Validate each cell before averaging. A boolean, an extra metric or
        # a missing secondary value must not disappear in the aggregate.
        scores = [normalize_scores(development, score) for score in scores]
        weights = [cell.weight for cell in cells]
        try:
            return normalize_scores(development, {
                name: fmean((score[name] for score in scores), weights=weights)
                for name in metric_specs(development)
            })
        except OverflowError as error:
            raise ValueError("Benchmark cell aggregation overflowed") from error

    def public_grid(self):
        """Task details used by both the coding agents and the manuscript writer."""
        return {
            "cells": [{"id": c.id, "dataset": c.dataset, "split": c.split, "weight": c.weight}
                      for c in self.cells],
            "subset": self.subset, "subset_seeds": self.subset_seeds,
            **({"subset_test_rows": len(self.subset_rows)} if self.subset_rows else {}),
            "full_seeds": self.seeds, "cell_aggregation": self.cell_aggregation,
            "seed_aggregation": self.seed_aggregation,
            "contract": "Each benchmark cell runs in a fresh isolated workspace. Process only "
                        "the mounted cell. The trusted scorer combines the complete grid.",
        }

    def protocol(self, phase, sha256):
        """The runner, independent scorer and replay must agree on the same declaration."""
        return {
            "sha256": sha256, "declaration": self._original or self.public_grid(),
            **({"review_set": self._review} if self._review else {}),
            "cells": [cell.id for cell in self.selected(phase)],
            "cell_aggregation": self.cell_aggregation, "seed_aggregation": self.seed_aggregation,
        }


def analysis_sha256(development):
    # Every adapter option, seed, prediction contract and metric specification is
    # pinned. Legacy random-split controls do not participate in grid execution.
    fields = development.model_dump(mode="json", exclude={
        "benchmark_grid", "validation_fraction", "subset_fraction", "split_seed",
    })
    return digest(canonical(fields))


def benchmark_grid_sha256(development):
    if not development.benchmark_grid:
        raise ValueError("ScientistTwo requires the original paper benchmark_grid")
    return development.benchmark_grid.manifest_sha256


def _reject_protected_overlap(native, development):
    public = [native.public_dir, getattr(native, "candidate_dir", None),
              development.settings.get("baseline_dir"),
              *(asset.path for asset in getattr(native, "assets", ()) if "execute" in asset.stages)]
    for path in (native.private_dir, getattr(native, "evaluator_dir", None)):
        if path is None:
            continue
        protected = Path(path).resolve()
        for other in public:
            if other is None:
                continue
            source = Path(other).resolve()
            if source.is_relative_to(protected) or protected.is_relative_to(source):
                raise ValueError("Public code and runtime assets must exclude protected native inputs")


def grid_failure(config, error):
    """Keep independent key readiness visible even for an invalid benchmark."""
    from ..research.literature import search_readiness

    provider = config.workflow.paper.search_provider
    return {
        "ready": False, "benchmark_grid_verified": False, "errors": [str(error)],
        "live_model_calls": 0, "search_provider": provider, **search_readiness(provider),
    }


def grid_preflight(config):
    """Verify only the execution side of the native task and the external grid.

    An unfinished preparation may not have grid inputs yet. Live entry points
    additionally call require_paper_grid unconditionally before dispatch.
    """
    from .workspace_models import WorkspaceSpec
    from .workspace_task import workspace_identity

    native = config.native
    _reject_protected_overlap(native, config.development)
    if isinstance(native, WorkspaceSpec):
        if native.implementation != workspace_identity():
            raise ValueError("Workspace integration changed after task preparation")
    else:
        from ..benchmarks.registry import PINS, revision

        if (native.implementation != native_identity()
                or native.revision != PINS[native.benchmark]["revision"]
                or revision(native.repository) != native.revision):
            raise ValueError("Native benchmark revision or implementation differs from its pin")
    for name in ("public", "candidate"):
        path, expected = getattr(native, name + "_dir"), getattr(native, name + "_manifest")
        if path is None and not expected and name == "candidate":
            continue
        if path is None or not path.is_dir() or (name == "candidate" and not expected):
            raise ValueError("Missing frozen native " + name + " tree")
        verify_tree(path, expected)
    if config.development.benchmark_grid:
        require_paper_grid(config)
    return {
        "ready": True, "errors": [], "live_calls": False,
        "task": {"task_id": native.task_id, "benchmark": native.benchmark},
        "data_provenance": native.data_provenance,
        "checksums": {"status": "pass", "scope": "public and candidate files only"},
    }


def _root(native, development):
    _reject_protected_overlap(native, development)
    name = development.benchmark_grid.directory
    root = native.public_dir.parent / name
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing or linked original benchmark directory")
    excluded = [native.public_dir, native.private_dir, getattr(native, "evaluator_dir", None),
                getattr(native, "candidate_dir", None), development.settings.get("baseline_dir"),
                *(asset.path for asset in getattr(native, "assets", ()))]
    root = root.resolve()
    for other in excluded:
        if other is not None and (root.is_relative_to(Path(other).resolve())
                                  or Path(other).resolve().is_relative_to(root)):
            raise ValueError("Benchmark data must be separate from native, source and asset trees")
    return root


def _read_grid(native, development):
    expected = benchmark_grid_sha256(development)
    root = _root(native, development)
    path = root / "benchmark.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Benchmark manifest must be a separate regular file")
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError("Original benchmark manifest differs from the frozen digest")
    grid = BenchmarkGrid.model_validate_json(raw)
    if (grid.analysis_sha256 != analysis_sha256(development)
            or grid.metric != development.metric
            or grid.direction != metric_specs(development)[development.metric].direction
            or grid.seeds != development.seeds or grid.seed_aggregation != development.aggregation):
        raise ValueError("Benchmark analysis, metric, direction, seeds or aggregation differ")
    return grid, root


def _verify_files(root, grid):
    for cell in grid.all_cells():
        parent = root / cell.id
        if parent.is_symlink() or not parent.is_dir():
            raise ValueError("Missing or linked original benchmark cell")
        for kind in ("public", "answers"):
            folder = parent / kind
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("Missing or linked benchmark input or answer directory")
            for path in folder.rglob("*"):
                if path.is_symlink() or not path.is_dir() and (
                        not path.is_file() or path.stat().st_nlink != 1):
                    raise ValueError("Benchmark files must be separate regular files")
            hashes = {name: item["sha256"] for name, item in tree_manifest(folder).items()}
            if hashes != getattr(cell, kind):
                raise ValueError(f"Frozen benchmark {kind} files changed in cell {cell.id}")


def require_paper_grid(config, *, verify_files=True):
    if config.workflow.profile != PAPER_PROFILE:
        return None
    problem = config.workflow.paper
    if not problem or not problem.benchmark_grid_sha256:
        raise ValueError("ScientistTwo requires the original paper benchmark_grid_sha256")
    if problem.benchmark_grid_sha256 != benchmark_grid_sha256(config.development):
        raise ValueError("Paper and development benchmark grid digests differ")
    grid, root = _read_grid(config.native, config.development)
    if (grid.paper_url != problem.url or grid.table != problem.table
            or grid.reported_value != problem.reported_value or grid.metric != problem.metric
            or grid.direction != problem.direction):
        raise ValueError("Benchmark declaration differs from the original published target")
    if verify_files:
        _verify_files(root, grid)
    return grid


def verify_observation(config, result, grid, *, seeds=None):
    """Require every cell/seed pair exactly once and recompute both aggregation levels."""
    if (not result.source_tree_ref or result.protocol_ref != f"artifacts/{result.protocol_hash}.json"
            or result.benchmark_grid_sha256 != benchmark_grid_sha256(config.development)
            or result.status != "success" or result.metric != grid.metric
            or result.prediction_refs != result.bundle_refs):
        raise ValueError("Missing successful original-benchmark execution evidence")
    cells = grid.selected(result.phase)
    expected = grid.phase_seeds(result.phase)
    seeds = expected if seeds is None else seeds
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)
            or result.phase != "rebuttal" and seeds != expected):
        raise ValueError("Benchmark observation used different seeds")
    if (len(result.metric_rows) != len(cells) * len(seeds)
            or len(result.log_refs) != len(seeds) or len(result.bundle_refs) != len(seeds)):
        raise ValueError("Incomplete original-benchmark cell or seed coverage")
    rows = iter(result.metric_rows)
    by_seed = []
    for seed in seeds:
        scores = []
        for cell in cells:
            row = next(rows)
            if (set(row) != {"cell", "seed", "metrics"} or not isinstance(row["metrics"], dict)
                    or row.get("cell") != cell.id
                    or type(row.get("seed")) is not int
                    or row["seed"] != seed):
                raise ValueError("Original-benchmark observations differ from the declared grid")
            scores.append(normalize_scores(config.development, row.get("metrics")))
        by_seed.append(grid.combine(result.phase, config.development, scores))
    if (aggregate_scores(config.development, by_seed) != (result.metrics, result.metric_values)
            or result.metrics.get(grid.metric) != result.value
            or result.metric_values.get(grid.metric) != result.values):
        raise ValueError("Benchmark aggregate differs from complete cell and seed scores")


class GridAdapter:
    """Prepare supplied grid inputs verbatim, preserving the adapter's code contract."""

    def __init__(self, adapter, native, development, grid, root):
        self.adapter, self.native, self.config = adapter, native, development
        self.cell_adapter = adapter
        self.grid, self.root = grid, root
        if not callable(getattr(adapter, "benchmark_cell", None)):
            raise ValueError("The adapter must support benchmark_cell for original grid evaluation")
        if callable(getattr(adapter, "evaluation", None)) or callable(getattr(adapter, "evaluate_pair", None)):
            raise ValueError("Original grid scoring requires a per-cell trusted host scorer")
        # Resolve schema and scoring bindings before any model calls.
        self.cells = {}
        self.screening_files = {}
        for cell in grid.all_cells():
            path = root / cell.id
            state = adapter.benchmark_cell(cell, path / "public", path / "answers")
            if not isinstance(state, dict) or {"public", "files"} & state.keys():
                raise ValueError("Invalid trusted benchmark_cell scoring state")
            canonical(state)
            self.cells[cell.id] = state
        if grid.subset_rows:
            [cell] = grid.cells
            subset = getattr(adapter, "benchmark_subset", None)
            if not callable(subset):
                raise ValueError("This adapter does not support original benchmark row subsets")
            subset_state, self.screening_files = subset(
                self.cells[cell.id], root / cell.id / "public", grid.subset_rows
            )
            if (not isinstance(self.screening_files, dict) or not self.screening_files
                    or not self.screening_files.keys() <= cell.public.keys()
                    or any(not isinstance(v, bytes) for v in self.screening_files.values())
                    or not isinstance(subset_state, dict) or {"public", "files"} & subset_state.keys()):
                raise ValueError("Invalid trusted benchmark_subset response")
            self.screening_state = subset_state
            canonical(subset_state)

    def diagnostic_capabilities(self):
        # These consume committed per-seed measurements, never candidate-supplied labels.
        offered = getattr(self.adapter, "diagnostic_capabilities", None)
        return sorted({"paired_differences", "paired_interval"} | set(offered() if callable(offered) else []))

    def for_review(self, name):
        view = self.grid.for_review(name)
        from .workspace import with_baseline
        scoped = GridAdapter(self.adapter, self.native, self.config, view, self.root)
        return with_baseline(scoped, self.config, self.native)

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def identity(self):
        return {**self.adapter.identity(), "benchmark_grid_sha256": benchmark_grid_sha256(self.config)}

    def context(self):
        return {**self.adapter.context(), "benchmark_grid": self.grid.public_grid()}

    def prepare(self, phase, destination):
        _verify_files(self.root, self.grid)
        public = destination / "public"
        states = {}
        for cell in self.grid.selected(phase):
            state, replacements, hashes = self._partition(phase, cell)
            folder = public / cell.id
            for name in cell.public:
                target = folder / name
                target.parent.mkdir(exist_ok=True, parents=True)
                if name in replacements:
                    target.write_bytes(replacements[name])
                else:
                    shutil.copyfile(self.root / cell.id / "public" / name, target)
            files = tree_manifest(folder)
            if {k: v["sha256"] for k, v in files.items()} != hashes:
                raise ValueError("Prepared benchmark inputs differ from original cell files")
            states[cell.id] = {**state, "files": files}
        return {"public": str(public), "files": tree_manifest(public), "cells": states,
                "benchmark_grid_sha256": benchmark_grid_sha256(self.config)}

    def _partition(self, phase, cell):
        if phase == "subset" and self.grid.subset_rows:
            hashes = {name: digest(data) for name, data in self.screening_files.items()}
            return self.screening_state, self.screening_files, {**cell.public, **hashes}
        return self.cells[cell.id], {}, cell.public

    def validate_partition(self, phase, prepared):
        expected = {c.id for c in self.grid.selected(phase)}
        if (prepared.get("benchmark_grid_sha256") != benchmark_grid_sha256(self.config)
                or set(prepared.get("cells", {})) != expected):
            raise ValueError("Prepared benchmark grid has changed")
        for cell in self.grid.selected(phase):
            state = prepared["cells"][cell.id]
            target, _, hashes = self._partition(phase, cell)
            if (canonical({k: v for k, v in state.items() if k != "files"}) != canonical(target)
                    or {k: v["sha256"] for k, v in state["files"].items()} != hashes):
                raise ValueError("Prepared benchmark state differs from the source grid")

    def cell_state(self, prepared, cell):
        return {**prepared["cells"][cell.id], "public": str(Path(prepared["public"]) / cell.id)}

    def artifacts(self, prepared):
        return [spec.model_copy(update={"path": cell.id + "/" + spec.path})
                for cell in self.grid.cells if cell.id in prepared["cells"]
                for spec in artifact_contracts(self.adapter, self.cell_state(prepared, cell))]

    def execution(self, prepared, seed):
        # The same candidate contract applies in every cell; data vary by mount.
        descriptors = [execution_descriptor(self.adapter, self.cell_state(prepared, cell), seed)
                       for cell in self.grid.cells if cell.id in prepared["cells"]]
        if not descriptors or any(value != descriptors[0] for value in descriptors[1:]):
            raise ValueError("Benchmark cells require a common candidate launch contract")
        return descriptors[0]

    def score_cells(self, phase, prepared, workspace, seconds):
        return [normalize_scores(self.config, self.adapter.score(
            phase, self.cell_state(prepared, cell), workspace / cell.id, elapsed
        )) for cell, elapsed in zip(self.grid.selected(phase), seconds, strict=True)]


def grid_inputs(native, development):
    grid, root = _read_grid(native, development)
    _verify_files(root, grid)
    return grid, root
