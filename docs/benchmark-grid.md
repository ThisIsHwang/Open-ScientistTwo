# Pin the original benchmark for a ScientistTwo study

[ScientistTwo §3.2, Table 1 and Appendix B](https://arxiv.org/html/2609.19644v1)
distinguish screening against a reproduced baseline from evaluating the selected
idea on the paper's full benchmark. A live paper run needs a manifest that binds
the published table entry to the original data, split, metric, seeds and averaging
rule. The controller checks this binding before spending model quota.

The task preparer must verify the publication, identify **all** cells contributing
to that number and obtain the original inputs and answers with permission.
Hashes detect later changes to the supplied evidence. They cannot establish that
a supplied split or a publication claim is authentic. If the original grid is
unavailable, leave the study unlaunched. A new random partition, or the protected
native grader's data, cannot substitute for those inputs.

## Prepare the task

For a portable workspace, start with a task JSON that specifies `name`,
`task_id`, absolute `public_dir` and `candidate_dir`, `command`, `metric`,
`direction` and the pinned execution `image`. The public directory contains
only public task material. The adapter loads the benchmark data separately.
The candidate directory must contain the baseline source.

Omit `private_dir`, `evaluator_dir`, `evaluator_command`, `grader_image` and
`evaluation_pipeline`. No separate final grader or dummy private data is
needed for a paper. An existing workspace declaration with a complete
native grader is also accepted. Its grading inputs are unused. Separate
native grading workflows still require their own complete evaluator.

```sh
uv run --frozen scientisttwo live workspace-freeze task.json native.json
```

This command records the input files and their hashes before the study.
It has no effect on the manuscript or the order of review.

## CSV example

Suppose the native public directory is `inputs/public/`. Create a separate
sibling directory, `inputs/original/`, with the following layout. Every file is
a regular file. Keep the campaign, private grader, evaluator, candidate source
and runtime assets outside this directory.

```text
inputs/
  public/
  original/
    benchmark.json
    left/
      public/train.csv
      public/test.csv
      answers/labels.csv
    right/
      public/train.csv
      public/test.csv
      answers/labels.csv
```

In this synthetic example, `train.csv` has columns `ID,X,Y`, `test.csv` has
`ID,X` and `labels.csv` has `ID,Y` in test order. Each split has its own
inputs. Use the original training data even during screening. The adapter checks
the identifiers, answer count, prediction schema and class constraints. For
datasets without identifiers, omit `id_columns` and supply only the target column
in the answer file. In that case the preparer must verify row order independently.

The following local script illustrates how to prepare new files from those CSVs.
Replace the synthetic publication, dataset, split IDs, evaluation settings and
URL references with the actual paper's values before use. Run it once from the
directory containing `inputs/`. It refuses to overwrite existing manifests.

```python
from pathlib import Path
from scientisttwo.benchmarks.files import file_hash
from scientisttwo.live.benchmark_grid import BenchmarkGrid, analysis_sha256
from scientisttwo.live.models import BenchmarkGridRef, DevelopmentSpec
from scientisttwo.research.policy import PaperProblem

root = Path("inputs/original")
dev = DevelopmentSpec(
    adapter="csv", metric="accuracy", direction="maximize", seeds=[11, 19],
    target="Y", prediction_columns=["Y"], text_column="X", epsilon=0,
    settings={"submission_columns": ["ID", "Y"], "id_columns": ["ID"]},
)
cells = [
    {
        "id": name, "dataset": "Example", "split": name,
        "public": {f: file_hash(root / name / "public" / f)
                   for f in ("train.csv", "test.csv")},
        "answers": {"labels.csv": file_hash(root / name / "answers/labels.csv")},
    }
    for name in ("left", "right")
]
grid = BenchmarkGrid(
    schema_version=1, paper_url="https://example.org/paper",
    table="Table A, accuracy, mean of left and right", reported_value=0.6,
    data_source="https://example.org/releases/original",
    protocol_reference="Section 2, official test splits, release 1",
    metric=dev.metric, direction=dev.direction,
    analysis_sha256=analysis_sha256(dev), seeds=dev.seeds,
    seed_aggregation="mean", cell_aggregation="mean",
    cells=cells, subset=["left"], subset_seeds=[11],
)
manifest = root / "benchmark.json"
with manifest.open("x") as f:
    f.write(grid.model_dump_json(indent=2))
sha = file_hash(manifest)
dev.benchmark_grid = BenchmarkGridRef(directory=root.name, manifest_sha256=sha)
problem = PaperProblem(
    title="Synthetic example", problem="Describe the original task and method here.",
    url=grid.paper_url, table=grid.table, reported_value=grid.reported_value,
    metric=dev.metric, direction=dev.direction, benchmark_grid_sha256=sha,
)
for name, spec in (("development.json", dev), ("problem.json", problem)):
    with Path(name).open("x") as f:
        f.write(spec.model_dump_json(indent=2))
```

Give these files to [live create and check](scientisttwo.md#prepare-a-run).
`analysis_sha256` covers the resolved development settings, including class and
prediction order, scoring configuration and metric constraints. The grid
reference and the inactive random-split fields `split_seed`,
`validation_fraction` and `subset_fraction` are excluded. The grid keeps the `DevelopmentSpec`
value of `epsilon`. Set it to zero for a strict positive subset improvement. Changing the
grid or its inputs requires creating a new study. Resume retains the original
identities.

## Screening and aggregation

- For multiple cells, `subset` names a nonempty proper subset in the original
  order. `subset_seeds` lists one or more of the declared seeds in order.
- For a single cell, list its ID in `subset`. Also provide `subset_rows`, a
  sorted list of distinct zero-based test row numbers, and `subset_rows_sha256`.
  Compute the latter with `digest(canonical(rows))` from `scientisttwo.store`.
  The CSV adapter selects those same test, sample-submission and answer rows.
  The list must be nonempty and smaller than the original test set.
- Each cell and seed has a separate isolated launch. Only its public files
  enter the benchmark mount. Each experiment operation covers all its required
  launches. A failed cell prevents a partial aggregate. The audit reconstructs
  the partition and re-scores each prediction bundle.
- Each seed receives the arithmetic mean of all participating cell scores.
  If the paper uses fixed cell weights, specify `cell_aggregation="weighted_mean"`
  and a positive `weight` in every cell. The final value is the arithmetic mean
  over seeds. Use the same units for `reported_value` and the scorer. Accuracy
  and macro F1 from the CSV adapter use a 0–1 scale. A mean of cell-level F1
  values cannot represent F1 on pooled predictions.
- The critic receives cell scores and seed aggregates. Full promotion requires
  a complete grid and strict improvement over the declared published value.
  Meeting the numeric condition alone does not guarantee scientific approval.
  Rebuttal experiments can request fresh seeds while retaining the full cells.

## Other adapters

An installed trusted development plugin can implement
`benchmark_cell(cell, public, answers)` to validate a cell and return its
JSON-serializable host scoring state. It must support the ordinary per-cell
`score(phase, prepared, workspace, seconds)` interface and a common launch
contract. `prepared` includes the cell's public directory and file manifest.
For a single cell, `benchmark_subset(state, public, rows)` must return the
restricted scoring state and a mapping of public file names to replacement
bytes. The plugin is responsible for enforcing exact row membership. Keep
answers out of both executable descriptors and agent context.

Staged checkpoint pipelines and paired timing adapters need dedicated grid
support before they can be used here. Unsupported adapters, unpinned inputs
and unmatched settings fail closed. The ordinary development adapter remains
available for pilot studies.

## Supplementary evaluations requested during review

The rebuttal planner can select a different development evaluation for each
reviewer request. On a multi-cell grid, `cell-<id>` names an existing cell for
a targeted diagnostic. This reuses original data. To predeclare datasets,
grouped splits or independent balancing draws, add `review_sets` to
`benchmark.json` **before freezing the manifest**. Each set has a unique
`id` (up to 96 ASCII letters, digits, underscores and hyphens, with the
`cell-` prefix reserved), a public `description`, a public `data_source`,
a nonempty list of ordinary benchmark `cells` and an optional
`cell_aggregation` (`mean` by default). Use globally distinct cell directory
names. Include enough public provenance to explain the split and its limits.
The same trusted adapter, metric declarations, file hashes, public mounts and
separate scoring answers apply. Only the scorer reads answers.

For example, given a separately prepared list of cells named
`transfer_cells`, an operator preparing the benchmark can register it with

```python
manifest["review_sets"] = [{
    "id": "transfer",
    "description": "Train on the original training corpus and test on a second source",
    "data_source": public_dataset_revision,
    "cells": transfer_cells,
}]
```

The default research workflow exposes the available set IDs in the rebuttal
contract. The agent can request `review_set="transfer"` with an unchanged
repeat, matched comparison or modified experiment. Omitting both data selectors selects
the original full development grid. A missing set is recorded as unfulfilled.
The planner cannot supply arbitrary paths, fetch data during execution, replace
a scorer or unlock protected grading. The host binds the selected cells to
each operation, both arms of a pair, the manuscript evidence and score replay.
An additional evaluation cannot qualify a candidate for promotion.

### Downloading a new public evaluation

For new live version 2 CSV grid studies, `--allow-literature-network`
also permits public dataset retrieval during review. The planner can
request a dataset during rebuttal without pre-registering a domain or a
manifest entry. It may specify one `download` per task in place of
`review_set`. The host fetches labeled UTF-8 CSV, TSV, JSON arrays or JSONL
over public HTTPS. Only the declared features and target are imported.
The host assigns IDs and keeps evaluation answers outside the study container.
The original benchmark, scorer, verification and promotion rules stay fixed.

Supply a descriptive `dataset`, a direct `url`, a `format` and optional
`columns` entries mapping each `source` to its `destination`. Omitted
columns use the existing names. The planner chooses the evaluation design.

* Use `train_cell` to train on an existing cell and evaluate on external rows.
* Use `train_url` for a separate labeled source with the same column mapping.
* Omit both for a seeded 80/20 row split, stratified for classification.

Up to eight sources per plan batch and 64 MiB per source are supported.
Use public URLs without credentials or private content. Public hosts see
the requested path and query. The host checks each redirect and rejects
private destinations. It never executes downloaded files or grants the
experiment a network socket. The source bytes and split hashes are recorded
for offline replay. An unavailable source leaves the task unfulfilled.
A different URL or digest alone cannot demonstrate independent sampling.

CSV classifiers that return labels can declare `balanced_accuracy` as a
secondary metric with direction `maximize`. Each test cell must contain every
training class. Paired differences and intervals concern matched training seeds.
An interval requires at least three seeds. These diagnostics do not establish
independent data sampling. Verify independence separately from the dataset
construction records. Existing sealed studies retain the sets and reviewer
requests recorded at their creation.
