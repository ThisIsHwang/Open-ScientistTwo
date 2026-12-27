# Open-ScientistTwo

[ThisIsHwang/Open-ScientistTwo](https://github.com/ThisIsHwang/Open-ScientistTwo)
is an independent reproduction of the research pipeline in
[ScientistTwo v1](https://arxiv.org/html/2609.19644v1). The Python package
and command are `scientisttwo`. This project is unaffiliated with the paper
authors. Cite this repository revision for the implementation and the paper
for the method.

## Start research from one URL

After [one-time worker and budget setup](docs/from-url.md#set-up-one-trusted-machine),
start a new study with a public paper URL.

```sh
uv run --frozen scientisttwo from-url "$PAPER_URL"
```

The controller reads the original publication, locates the data and reported
comparison, prepares the evaluation and runs the paper workflow. It supports
tabular scoring and [paper-specific experiments](docs/from-url.md#supported-inputs-and-limits)
such as optimization, sequence generation and simulation. Unavailable data,
inadequate hardware or unverifiable measurements can block a study.

[Browse all 107 source papers](docs/appendix-papers.md) or list their URLs
with `scientisttwo url-papers`. Add `--inspect-only` to check one URL
without model calls or `--prepare-only` for budgeted setup. The
[optional report batch](docs/from-url.md#run-the-appendix) has a separate
budget for each paper.

## Revise an existing manuscript

Use [manuscript revision](docs/existing-paper.md) for a TeX manuscript and
a shareable reproduction package. The optional `scientisttwo revision until-accept`
command runs ScholarPeer, budgeted supplementary experiments, evidence checks,
manuscript editing and re-review. A score of 8/10 or two rebuttals leads
to meta-review. A `Refine` decision allows one measured method change
with matched ablation and re-review. Only a final meta `Accept` qualifies
as internal acceptance.

## Run a study

[Prepare the task, source paper and PDF worker](docs/scientisttwo.md#prepare-a-run)
with Python 3.12 and Docker. Place `problem.json` beside `native.json`.
Set `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` in the controller
environment. Keep credentials outside manifests, code and research materials.

```sh
uv sync --python 3.12 --frozen
uv run scientisttwo live create native.json study.json \
  --development development.json --compiler-image "$SCIENTISTTWO_PDF_IMAGE" \
  --max-calls 360 --seconds 43200 --token-stop-threshold 6000000
uv run scientisttwo live check study.json
uv run scientisttwo live run study.json runs/study --allow-live --allow-literature-network
uv run scientisttwo live audit runs/study
```

Creating the manifest makes no model calls. Review the example budgets before
authorizing an execution. `scientisttwo run` also takes `study.json` by default
and allocates a fresh run directory. Both entry points require explicit live
and literature permissions. Resume a saved campaign with `live resume` using
its original runtime and remaining budgets. Eligible local Codex requests
share up to three retries across recoverable errors and verified timeouts.
A cancelled request can incur unknown charges. Use
[`--no-allow-timeout-retries`](docs/scientisttwo.md#local-codex-retries) to
disable timeout recovery.

The standard pipeline evaluates the top seed hypotheses, evolves new candidates
over up to four rounds, selects successful methods, tests component attribution,
writes an ICLR 2025 manuscript and conducts review, rebuttal and revision.
A search without a qualifying candidate ends before drafting.

- [Local Codex](docs/scientisttwo.md#codex-workspace) writes and revises manuscripts
  with `gpt-6.3-astra` at `high` reasoning effort. The study model (default
  `gpt-6.3-astra`) handles research, experiments and review at `max`.
  Coding agents submit code and call `run_experiment` in a scoped execution turn.
  An isolated worker runs that exact candidate and returns measurements and logs.
  Only the trusted scorer sees benchmark answers.
- [Original benchmark grids](docs/benchmark-grid.md) define the screening subset
  and every full-set condition used to compare a method with the publication.
- [OpenAlex and Semantic Scholar](docs/scholarpeer.md#openalex-and-semantic-scholar)
  are the default discovery services. Each seed novelty check uses two papers.
- [PaperOrchestra](docs/paperorchestra.md) generates the outline and then runs
  literature retrieval and synthesis alongside figure generation. The section
  writer waits for both. GPT image generation renders diagrams. An isolated
  Matplotlib worker executes statistical plotting code. Rebuild older PDF
  images for the official four-page layout grids and PDF text extraction.
- [Post-hoc score verification](docs/scientisttwo.md#post-hoc-score-verification)
  reproduces reported measurements independently after the research cycle.
- [ScholarPeer](docs/scholarpeer.md) provides the review prompts. An optional
  [external evaluation](docs/stanford.md) requires separate upload authorization.
- The [2026 H100 shortlist](docs/h100-2026.ko.md) supplies ten additional
  task definitions. These are separate from the original 107-paper benchmark.

See the [reproduction scope](docs/fidelity.md) for choices that the papers leave
open, model substitutions, operational limits and earlier validation records.
The project makes no claim to reproduce the published success rate or gains.

## Offline CPU example

Use Python 3.12, `uv`, and an existing Docker installation on Linux or macOS.
Installation and image preparation need network access. The experiment itself
runs without network access; the CLI does not start a container service or
silently execute candidate code on the host.

On macOS with Docker Desktop or Colima, the container VM must share the checkout,
installed virtual environment, and run directories. Worker and source files are
bind-mounted from their resolved host paths; an unshared directory causes
container path-access failures. Include an external wheel environment in the
shared locations when testing an installed package.

```sh
git clone https://github.com/ThisIsHwang/Open-ScientistTwo.git
cd Open-ScientistTwo
uv sync --python 3.12 --frozen
docker build -t scientisttwo-worker:0.1 .
uv run scientisttwo doctor
uv run scientisttwo run examples/quickstart.json --runs-dir runs
```

The [example](examples/quickstart.json) generates a quadratic regression dataset
and compares established methods under fixed splits. It is a workflow example,
not a discovery claim. No API key, model account, benchmark download, GPU,
or LaTeX installation is needed for this offline example.

The run prints its directory. Use that directory's basename as `RUN_ID`:

```sh
uv run scientisttwo inspect RUN_ID --runs-dir runs
uv run scientisttwo audit RUN_ID --runs-dir runs
uv run scientisttwo resume RUN_ID --runs-dir runs
```

`audit` checks stored artifacts and re-executes the selected development
experiment. `audit --no-reexecute` checks stored evidence without that replay.
`--include-final` also checks frozen final evidence. A completed `resume` should
reuse committed work; an interrupted run continues only when its saved source,
runtime, and protocol still match. Preserve an unsuccessful campaign and inspect
its reported outcome before retrying.

For an existing named Docker context, pass `--context CONTEXT` to `doctor` and
`run`. The saved context is reused by `audit` and `resume`. Podman is also exposed
through `--runtime podman`; the release verification scope is recorded separately.

## What a campaign records

- `campaign.sqlite`: stage state, operation identities, decisions, and accounting.
- `artifacts/`: content-addressed protocols, code, observations, source evidence,
  reviews, and manuscript bundles.
- `work/`: experiment staging and recovery state.
- `report.md` and `summary.json`: convenient summaries; the sealed artifact
  references remain the evidence of record.

ScientistTwo delivers the manuscript and benchmark measurements after meta-review
and final reference and method checks. The separate pilot workflows retain their
own protected final evaluations.
An internal review decision is a workflow result, not external peer review or
publication acceptance. Scripted review scores measure neither writing quality
nor scientific merit.

## Additional tools

- [PaperOrchestra](docs/paperorchestra.md): inspect the included pinned engine and
  prepare its isolated PDF image, first with scripted agent responses. No second
  source checkout is required.
- [Adapter diagnostics](docs/live.md) support Codex, OpenAI, Anthropic/Claude, or a
  [custom compatible endpoint](docs/model-providers.md); freeze an explicit model, call limit, token stop
  threshold, experiment limit, and deadlines; execution requires `--allow-live`.
- [Benchmark adapters](docs/benchmarks.md): inspect the 13-slot testbed and its
  preparation and evaluation boundaries. Adapter availability does not establish
  complete benchmark validation.
- [Architecture](docs/architecture.md) and [paper fidelity](docs/fidelity.md):
  inspect the mechanisms, adaptations, and unsupported claims.

## Development and citation

See [CONTRIBUTING.md](CONTRIBUTING.md) for local checks and evidence requirements.
When using this implementation, cite the exact repository revision and identify
it as Open-ScientistTwo. Cite the [ScientistTwo paper](https://arxiv.org/abs/2609.19644)
separately for the original method; [CITATION.cff](CITATION.cff) records both.
The implementation builds on MIT-licensed work by the
[Open-ScientistTwo contributors](https://github.com/duyvuleo/Open-ScientistTwo).
Their original [copyright and license](LICENSE) are retained.
The bundled PaperOrchestra engine and templates retain their upstream licenses;
see [third-party notices](THIRD_PARTY_NOTICES.md) for the file-specific terms and
attribution. Benchmark inputs retain their own upstream terms.
