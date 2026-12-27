# Start a ScientistTwo study from one paper URL

After one-time machine setup, the only research input is the publication URL.

```sh
uv run --frozen scientisttwo from-url "$PAPER_URL"
```

Use a public paper whose experiment can run offline on the selected worker. The controller retrieves the paper, identifies the published
comparison, acquires the original data, checks the proposed protocol, and
starts the existing [ScientistTwo workflow](scientisttwo.md). A blocked
study records the reason. A valid search can end without a manuscript.

## Try paper extraction without authorization

```sh
uv sync --frozen --python 3.12
uv run --frozen scientisttwo from-url https://arxiv.org/abs/2609.19644v1 --inspect-only
```

This example reads the technical report itself. It does not attempt to
reproduce its 107 studies. Inspection retrieves the public article and saves
the PDF, text, links and SHA-256 locally. It does not start a model,
experiment, or literature search. The output path is printed at startup.

## Run the appendix

Choose an original paper from the [107-paper list](appendix-papers.md).
The catalog includes 38 NeurIPS papers, 5 ICLR papers and 64 ICML papers.
The following commands list the catalog offline and inspect the ICML paper
*Incremental BPE Tokenization* using its OpenReview URL.

```sh
uv run --frozen scientisttwo url-papers
uv run --frozen scientisttwo from-url 'https://openreview.net/forum?id=ZbWgrDzCQo' --inspect-only
```

For an individual study, omit `--inspect-only` after setup. Known OpenReview,
event and proceedings links resolve to the conference publication. The PDF title
must match the specified study. A matching title on an alternate PDF, including
an arXiv preprint, can also identify the paper. The status records the benchmark
ID and whether the PDF matches the catalog digest. The actual downloaded PDF
determines the evidence used in a run.

**The report URL with `--appendix` selects all 107 originals.** To inspect the
source files without model calls, use the following command. It downloads every
paper into its own directory.

```sh
uv run --frozen scientisttwo from-url https://arxiv.org/abs/2609.19644v1 --appendix --inspect-only
```

After setup, the following command **starts up to 107 separate live campaigns**.
Each gets the full per-URL allowance. At 360 calls per paper this permits up to
38,520 model calls. Storage and computation also accumulate across papers.

```sh
uv run --frozen scientisttwo from-url https://arxiv.org/abs/2609.19644v1 --appendix
```

The controller works sequentially and saves `appendix.json` after each paper.
A blocked paper stays in the report and the next study can proceed. A shared
preflight error or an interruption stops the batch. A nonzero exit at the
end indicates blocked studies. Inspect each status and scientific outcome
separately. A completed study may find no improvement. To avoid repeat charges,
retry individual papers by URL or resume an existing live campaign.

## Set up one trusted machine

1. Authenticate the local Codex CLI for the [paper profile](scientisttwo.md#prepare-a-run).
   Enable Docker and build or select compatible local workers. The
   [PDF and plotting worker](paperorchestra.md#prepare-the-pdf-container)
   uses the tag `scientisttwo-paperorchestra:local`. For a CPU experiment
   image with the tabular dependencies, run
   `docker build -t scientisttwo-native:local native-runtime`.
2. Set `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` for the default
   search provider. For keyless arXiv and Crossref search instead, explicitly
   add `--search public` at setup. Provider availability and usage limits
   still apply.
3. Choose budgets and authorize **future invocations** of this command on
   this machine. Each new URL run has its own allowance. The following
   example permits up to 360 model calls, 180 experiments and 12 hours per
   study. The token setting stops new calls after observed usage reaches
   the threshold. An in-flight call can exceed it. Model calls and search
   services can incur charges.

```sh
uv run --frozen scientisttwo url-setup \
  --allow-live --allow-literature-network \
  --max-calls 360 --max-experiments 180 --seconds 43200 \
  --token-stop-threshold 6000000
```

Select existing image tags or IDs with `--image` and `--compiler-image`
or the `SCIENTISTTWO_WORKER_IMAGE` and `SCIENTISTTWO_PDF_IMAGE` environment
variables. Setup resolves both to local digests and probes dependencies in
unprivileged, network-disabled containers without data mounts. It makes
no model calls. The default worker allocation is one CPU, 2048 MiB,
1800 seconds per experiment and no GPU. Adjust `--cpus`, `--memory-mb`,
`--experiment-seconds` and, for an allocated GPU, `--gpus device=0`.
The worker must contain the libraries the paper needs. A CPU image with
scikit-learn alone cannot reproduce a GPU kernel or a vision-language model.
Select a compatible image and GPU allocation for such workloads. Set
`--grading-seconds` for the per-cell scoring limit (default 300) and
`--asset-mb` for the total raw data and weight download allowance per
study (default 4096 MiB on new setups, 256 MiB on existing profiles that
omit this field). Allow additional disk space for input preparation, the
two evaluation partitions and sealed trial outputs.

Setup writes a private user profile at `~/.config/scientisttwo/from-url.json`.
It stores no keys. To change it, repeat setup. To withdraw authorization,
run `uv run --frozen scientisttwo url-setup --revoke`. This prevents new URL
launches and leaves active studies and existing evidence intact.
The ordinary `live` commands keep their separate permission checks.

## What happens during a run

1. **Read the source.** Use HTTPS arXiv abstract, HTML or PDF links, ACL
   Anthology paper links, OpenReview forum links, GitHub PDF files, direct PDFs or a landing
   page with an unambiguous PDF link. Versioned arXiv links retain their
   version. The PDF needs extractable text. Scanned, encrypted or ambiguous
   documents stop before planning.
2. **Recover the experiment.** A bounded Codex planner can request public
   repository trees, documentation and data. It selects the original
   method, result row and column, evaluation units, splits, metrics, seeds
   and aggregation. The controller looks for the title, cited passages and
   complete published value, converts supported percentages to fractions,
   and checks every proposed cell with the production scorer. For a figure,
   the planner can use an exact labelled result or a result file from a
   paper-linked source. The verifier checks correspondence to the figure.
   Estimating a score from axis ticks is prohibited.
   A separate model call checks source identity, completeness, leakage and
   feasibility. Failed checks can lead to a corrected plan within the
   allowance. Missing evidence stops preparation. There is no fallback to
   invented labels, replacement splits or a simpler benchmark.
3. **Freeze the inputs.** The controller builds the
   [benchmark grid](benchmark-grid.md) and the native, development, problem
   and study manifests. Every public input and answer file is hashed.
   Test answers stay in the scoring tree. The research baseline coder
   reconstructs the published method using the supplied source and starter
   implementation.
4. **Run research.** The same `live check` and research controller handle
   screening, full experiments, evolution, component ablations, PaperOrchestra,
   ScholarPeer, rebuttals and meta-review. The controller runs post-hoc
   score replay for a completed improvement and audits completed campaigns.
   This command does not submit manuscripts or authorize external review.

[ScientistTwo v1 Table 1](https://arxiv.org/html/2609.19644v1#S3) compares
subset ideas with the reproduced baseline and full-set ideas with the
original published result. No user-entered target or extra margin is
needed. This implementation requires a strictly favorable primary change
in the metric's direction and a favorable critic decision. Secondary
metrics accompany the comparison. Ablation and integrity checks can reject
an apparent gain. See [Appendix B](https://arxiv.org/html/2609.19644v1#A2)
and the [reproduction limits](fidelity.md). Automatic URL preparation,
the numerical veto and its precise scope are implementation choices.

## Supported inputs and limits

### Paper-specific scoring

For structured outputs the planner writes a data builder, a reference
implementation and an independent scoring function. This is generated per
study. The catalog contains no preset scores or reusable claims of success.
A separate model call checks the code, source alignment, data separation,
feasibility and controls before the builder runs.

- Inputs can include arrays, archives, model weights, multimodal data or a
  generator defined in the publication. The controller downloads and hashes
  opaque assets. The unprivileged builder sees only the requested files. It
  creates separate public inputs and private scoring data with the original
  split and case count. Downloaded repositories are never imported on the host.
- The protocol runs in a pinned Docker image with no network and read-only
  inputs. It must distinguish a known better control from a worse control on
  the screening and full evaluations. These checks do not establish that a
  generated evaluator is scientifically correct.
- The experiment writes one raw observation per requested ID in
  `predictions.jsonl`, optionally referencing `payload.bin`. For example,
  a routing solver can return the routes, and the grader can reject infeasible
  routes and recompute distance. A fresh container receives the original
  inputs, private references and sealed output files for scoring. Replay
  checks the exact metric set and original cell and seed assignments.
- The protocol supports up to 128 cells, ten million cases per cell and 20
  metrics. Single-cell screening selects an ordered prefix of the original
  case IDs. The grader must check all requested IDs. Multi-cell screening
  uses the first cell. Scores aggregate by mean or weighted mean across
  cells and mean across seeds. Complex joint metrics belong in one cell.
  End-to-end runtime can use the recorded launch duration. Kernel timing,
  memory metrics and external judges require independently verifiable
  measurements in the chosen environment.

### Tabular scoring

- The built-in grid scorer supports supervised classification and
  regression on row records, including text. Supported metrics are accuracy,
  balanced accuracy, macro F1, binary F1/Dice, binary ROC AUC, log loss,
  RMSE, MSE, MAE, R² and SMAPE. Use a mean or positive weighted mean across
  compatible cells and an arithmetic mean across seeds. Probability outputs
  have a single scoring contract.
- Use original CSV, TSV, JSON arrays, named JSON arrays, JSONL or single-label
  fastText data. Gzip and individual ZIP or TAR members are supported. Splits may
  be separate tables or original tags in a shared table. Separate test
  label files need ordered matching identifiers. The candidate sees only
  the permitted columns. The loader never executes downloaded repositories.

### Common limits

- Only public HTTPS downloads are supported. The planner may follow
  observed links and request public paths on GitHub, Hugging Face, UCI
  and Zenodo. The planner can inspect public [Hugging Face repository
  metadata](https://huggingface.co/docs/hub/api) and GitHub trees to locate
  splits, tokenizer files and weights at a particular revision. Ordinary\n  documents and tables have a 64 MiB per-file limit
  and a 256 MiB combined limit. Catalog PDFs can be up to 128 MiB. Raw
  assets stream to disk against the separate asset budget. Unpacked
  tabular data is limited to 256 MiB, 500,000 rows per table, 32 cells
  and two million total planned rows. The PDF limit is 250 pages and
  800,000 extracted characters. Preparation
  uses at most ten planning rounds and twelve model calls, including
  verification. Its measured calls, tokens and elapsed preparation time
  reduce the study allowance.
- Tabular screening uses a deterministic subset of original test rows
  with unchanged training inputs for a single cell, or the first of multiple cells.
  If the paper does not specify seed IDs, the planner is instructed to
  disclose local seeds and preserve the reported repeat count. The
  controller never resplits a dataset to create a full evaluation.
- Gated datasets, unsupported formats or metrics, unavailable model weights
  and custom simulators can prevent URL preparation. Use
  [manual preparation](benchmark-grid.md) when a different trusted
  integration is required. Model review and digests cannot establish
  scientific equivalence, data licensing or benchmark authenticity.
  Use only public content that can be shared with the configured services.
  PDF text, links, documentation, column metadata and study proposals can
  enter model prompts. Keep run directories private.

## Inspect a run

Use `--output PATH` for a fresh directory or accept `runs/paper-<id>`.
For model-assisted setup without starting experiments, add `--prepare-only`.
This consumes the setup calls and requires authorization.

| File | Contents |
| --- | --- |
| `status.json` | Stage, reason for a stop, or final scientific outcome |
| `paper.pdf`, `paper.json` | Retrieved source and page text |
| `preparation.json`, `catalog.json` | Call receipts and retrieved source descriptions |
| `public/provenance.json` | Source hashes, extracted design, verification decision and grid digest |
| `original/benchmark.json` | Frozen full and subset protocols |
| `original/cell-*/answers/protocol.py` | Reviewed custom builder and scorer, for program tasks only |
| `study.json` | Validated live manifest with remaining allowances |
| `campaign/report.md` | Research results and links to available manuscript artifacts |

A fresh URL invocation creates a new study. It never overwrites a previous
run or retries a model call of uncertain cost. For an interrupted campaign
that already has `campaign/campaign.sqlite`, use the existing
[resume and verification commands](scientisttwo.md) with its original
implementation. A stopped preparation has no resumable live campaign.
