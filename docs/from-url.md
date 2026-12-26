# Start a ScientistTwo study from one paper URL

After one-time machine setup, the only research input is the publication URL.

```sh
uv run --frozen scientisttwo from-url "$PAPER_URL"
```

Use a public paper whose original supervised experiment can run in your
local worker. The controller retrieves the paper, identifies the published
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
The worker must already contain the required libraries.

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
   complete number on the supplied PDF pages, converts supported percentages
   to fractions, and checks every proposed cell with the production scorer.
   A separate model call checks source identity, completeness, leakage and
   feasibility. Failed checks can lead to a corrected plan within the
   allowance. Missing evidence stops preparation. There is no fallback to
   invented labels, replacement splits or a simpler benchmark.
3. **Freeze the inputs.** The controller builds the
   [benchmark grid](benchmark-grid.md) and the native, development, problem
   and study manifests. Every public input and answer file is hashed.
   Test answers stay in the scoring tree. The initial local script describes
   the submission format. The research baseline coder reconstructs the
   published method from the supplied source.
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

- The built-in trusted grid scorer supports supervised classification and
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
- Only public HTTPS downloads are supported. The planner may follow
  observed links and request public paths on GitHub, Hugging Face, UCI
  and Zenodo. A source must fit the 64 MiB download limit. Preparation
  allows 32 fetches, 256 MiB of fetched bytes, 256 MiB of expanded data,
  500,000 rows per table, up to 32 cells and two million total planned rows.
  The PDF limit is 250 pages and 800,000 extracted characters. Preparation
  uses at most ten planning rounds and twelve model calls, including
  verification. Its measured calls, tokens and elapsed preparation time
  reduce the study allowance.
- A single cell screens on a deterministic subset of original test rows
  with unchanged training inputs. Multiple cells screen on the first cell.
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
| `study.json` | Validated live manifest with remaining allowances |
| `campaign/report.md` | Research results and links to available manuscript artifacts |

A fresh URL invocation creates a new study. It never overwrites a previous
run or retries a model call of uncertain cost. For an interrupted campaign
that already has `campaign/campaign.sqlite`, use the existing
[resume and verification commands](scientisttwo.md) with its original
implementation. A stopped preparation has no resumable live campaign.
