# ScientistTwo with Codex max

This profile reuses the research-v2 controller and [PaperOrchestra](paperorchestra.md).
Use it for **one research problem** or evaluate a collection of prepared inputs.
All internal agents use the same Codex model with `model_reasoning_effort="max"`.
OpenAlex and Semantic Scholar provide the default literature search. The separate [Stanford evaluator](stanford.md)
requires explicit permission before sending a PDF to a third party.

[ScientistTwo v1](https://arxiv.org/abs/2609.19644v1) supplies the algorithm.
The authors used different models. We have the published ScholarPeer prompts.
The original ScientistTwo role prompts, some task parameters and historical
search snapshots remain unavailable. The scores here are independent results.

## Prepare a run

1. Prepare an isolated [native task or workspace](benchmarks.md) and a trusted
   development adapter. Supply the actual benchmark files, evaluator, dataset
   split, primary metric, constraints, seeds and score tolerances. The adapter
   must support reconstruction of the baseline. No paper's repository runs
   directly on the host.
2. Copy [the problem template](../examples/scientisttwo-problem.example.json)
   to a local file. It contains synthetic values. Insert the paper's title,
   URL, problem and method text, full-set reported value and table location.
   Match the evaluator units exactly. The URL is provenance, not a web loader.
   Leave `benchmark_id` null for an independent project. Set `review_cutoff`
   to the submission date, or omit it to freeze the UTC date at creation.
   The example has an illustrative historical date. Provide venue instructions
   and examples through `review_guidelines` and `review_examples` if available.
3. Install and authenticate a Codex CLI/model supporting max effort. Prepare
   the [pinned PDF compiler image](paperorchestra.md#prepare-the-pdf-container).
   Choose a [search provider](scholarpeer.md#choose-a-search-provider).
   Set `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` in the controller
   environment for the default `openalex_s2`. It queries arXiv and Crossref
   only when too few admissible papers are found. Select `browser` explicitly
   for [Codex Desktop](scholarpeer.md#codex-desktop-browser). Only use public
   topic keywords.
4. Set `CODEX_MODEL` and `SCIENTISTTWO_PDF_IMAGE` locally. The following example
   uses illustrative spending limits. Checking a manifest does not make a
   model call. Live execution consumes model quota, search quota and compute.
   Include successful history replays and matched controls in the budget.
   The general 30-experiment default can run out before drafting. The example
   reserves a higher ceiling explicitly.

```sh
uv run --frozen scientisttwo workflow profiles scientisttwo-codex-max

uv run --frozen scientisttwo live create native.json study.json \
  --paper-problem problem.json --development development.json \
  --model "$CODEX_MODEL" --compiler-image "$SCIENTISTTWO_PDF_IMAGE" \
  --max-calls 600 --max-experiments 240 --token-stop-threshold 8000000 \
  --seconds 345600 --call-seconds 600 --agent-output-retries 1

uv run --frozen scientisttwo live check study.json
uv run --frozen scientisttwo live run study.json runs/study \
  --allow-live --allow-literature-network
```

Include `--allow-stanford-upload` with `PAPERREVIEW_EMAIL` configured to send
the frozen PDF to the [Stanford review service](stanford.md) automatically.
For the Codex reconstruction, use `--allow-ade-upload` with the LandingAI and
Tavily keys instead. These flags also work on `live resume`. The reviewer has
a separate budget and cannot revise the paper.

The new profile is selected by `--paper-problem`. It requires research mode,
Codex, a token threshold, the upstream writing scope, a pinned compiler and
explicit literature access at runtime. The profile template is incomplete until
the problem and compiler are supplied. The separate `live-pilot` entry point
continues to use frozen literature. Never update an in-progress manifest to
change its implementation.

New studies use [outline-guided literature review](paperorchestra.md#literature-review-on-a-new-scientisttwo-draft)
for their first draft. This adds one accounted writing call before the section
writer. With browser discovery, respond to the writing queries before the later
ScholarPeer survey. To retain the earlier behavior, pass
`--paperorchestra-literature frozen` when creating the campaign.

## Codex workspace

[Appendix A.2](https://arxiv.org/pdf/2609.19644v1#page=30) separates the coding
harness from general judgments. In this fork both use Codex max. The local
ScientistTwo profile starts a fresh stdio MCP server for baseline reconstruction,
subset and full-set implementation and engineering, ablation and rebuttal coding,
specification and method checks, and draft enhancement. This includes
PaperOrchestra content and format revisions on an existing draft. General
planning, criticism, selection, initial prose and peer review use structured
responses. Standalone ScholarPeer performs no coding experiments.

Each specialist inspects a supplied file (`read_file` or `search_text`) and
submits a complete artifact with `stage_artifact`. For a rebuttal repeat, the
coder confirms the selected snapshot, unchanged command and exact fresh seeds.
The controller verifies all three before dispatch. The other tools list the
workspace and show diffs. Staged edits operate on a temporary copy of the
frozen inputs. The service checks the returned SHA-256 receipt and tool events
before accepting the proposal. Missing tool evidence stops the call. The
controller validates the typed response, applies edits and sends experiments
to the isolated runner. Models have no shell or direct access to the evaluator.
Use `live check` to inspect the configured harness and `summary.json` to
identify the campaign protocol. Synthetic tests are labeled separately.
Resume earlier studies with their pinned source and settings.

## Scientific decisions

| Stage | Controller behavior |
| --- | --- |
| Limitations and novelty | Up to 16 rounds. Seed generation retries duplicates and insufficiently novel proposals with feedback. The controller checks the publication window, deduplicates titles and retrieves verified abstracts. Each novelty assessment must cite two distinct accessible papers. Missing evidence blocks the run. |
| Initial and evolutionary search | Figure 9 shows an initial batch and four later rounds. The initial count defaults to two and can be set from one to four. Reserve four additional unused seeds. Each subsequent round takes the next seed and a hypothesis informed by previous successes and failures. Stop after four full-set successes. Zero successes terminate before drafting. |
| Evaluation | Reconstruct the baseline. Compare the subset to the measured reference. Compare the full set to the published value under the declared guardrails. Keep the reproduced full result separately. Allow up to two engineering refinements per stage. Screen successful measurements for compliance, including both baseline phases. Exhausted engineering attempts end as Bad. |
| Selection and ablation | The selector sees every eligible full-set success. Test component removals with matched execution. Only successful, accepted controls that lose performance on removal can support attribution. The critic must cite their IDs and exclude gains explained by generic tuning. Re-plan after a strictly better refinement. Allow one improvement attempt. |
| Draft and integrity | Use the pinned PaperOrchestra integration with its ICLR 2025 template. Re-execute all successful measurements in the manuscript ledger, including historical trials, with matching seeds, source, protocol and tolerances. Check cited scholarly records, task compliance and method/code alignment. Allow one correction for unresolved manuscript issues. |
| Peer review | Run [ScholarPeer v2](scholarpeer.md) with its Appendix G templates. Use 30–50 initial sources, three expansion passes, a domain history, a three-year baseline search and ten Q&A pairs. Each primary claim gets a separate novelty search. Technical questions use the submitted paper. The raw 1–10 score controls stopping. Below 8, pass the complete structured review to the planner and enhancer. Run screened supplementary experiments and revise before a new review. Allow up to two rebuttal cycles after the initial review. |
| Meta-review | Accept or refine the underlying method. The final reviewer receives the exact submission and last structured ScholarPeer report. Allow one improvement attempt. A strict gain satisfying the original guardrails triggers new ablations, drafting and review. Preserve the prior method and manuscript on a failed improvement. |
| Results | Parse the main comparison ten times, checking the quoted table against the measured values. Record the mean signed relative gain over the reproduced baseline. Freeze before protected grading. The internal 8-point threshold is not an acceptance decision. |
| Held-out review | Only after a successful freeze, evaluate the exact submission PDF separately through the authorized Stanford route. |

The initial count, discovery queries and venue filters, division of ten questions
between aspects, control support test, correction allowance, score tolerances
and code-review prompts are reconstruction choices. The ScholarPeer controller
and review scores are independent of the original authors' infrastructure.
The final protected evaluation is an additional safeguard. These checks cannot
prove novelty or causal attribution. An unsupported claim, missing citation or
unavailable service must not be counted as a successful reproduction.

## Inspect, resume and audit

```sh
uv run --frozen scientisttwo live inspect runs/study
uv run --frozen scientisttwo live resume runs/study --allow-live --allow-literature-network
uv run --frozen scientisttwo live audit runs/study
```

The [watcher](live.md#automatic-recovery) can stay attached in a second terminal
once the campaign starts. A normal scientific stop is terminal. Uncertain
billable operations, pending literature requests and final grading boundaries
need inspection. The original budget, run directory and deadline carry over.

```sh
uv run --frozen python scripts/watch_live_pilot.py runs/study \
  --paper --allow-live --allow-literature-network
```

Inspect `summary.json` and the content-addressed records referenced by its
`scientisttwo` section. A single run can end in `no_successful_idea`,
`unsupported_contribution`, or `development_improvement`. Blocked, interrupted
and budget-limited runs remain incomplete for the study. Failed executions that
leave no matched ablation evidence also remain incomplete. Offline audit
reconstructs the search schedule from committed trials and critic decisions,
checks the selector pool and verifies the paper and review supplied to each
meta-review.

## Single-node H100 study

The [ten 2026 research topics](h100-2026.ko.md) use one allocated H100 per
execution. The catalog includes the oral program, source paper, author commit,
chosen table cell, candidate parameter ranges and resource settings. The
proposed research questions and limits are independent design choices.

```sh
uv run --frozen scientisttwo workflow h100
uv run --frozen scientisttwo workflow h100 h100-emnlp26-01
uv run --frozen scientisttwo live create native.json study.json \
  --h100-topic h100-emnlp26-01 --development development.json \
  --model "$CODEX_MODEL" --compiler-image "$SCIENTISTTWO_PDF_IMAGE"
uv run --frozen scientisttwo live check study.json
```

Supply a prepared workspace with an explicit single device and matching metric
and direction. Its trusted adapter must supply the data, split, frozen sources,
scoring and any required secondary metrics. Pin the datasets and weights locally.
The preset fills missing development fields and raises the resource envelope in
the new manifest only. Check the cluster allocation before running. Separate
inference or scoring stages retain their own resource contracts. The campaign
deadline still limits every execution. Explicit live budget flags take precedence.

For manual configuration, `workflow h100 --output inputs` exports ten paper
inputs into a new directory. With `--paper-problem` instead of `--h100-topic`,
set your own budgets, workspace resources, seeds and metric constraints. The
summary infers the study from the IDs and rejects mixed rosters.

## Optional 107-paper evaluation

The 107 inputs are existing papers listed in [Appendix A.1, Tables 12–14](https://arxiv.org/pdf/2609.19644v1#page=28).
They are separate research problems. The code checks title fingerprints and
tracks coverage. It does not distribute the data, original repositories, or 107
ready-to-run development adapters.

```sh
uv run --script scripts/scientisttwo_roster.py scientisttwo-v1.pdf > roster.json
uv run --frozen scientisttwo workflow paper-summary runs/paper-* > coverage.json
```

Use the verified title and ID from the roster when preparing each original
task. Keep generated solutions out of the task context. Start each input with
its own frozen code and data, evaluator and budget. The summary refuses
duplicate IDs, synthetic runs and altered evidence. It reports mean and median
gains over successful tasks. It withholds the overall success rate until every
input has a scientific outcome.

The summary reads completed [Stanford reviews](stanford.md) automatically and
groups independent Codex estimates by calibration. Reported acceptance uses only
explicit decisions. To add separately obtained website results for other papers, pass `--held-out reviews.json` to `workflow paper-summary`. Supply an array
of objects with `benchmark_id`, `reviewer` equal to `Stanford Agentic Reviewer`,
the submission's `pdf_sha256`, a numeric `score` and a boolean `accepted`.
The importer checks identity and duplicates. External ratings are supplied
observations, not independently authenticated service responses.

## Offline tests

```sh
uv run --frozen pytest -q tests/test_scientisttwo_v1.py tests/test_paper_*.py tests/test_openalex_s2.py tests/test_scholarpeer.py tests/test_browser_search.py tests/test_vertex_search.py tests/test_stanford.py tests/test_watch_live_pilot.py
```

These tests exercise controller logic and the bundled writing pipeline. The
model, search, training container and PDF compiler are test doubles. No measured
benchmark outcome or acceptance rate follows from the test results.
