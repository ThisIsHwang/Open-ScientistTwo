# Bundled PaperOrchestra writer

[ScientistTwo §3.5 and Appendix A.2](https://arxiv.org/html/2609.19644v1)
call for a PaperOrchestra draft in ICLR 2025 format. `scientisttwo live create`
configures this writer and requires a PDF compiler image. See
[Prepare a run](scientisttwo.md#prepare-a-run) for a complete campaign.

## Source and adaptation

The bundle uses [Google Research's public PaperOrchestra implementation](https://github.com/google-research/paper-orchestra/tree/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b)
at revision `4e3c0c0a9a8407653d751ca9f44e77dd7498e01b`. The
[source manifest](../src/scientisttwo/_vendor/paperorchestra/PROVENANCE.json)
lists 23 files, including the agents, internal reviewer, prompts, plotting
helpers, template and license. The runtime verifies file hashes before use.
The Python distribution includes these files. See the
[third-party notices](../THIRD_PARTY_NOTICES.md) for license and template terms.

For a new default research draft, the runtime loads the verified
[`write_single_paper` function](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/paper_writer_with_plotting.py#L36-L265)
and the upstream response parsers from their original source. Only reviewed
definitions execute. The provider SDKs and batch CLI stay outside the process.
The research idea uses `idea_sparse.md`, as in the upstream batch entry point.
The controller supplies a frozen experiment log, bibliography and receipts.
Local Codex uses `gpt-6.3-astra` at `high` for authoring. The base model
reviews the manuscript and checks page layout at `max`. The per-call logs
record both model and effort. OpenAlex and Semantic Scholar handle
discovery. Plots and PDF operations run in isolated containers.

### Inputs to the writing agents

ScientistTwo v2 passes the pinned agent prompt and its original media to the
model. The prompt may already contain the experimental log, the idea and
the figure description. The transport retains the upstream role, response
kind, attachment checks, structured output schema and required tool routing.
Revisions retain their parent manuscript and reviewer feedback.

The controller saves the evidence inventory and method context in separate
audit receipts, bound to the upstream prompt digest. It does not append a
second measurement index, code excerpts, method context, paper contract,
or controller writing guidance to the agent input. The final auditor still
has access to the frozen evidence. Version 1 retains its older contract.
To change this boundary for a partially written study, use a separate child
from the verified pre-writing checkpoint. Preserve prior charges, deadlines
and receipts. A completion from a different input contract cannot be replayed
as an upstream-only response.

### Recovering at the writing boundary

For an already restored and locked controller, call
`controller.resume_paper_from_evidence(prefix, best, evidence)` with the
post-ablation method prefix, selected candidate and original observations.
Restore its trial history, baselines, sources, attribution, implementation
and remaining budget first. The controller pins the handoff, runs the
review and rebuttal loop and applies the same bounded method refinement
and rollback logic as an ordinary run. It calls `paper_final_review()` on
the retained submission after meta-review before recording `paper/result`.
Unresolved editorial limits block completion. The separate post-hoc
score replay remains an explicit evaluation operation.

### Template and writing budget

The original ICLR template is staged unchanged in `driver_template/`.
The driver copies it into the writing directory and populates it with the
literature sections. `template-compatibility.json` identifies the original
and staged bytes. The compiler can load `booktabs` for table rules and
provide missing glyphs for supported Cyrillic and math characters without
editing manuscript files. Ambiguous individual author names are grouped in
BibTeX to preserve the author list. Unrecognized characters can still cause
a TeX error.

The controller counts three known steps before starting a new draft (outline,
literature synthesis and section writing). Revisions start from the previous
manuscript and count the enhancement turn. Figure generation,
internal reviews and edits consume the shared budget as requested. This
preflight estimate cannot guarantee completion. For example, the nine-figure
test uses 68 writer calls. Archived workflows with a fixed allowance retain it.
New campaigns use three internal reviewers and allow up to three content
refinements. PaperOrchestra's internal reviews guide editing. The independent
[ScholarPeer assessment](scientisttwo.md#review-evidence-and-stopping)
provides the score that governs rebuttal. There is no additional editorial
critic between writing and ScholarPeer.

The enhancer identifies the manuscript by its recorded character range and
SHA-256 digest. Review text containing a source marker cannot substitute a
different draft. The workspace diff and compilation use a shared LaTeX parser
that rejects ambiguous manuscripts.

## Literature review on a new ScientistTwo draft

1. `OutlineAgent` plans the manuscript, figures and public search terms. The
   controller saves the outline before retrieval and uses the campaign's
   frozen publication cutoff. As in [PaperOrchestra §3](https://arxiv.org/html/2604.05018v2),
   the literature agent handles OpenAlex and Semantic Scholar discovery and
   writes the Introduction and Related Work alongside the [plotting agent](#figures-and-revisions).
   It uses a private staging directory and SQLite connection. The controller
   serves the synthesis request between figure calls or when the figures finish.
   The controller accounts for concurrent model calls against one budget. It
   publishes the combined plan only after both branches succeed. Interactive
   providers retain a sequential handoff.
2. `HybridLiteratureAgent` extracts exploratory queries and targeted citation
   hints. The [upstream search agent](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/agents/literature_review_agent.py#L426-L460)
   requests 10–15 papers per exploratory query and one per specific hint. The
   outline targets 10–20 sources for the Introduction and 30–50 for Related
   Work. These are discovery goals. A registry with no verified scholarly
   abstracts blocks writing.
3. Following [PaperOrchestra Appendix C](https://arxiv.org/html/2604.05018v2#A3),
   up to ten workers pool candidate pages from OpenAlex. The controller
   deduplicates requests, accounts for them before dispatch and applies the
   provider interval. OpenAlex permits three attempts by default, including
   empty results. The writer processes the candidate pages in recorded
   completion order. It looks up each public title on Semantic Scholar,
   compares up to three matches and applies the
   [upstream title score and year bonus](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/utils/scholar_utils.py#L61-L97).
   The winning score must exceed 70. Sparse searches can fall back to a topic
   query. Semantic Scholar requests share a rate limit across endpoints.
   A new entry needs a Semantic Scholar match, a DOI or arXiv ID, a date within
   the cutoff and a verified abstract. The controller deduplicates publication
   identifiers and normalized titles, then freezes the registry. The writer's
   search policy is separate from ScholarPeer's conference and arXiv filter.
4. The runtime restores the figures and verifies the committed literature
   response against the pinned prompt, ledger and resulting sections. Resuming
   a completed branch reuses its model receipts. The adapter accepts Introduction
   and Related Work edits, checks citation keys and keeps the controller's
   BibTeX file. `SectionWritingAgent` receives the amended outline, populated
   template, figure metadata and verified abstract excerpts.
5. The [PaperOrchestra paper](https://arxiv.org/html/2604.05018v2#A5.SS4)
   gives a 90% citation goal. The upstream prompt rounds the requested count
   down. `runtime-report.json` records both checks for the literature sections.
   Low coverage alone does not stop the run. Citation identity checks cannot
   establish whether the cited source supports every interpretation.

Outline discovery shares the campaign's request budget. The verified material
package has a 32,000,000-byte ceiling. Model context and token limits apply
separately. Inspect `runtime-report.json` for search operation keys, registered
sources, citation coverage and the `official_hybrid_literature_agent` stage.
`literature_agent_output/` contains the prepared TeX and updated outline.

The live operations log records dispatch order. After discovery, the driver
replays both completed branches on the thread that owns the database.
It verifies the outline, figure and synthesis receipts before section writing.
Replay makes no second paid call. The transcript orders figures before the
literature response. `plotting_results.json` pairs each PNG with its caption.
The driver's `time_breakdown.json` covers replay and subsequent work. Use the
operation log to measure the original calls. A standalone export from frozen
materials and an interactive provider can use a sequential handoff.

## Writer responses

The initial writer receives the full staged source. The runtime passes the
complete model response to the upstream parser. The outline controls length
and figure count through its original instructions. Later ScientistTwo
enhancements require one JSON worklog and one complete manuscript matching
the coding workspace preview. The verifier checks both against the recorded
reply and the compiled manuscript.

## Write-up attempts

The [PaperOrchestra driver](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/paper_writer_with_plotting.py#L257-L265)
permits three attempts in total. Ordinary writer exceptions restart the initial
draft at the outline. These include malformed generations, errors processing
completed responses and confirmed TeX compilation failures. Each new attempt
has its own operation keys and must fit the remaining budget. Failed attempts
retain their error trace, receipts and costs. The next attempt starts from
the original source selection. Unknown dispatch results, insufficient retrieval
evidence, infrastructure failures, authorization or integrity errors and
exhausted budgets stop the attempt without automatic resubmission. A later
manuscript correction uses the direct enhancer path below. The controller
owns the three attempts and records each failure once. An individual Codex
[transport retry](scientisttwo.md#local-codex-retries) repeats that request
within the current attempt.

During manuscript revision, a direct local Codex turn can complete successfully
and still return JSON that the pinned PaperOrchestra parser cannot read. For
eligible response-only turns, the controller asks again with the same prompt,
schema, reasoning effort and media. The original reply stays in its cache.
A `paperorchestra/parser-rejection/` receipt binds the parser, paid operation
and response to the next `/writer-retry/1` (or later) invocation. Each slot
allows at most three retries including transport retries and resumed attempts.
The runtime records one accepted reply for the slot. The campaign ledger
retains all calls and charges. A refusal, unverified dispatch or changed request
blocks regeneration.

## Figures and revisions

A live outline supplies a `plotting_plan` array. The outline agent decides
which figures support the paper and may return an empty array. A revision may
introduce the first figure or remove the last one. The pinned
[plotting agent](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/agents/plotting_agent.py)
uses the PaperBanana prompts for planning, styling, rendering, critique and
captioning. The integration implements the service calls and allows up to
three figure critique rounds. Each figure has a stable ID and a declared
source in the research idea, experimental log or both.

As in [the upstream plotting driver](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/agents/plotting_agent.py#L225-L240),
up to five figure workers process plans concurrently. Each runs the pinned
single-figure routine and has its own critique history. For direct local Codex,
the controller assigns log slots in plan order, dispatches up to five pending
model operations concurrently and waits for all replies before the next round.
Every dispatch counts toward the call ceiling. The receipt records which
figures were still running when the controller checked observed token usage.
The caption receipt identifies the final image even when another figure needs
more revisions. Missing outputs block the manuscript handoff.

Each figure has its own attachment directory and database connection. Shared
budgets, queues, external providers and ordered replay traces use sequential
model dispatch. The same applies when the remaining call allowance cannot
cover all pending requests.

- **Plots** use the [Codex workspace](scientisttwo.md#codex-workspace) to
  stage a Matplotlib program. The controller runs it in a network-disabled,
  read-only worker with a temporary workspace. Preview and execution take the
  same first fenced Python block or the plain program. The worker saves the
  current figure and fails if no figure exists. The PDF image built below
  includes Matplotlib. An optional
  `--paperorchestra-plot-image` accepts a separate pinned image with `python`,
  Matplotlib and `timeout` installed. A failed rendering can return to the
  figure critic for a revised description and another attempt.
- **Diagrams** use Codex's `image_generation` tool. The controller requires a
  single new PNG from the corresponding Codex thread, checks the image bounds
  and records its digest. A missing or invalid generation receipt stops the
  operation. The model must have image generation available.
- **Optional reference images and style guides** come from a local directory
  supplied with `--paperorchestra-reference-dir`. It can contain
  `data/PaperBananaBench/` and `style_guides/`. The controller fingerprints
  the reference pool and checks it again at execution. Without this input,
  the figure workflow proceeds without local examples or style files.

The final TeX must include the generated figures, and each PNG must match its
recorded digest. The runtime checks that an actual compilation produced the
final PDF from the authoritative TeX. `final_paper.tex` and `final_paper.pdf`
are preserved with their runtime report. The controller records the exact
submission and its measured inputs without asking another model to index prose.

A rebuttal or integrity correction starts from the previous TeX. It skips
initial outline generation, discovery and section writing. The Draft Enhancer
returns revised TeX and can update the plotting plan in the same tool session,
including adding, replacing or removing figures. Omitting the plan preserves the
prior one. The figure agents receive the feedback and revised source. The
compiler binds the revised manuscript and its new images to the resulting PDF. The
rebuttal revision returns directly to ScholarPeer. The retained submission
undergoes citation and method checks after meta-review. A final Writer correction
preserves the original reviewed PDF and has its own verification record. The initial internal ensemble and score gate apply only to a
fresh draft. A strictly improved replacement method starts a fresh
manuscript after its new ablation study.

## Prepare the PDF container

The [worker Dockerfile](../docker/paperorchestra/Dockerfile) builds TeX Live,
Matplotlib, PyMuPDF, pypdf, NumPy and OpenCV into one image. Set `SCIENTISTTWO_PYTHON_BASE` to an
official Python 3.12 patch-version `slim-bookworm` image reference with the
SHA-256 digest for your architecture. Set `SCIENTISTTWO_DEBIAN_SNAPSHOT` to a
Debian snapshot timestamp in `YYYYMMDDTHHMMSSZ` format. The build checks the
format of both inputs and needs network access.

```sh
docker build \
  --build-arg PYTHON_BASE="$SCIENTISTTWO_PYTHON_BASE" \
  --build-arg DEBIAN_SNAPSHOT="$SCIENTISTTWO_DEBIAN_SNAPSHOT" \
  -f docker/paperorchestra/Dockerfile \
  -t scientisttwo-paperorchestra:local .
export SCIENTISTTWO_PDF_IMAGE="$(docker image inspect scientisttwo-paperorchestra:local --format '{{.Id}}')"
```

Pass `--compiler-image "$SCIENTISTTWO_PDF_IMAGE"` to `live create`. For a named
Docker context, use the same context for building, inspecting and running the
worker. Rebuild older images before creating a new study. Page text uses
PyMuPDF with a pypdf fallback for short or unreadable text. The layout reviewer
receives `grid_1.png`, `grid_2.png` and subsequent 2×2 grids of four pages at
scale 2, with blank padding on the last grid. Old images missing the pinned
readers fail with a rebuild instruction.

The PDF worker disables network access and TeX shell escape. Unlike the
[upstream compiler](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/utils/pdf_utils.py#L169-L225),
it runs BibTeX only when the auxiliary file declares a database and rejects
failed compiler commands even if a partial PDF exists. The host does not
compile TeX.

## Write from already frozen evidence

The standalone command works with [provided materials](../examples/paperorchestra/README.md),
including their references and figures. It uses scripted responses by default
and runs the PDF container. It does not train a model, recompute the example's
aggregate metrics, initiate ScholarPeer or promote a research method.

```sh
uv run --frozen scientisttwo paperorchestra run \
  --materials examples/paperorchestra/materials \
  --output runs/frozen-writing-example \
  --compiler-image "$SCIENTISTTWO_PDF_IMAGE"
uv run --frozen scientisttwo paperorchestra inspect runs/frozen-writing-example
uv run --frozen scientisttwo paperorchestra audit runs/frozen-writing-example
```

A completed output is checked before reuse. Preserve partial output and choose
a new destination for a separate attempt. For authorized live standalone
writing, add `--backend codex --model gpt-6.3-astra --allow-live` and set
`--max-calls`, `--max-tokens` and `--timeout-seconds` for that command. Its
budgets are independent of a research campaign. A completed call can cross the
observed-token threshold.

Standalone Codex calls can run for up to 6,000 seconds each. Use
`--call-timeout-seconds` to set a shorter limit. The entire run, including
PDF work, defaults to 14,400 seconds and cannot exceed that duration.
Each call gets at most the remaining run time. The isolated PDF worker
keeps its own shorter per-operation limit. Both Codex timeouts are part
of the saved request. To reuse a receipt from before the per-call option,
specify `--call-timeout-seconds 180` and the original `--timeout-seconds`.
All other inputs and source hashes must still match.

To inspect or use a local checkout of the pinned revision, supply
`--paperorchestra-root PATH` to `live create` or `--upstream PATH` to
`paperorchestra run`. Both routes verify the same file hashes.
