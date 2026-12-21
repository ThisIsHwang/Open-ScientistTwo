# Bundled PaperOrchestra writer

[ScientistTwo §3.5 and Appendix A.2](https://arxiv.org/html/2609.19644v1)
call for a PaperOrchestra draft in ICLR 2025 format. `scientisttwo live create`
configures this writer and requires a PDF compiler image. See
[Prepare a run](scientisttwo.md#prepare-a-run) for a complete campaign.

## Source and adaptation

The bundle uses [Google Research's public PaperOrchestra implementation](https://github.com/google-research/paper-orchestra/tree/ca1b3fa01c2970fc7cda32d16245db38d57b3f56)
at revision `ca1b3fa01c2970fc7cda32d16245db38d57b3f56`. The
[source manifest](../src/scientisttwo/_vendor/paperorchestra/PROVENANCE.json)
lists 21 files, including the agents, internal reviewer, prompts, plotting
helpers, template and license. The runtime verifies file hashes before use.
The Python distribution includes these files. See the
[third-party notices](../THIRD_PARTY_NOTICES.md) for license and template terms.

This integration routes model requests to Codex max, discovery to OpenAlex
and Semantic Scholar, and PDF and plot execution to isolated containers. It
supplies the experimental ledger and bibliography. The staged ICLR template
adds `booktabs` when necessary to support the table commands requested by the
pinned section prompt. `template-compatibility.json` records the source and
staged digests. The upstream template stays unchanged.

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
   The branches share one model dispatch thread and one budget. The controller
   publishes the combined plan only after both branches succeed. Interactive
   providers retain a sequential handoff.
2. `HybridLiteratureAgent` extracts exploratory queries and targeted citation
   hints. The [upstream search agent](https://github.com/google-research/paper-orchestra/blob/ca1b3fa01c2970fc7cda32d16245db38d57b3f56/methods/agents/literature_review_agent.py#L426-L460)
   requests 10–15 papers per exploratory query and one per specific hint. The
   outline targets 10–20 sources for the Introduction and 30–50 for Related
   Work. These are discovery goals. A registry with no verified scholarly
   abstracts blocks writing.
3. Following [PaperOrchestra Appendix C](https://arxiv.org/html/2604.05018v2#A3),
   up to ten workers pool candidate pages from OpenAlex. The controller
   deduplicates requests, accounts for them before dispatch and applies the
   provider interval. Actual concurrency depends on response times. Once this
   phase completes, Semantic Scholar queries run in outline order at most
   once per second across endpoints. The writer prefers verified Semantic Scholar hits. When the list falls short,
   it looks up OpenAlex titles on Semantic Scholar and ranks the first three
   matches using the [upstream year bonus and threshold](https://github.com/google-research/paper-orchestra/blob/ca1b3fa01c2970fc7cda32d16245db38d57b3f56/utils/scholar_utils.py#L61-L97).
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

The live operations log records dispatch order. The runtime transcript presents
the branches in a fixed order for replay. The `parallel_synthesis` field binds
the literature call, evidence and section summary to that transcript.

## Long responses

The outline instruction gives a soft length target and retains the full
planning schema. A live initial draft can copy unchanged sections from the
exact TeX supplied in that call. The model may emit a short digest reference
on a line of its own for each unchanged section. New or edited sections still
require complete text. The transport reconstructs the document before either
the TeX parser or the formatting agent consumes it. The model receipt keeps
the original answer and the runtime records digests of the source sections
and both versions of the response. Audits recompute the expansion. Revisions
through the coding workspace keep their full staged artifact.

## Write-up attempts

The [PaperOrchestra driver](https://github.com/google-research/paper-orchestra/blob/ca1b3fa01c2970fc7cda32d16245db38d57b3f56/methods/paper_writer_with_plotting.py#L257-L265)
permits three attempts in total. Ordinary writer exceptions restart the initial
draft at the outline. These include malformed generations, errors processing
completed responses and confirmed TeX compilation failures. Each new attempt
has its own operation keys and must fit the remaining budget. Failed attempts
retain their error trace, receipts and costs. The next attempt starts from
the original source selection. Unknown dispatch results, insufficient retrieval
evidence, infrastructure failures, authorization or integrity errors and
exhausted budgets stop the attempt without automatic resubmission. A later
manuscript correction uses the direct enhancer path below.

## Figures and revisions

A live outline supplies a `plotting_plan` array. The outline agent decides
which figures support the paper and may return an empty array. A revision may
introduce the first figure or remove the last one. The pinned
[plotting agent](https://github.com/google-research/paper-orchestra/blob/ca1b3fa01c2970fc7cda32d16245db38d57b3f56/methods/agents/plotting_agent.py)
uses the PaperBanana prompts for planning, styling, rendering, critique and
captioning. The integration implements the service calls and allows up to
three figure critique rounds. Each figure has a stable ID and a declared
source in the research idea, experimental log or both.

As in [the upstream plotting driver](https://github.com/google-research/paper-orchestra/blob/ca1b3fa01c2970fc7cda32d16245db38d57b3f56/methods/agents/plotting_agent.py#L225-L240),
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
Poppler and Matplotlib into one image. Set `SCIENTISTTWO_PYTHON_BASE` to an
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
worker. Rebuild older PDF images that lack Matplotlib or supply a separate
plotting image. PDF execution disables network access and TeX shell escape.
Missing compiler tools fail the operation. The host does not compile TeX.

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

To inspect or use a local checkout of the pinned revision, supply
`--paperorchestra-root PATH` to `live create` or `--upstream PATH` to
`paperorchestra run`. Both routes verify the same file hashes.
