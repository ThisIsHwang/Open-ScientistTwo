# Bundled PaperOrchestra writer

Open-ScientistTwo includes the files needed for an adapted, bounded
[PaperOrchestra writing engine](https://github.com/google-research/paper-orchestra/tree/ca1b3fa01c2970fc7cda32d16245db38d57b3f56)
at revision `ca1b3fa01c2970fc7cda32d16245db38d57b3f56`. Selecting the
`paperorchestra` writer uses this bundle by default. A second checkout is not
required.

The bundle contains 19 hash-locked upstream files covering the selected writing
agents, internal reviewer, prompts, utilities, templates, and upstream license.
It is shipped in the source tree and Python distribution. The integration
verifies the file hashes before use and adapts model calls and PDF operations
to bounded services. The upstream frontend, SDK clients, and plotting pipeline
remain outside this bundle. See [third-party notices](../THIRD_PARTY_NOTICES.md) for
Apache-2.0 attribution and file-specific template terms.

Scripted responses or explicitly enabled live calls supply the agent outputs.
PaperOrchestra's internal reviewer is not ScholarPeer. The default offline
quickstart retains the canonical writer; selecting PaperOrchestra additionally
requires the PDF container below.

## Literature review on a new ScientistTwo draft

New `scientisttwo-codex-max` studies use `--paperorchestra-literature hybrid`
by default. The initial writer runs these steps in order.

1. OutlineAgent plans the paper and public search terms. The controller commits
   this response before searching. It uses the paper's review cutoff.
2. HybridLiteratureAgent supplies the search tasks. The controller runs up to
   eight distinct searches, using the campaign's selected provider, cutoff,
   request budget and existing literature authorization. The browser provider
   can pause for [desktop selections](scholarpeer.md#codex-desktop-browser).
   The adapter passes topic terms and keeps the experimental log local to
   the writer. There is no direct Gemini or Semantic Scholar client.
3. The controller registers up to four sources per query and sixteen in total.
   It requires a retrieved scholarly record with an arXiv ID or DOI and recorded
   abstract passages. It freezes the expanded source list and checks that every
   experimental entry matches the outline snapshot. Empty results stop the draft
   with an evidence error. A missing abstract is never filled by the model.
4. HybridLiteratureAgent uses the pinned synthesis prompt to write Introduction
   and Related Work. The adapter accepts only those sections, checks cited keys
   against the registry, and retains the controller's BibTeX file. SectionWritingAgent
   receives the updated outline, populated template and verified abstract excerpts.
   Abstracts support a limited literature comparison. The researcher must still
   check whether each citation supports the corresponding claim.
5. Content refinement, PDF compilation, integrity checks and the independent
   ScholarPeer review follow. Revisions of an existing manuscript start from
   its saved TeX and skip initial discovery.

The literature synthesis uses one model call from the existing writer budget.
The runtime counts the original outline once, including when resuming from a
desktop pause. Inspect `runtime-report.json` for the provider, query receipt
keys, citation registry and the `official_hybrid_literature_agent` stage.
The prepared TeX and updated outline are in `literature_agent_output/`.

Select `--paperorchestra-literature frozen` at creation to use the existing
library without a separate literature call. Standalone exports and offline
workflows continue to use supplied sources. Resume existing campaigns with
the implementation recorded in their manifests.

## Prepare the PDF container

The [PDF Dockerfile](../docker/paperorchestra/Dockerfile) requires two explicit
build inputs: an official Python 3.12 patch-version `slim-bookworm` image pinned
by SHA-256 digest for your architecture, and a Debian snapshot timestamp. Set
`SCIENTISTTWO_PYTHON_BASE` to that complete image reference and
`SCIENTISTTWO_DEBIAN_SNAPSHOT` to the chosen `YYYYMMDDTHHMMSSZ` snapshot. These
values must be real pins; mutable tags and placeholders are rejected.

```sh
docker build \
  --build-arg PYTHON_BASE="$SCIENTISTTWO_PYTHON_BASE" \
  --build-arg DEBIAN_SNAPSHOT="$SCIENTISTTWO_DEBIAN_SNAPSHOT" \
  -f docker/paperorchestra/Dockerfile \
  -t scientisttwo-paperorchestra:local .
export SCIENTISTTWO_PDF_IMAGE="$(docker image inspect scientisttwo-paperorchestra:local --format '{{.Id}}')"
```

The build needs network access. Execution uses the resulting immutable image
identity, disables network and TeX shell escape, and applies resource and artifact
limits. Missing PDF tools cause an explicit failure; there is no host compiler
fallback. For a named Docker context, use the same `--context CONTEXT` for build,
image inspection, and the campaign.

## Run the controller with scripted writing agents

Prepare the CPU worker using the [quickstart](../README.md#start-with-the-cpu-example),
then run:

```sh
uv run scientisttwo run examples/quickstart.json \
  --writer-backend paperorchestra \
  --max-prompt-chars 1000000 \
  --compiler-image "$SCIENTISTTWO_PDF_IMAGE" --require-pdf
uv run scientisttwo inspect RUN_ID
uv run scientisttwo audit RUN_ID
uv run scientisttwo resume RUN_ID
```

Use the emitted directory basename for `RUN_ID`. Experiments and PDF operations
are real container executions; all agent responses remain scripted and make zero
live model calls. Completion depends on the saved controller status and audit,
not on the mere existence of a PDF.

The example explicitly raises the frozen input-character ceiling from the
default 200,000 to 1,000,000 because writing receives a larger evidence and
manuscript context. This bounds serialized agent input; it is not a model-token
budget or an output-size limit. The example still makes zero live model calls.
Resume retains the saved ceiling.

The controller owns scientific decisions and experiment scheduling. The writer
receives frozen development evidence and preserves its authoritative LaTeX/PDF
through revisions. A source index connects manuscript claims to recorded
evidence. Final results enter only after method freeze. Writing, binding, and
PDF operations share campaign accounting. See [validation status](validation.md)
for the distinction between historical completion and current-source evidence.

## Write from already frozen evidence

The separate command below does not run experiments or assess acceptance by the
research controller. Its default backend is `fixture`:

```sh
uv run scientisttwo paperorchestra run \
  --materials examples/paperorchestra/materials \
  --output runs/frozen-writing-example \
  --compiler-image "$SCIENTISTTWO_PDF_IMAGE"
uv run scientisttwo paperorchestra inspect runs/frozen-writing-example
uv run scientisttwo paperorchestra audit runs/frozen-writing-example
```

The [included materials](../examples/paperorchestra/README.md) are a historical,
nonfinal aggregate-evidence fixture. This command does not recompute its metrics.
A completed output is verified and reused. Preserve a partial output and choose
a new destination for a separately authorized attempt.

For live writing, explicitly add `--backend codex --model MODEL --allow-live`,
along with `--max-calls`, `--max-tokens`, and `--timeout-seconds`. Token limits
stop before the next call using observed usage; the final completed call can
cross the threshold. A small budget can end without a complete manuscript.
See [live execution](live.md) before making model calls.

## Advanced: use an external pinned checkout

For source inspection or an explicitly selected external copy, obtain the same
revision in a new directory:

```sh
mkdir -p .upstream
git clone https://github.com/google-research/paper-orchestra.git .upstream/paper-orchestra
git -C .upstream/paper-orchestra checkout --detach ca1b3fa01c2970fc7cda32d16245db38d57b3f56
export SCIENTISTTWO_PAPERORCHESTRA_ROOT="$PWD/.upstream/paper-orchestra"
```

Add `--paperorchestra-root "$SCIENTISTTWO_PAPERORCHESTRA_ROOT"` to controller
`run`, or `--upstream "$SCIENTISTTWO_PAPERORCHESTRA_ROOT"` to standalone
`paperorchestra run`. These explicit overrides remain subject to the same
locked file hashes. Keep the external copy unchanged; changing a source file
does not bypass the pin. The integration does not require the entire upstream
dependency stack.
