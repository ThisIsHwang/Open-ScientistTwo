# ScholarPeer with Codex max

The [ScientistTwo paper profile](scientisttwo.md) runs this reviewer after
each manuscript integrity check. The reviewer also works on a single paper.
Its model calls use the repository's restricted Codex backend with
`model_reasoning_effort="max"`. Each job must have an explicit model.

## Choose a search provider

Set `search_provider` in the paper problem or standalone input before creating
a run. The setting, submission date and other inputs are frozen. The code never
switches providers if a service fails or credits run out.

| Value | Search sources | What you need |
| --- | --- | --- |
| `vertex_google` (default) | [Vertex Google Search](https://docs.cloud.google.com/gemini/platform/models/tools/grounding/grounding-with-google-search) as in [ScholarPeer Appendix C](https://arxiv.org/pdf/2601.22638v2#page=15). The tool supplies candidate links. arXiv and official proceedings provide the text. | `VERTEX_API_KEY` for express mode, or `GOOGLE_CLOUD_PROJECT` with OAuth. |
| `google_scholar` | Google Scholar via the dedicated [Serper](https://serper.dev/) `/scholar` endpoint. Scholar result order, arXiv abstracts where resolvable and dated scholarly snippets. | `SERPER_API_KEY` in the controller environment. Searches can consume credits. |
| `google` | General Google Search via Serper `/search`, arXiv metadata and selected conference proceedings. Serper ranks the results. | `SERPER_API_KEY` |
| `public` | [arXiv](https://info.arxiv.org/help/api/tou.html) and [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/) directly | No search key. Public rate limits apply. No calls to Google or Serper. |

The default uses the Vertex `googleSearch` REST tool with `gemini-3.1-pro-preview`
and temperature 0.7 for discovery. The project OAuth option accepts a short-lived
`GOOGLE_OAUTH_ACCESS_TOKEN` or refreshes via the signed-in `gcloud` CLI. Express
mode takes precedence when both credentials exist. Availability depends on
the Google account, project, supported model and quota. Search and generation
can incur charges beyond the Codex budget. Search receipts record the Google
query count and available usage metadata. The controller discards generated
answer text and only accepts article identifiers from grounding metadata.
The controller uses Codex max for the actual ScholarPeer roles.

All modes require explicit permission for outbound literature queries. Rankings
and coverage differ across providers. Reports keep them separate.
A key-free search still uses the network. Codex usage and computing resources
are separate. The model receives the manuscript and reviews. Only use material
you have permission to process with these services. Model-generated search terms
can reveal topics from a manuscript. Standalone ScholarPeer does not submit a PDF to an external reviewer.

## Review a single paper

Copy [this JSON template](../examples/scholarpeer-review.example.json). Supply
the anonymous title, abstract, complete manuscript text or LaTeX and actual
submission date. Use an ISO date for `cutoff_date`. Set `search_provider` to
`public` for key-free search. Specify venue guidance and examples if available.

```sh
uv run --frozen scientisttwo scholarpeer check submission.json

uv run --frozen scientisttwo scholarpeer run submission.json runs/review-01 \
  --model "$CODEX_MODEL" --allow-live --allow-literature-network
```

The first command checks input and prompt integrity offline. The second writes
`runs/review-01/scholarpeer.json` with the review, question-answer pairs, search
receipts and call digests. Repeating the same command reuses committed work.
An uncommitted operation needs reconciliation. Reuse preserves the deadline,
token budget, inputs, model and implementation. Never place evaluation jobs in
a research campaign directory. Defaults are 14,400 seconds and two million
observed tokens per standalone job. These are stop conditions, not cost quotes.

For a full research run, set `review_cutoff` and `search_provider` in the
[paper problem](../examples/scientisttwo-problem.example.json). The research
controller runs the reviewer automatically and uses the raw score to guide
rebuttals. Its budget includes all model calls, output corrections and literature
requests. The standalone commands are optional.

## What is reproduced

The [source archive](https://arxiv.org/src/2601.22638v2) contains the authors'
LaTeX listings. We could not locate a public release of the authors' running
ScholarPeer code. The controller implements the algorithm independently,
using all 20 published prompt blocks from [Appendices G and H](https://arxiv.org/pdf/2601.22638v2#page=32).
The system/user boundaries are preserved where given. The exact original
templates are shipped under [CC BY 4.0](../THIRD_PARTY_NOTICES.md#scholarpeer-prompt-templates).
The actual Codex request adds an output schema and search evidence.
Use the following to verify the bundle against the source without executing TeX.

```sh
curl -fLsS https://arxiv.org/src/2601.22638v2 -o scholarpeer-v2.tar.gz
python3 scripts/import_scholarpeer_prompts.py scholarpeer-v2.tar.gz
```

[Appendix D](https://arxiv.org/pdf/2601.22638v2#page=16) specifies seven fixed
calls, three expansion rounds and ten separate answers. The main path uses
20 model calls per review. Attempts to repair invalid model outputs in a
research campaign count separately. HTTP requests have a separate limit.

| Section | Model calls | Execution |
| --- | ---: | --- |
| G.1 | 1 | Summarize the actual submission, enumerate primary claims and request search terms. |
| G.2 | 1 | Select 30–50 distinct eligible references and record domain, datasets, methods, results and limitations. |
| G.3 | 3 | Look for gaps and add distinct dated results in three consecutive passes. |
| G.4 | 1 | Build the domain history and significance criteria. |
| G.5 | 1 | Search the last three years for missing baselines and datasets. |
| G.6 | 2 | Generate a novelty question per primary claim, then questions about technical soundness. |
| G.7 | 10 | Run a separate prior-art search for each novelty answer. Check technical questions against the paper without new searches. |
| G.8 | 1 | Compose the report from the manuscript, summary, all answers and review instructions. The reviewer does not see internal search trials or protected grading. |

The prompts have slots for review guidelines and few-shot examples.
The exact values used by ScientistTwo were unavailable. The default is a local
ICLR-style rubric on a 1–10 scale and no examples. Both slots are configurable.
The split across aspects is also unspecified. We group related subclaims into
one to nine primary contributions, reserve at least one soundness question and
assign the rest of the ten questions to soundness. The controller schedules
searches from the preceding role's keywords. The native Google Search tool
executes those requests separately from the Codex reasoning calls. The original
authors' search sessions, individual intermediate queries, ranking snapshots
and exact scores are unavailable.

The date is inclusive. The controller checks publication and arXiv revision
dates and excludes unresolved dates. For partial dates, the whole interval
must fit. Google Scholar can return third-party links. The controller uses snippets
from recognized venues in the peer review. Only the Vertex route resolves
Google grounding redirects and fetches metadata from allowlisted proceedings
paths. For supported venue PDF links it looks up the corresponding paper page.
When a page has an abstract, that text takes precedence over a social-preview
citation line. A day-level publication date can qualify in the cutoff year.
The controller never sends search credentials to those destinations.
It treats snippets as partial, unverified evidence. The manuscript citation
check requires a resolved scholarly identity. General Google conference
results use an allowlist and dated proceedings snippets.
Public mode requires abstracts. Neither source type proves scientific claims.
Insufficient initial coverage blocks review. The controller never silently
invents sources or downgrades a search failure to a clean novelty assessment.
The bundled prompts are hash-checked at use. The research audit reconstructs
the dated search results, each prompt and every accepted response from receipts
and checks the final review against the submitted bundle without network access.

## Evaluate review quality separately

Appendix H evaluates reviewers. These tasks are optional and never enter the
ScientistTwo manuscript improvement loop. Use the same `check` and `run`
commands with a separate output folder per task. Supply the fields below as
JSON. There is no automatic collection of confidential human reviews.

| Task | Inputs | Output |
| --- | --- | --- |
| `hmax` (H.1) | `paper_text`, `cutoff_date`, `search_provider`, `ai_review`, nonempty array of strings `human_review` | Three assessments, dimension means and population standard deviations. |
| `pairwise` (H.2) | `paper_text`, `cutoff_date`, `search_provider`, anonymized strings `review_a`, `review_b` | Three comparisons, randomized presentation order with a frozen seed. Decisions are mapped to input order. Read reasons with the saved `swapped` flag. |
| `gains` (H.3) | `model_a`, `model_b`, nonempty `sxs_evaluations` array of comparison objects with labels and explanations normalized to model order | Up to five categories each for gains and losses. No network search required. |

Each H.1 and H.2 repetition uses one query-planning call and one evaluation
call. Searches reuse exact matches in the receipt cache. H.3 uses one
synthesis call. Scores describe the specified run and are independent of
official ScholarPeer, Stanford Agentic Reviewer and conference decisions.
