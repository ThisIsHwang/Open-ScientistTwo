# ScholarPeer with Codex max

The [ScientistTwo workflow](scientisttwo.md) runs ScholarPeer after a
manuscript passes integrity checks. It inherits the campaign's Codex model,
which defaults to `gpt-6.3-astra` with `model_reasoning_effort="max"`.
The standalone `scholarpeer run` command requires an explicit model.

## Choose a search provider

Set `search_provider` in the paper problem or standalone input before creating
a run. The setting, submission date and other inputs are frozen. Each setting fixes which services may be used, including any fallback.

| Value | Search sources | What you need |
| --- | --- | --- |
| `browser` | Papers found in the Codex Desktop browser. The worker retrieves metadata only for the exact arXiv IDs and DOIs supplied. | Active Codex Desktop skill and an exchange folder. No search key. |
| `vertex_google` | [Vertex Google Search](https://docs.cloud.google.com/gemini/platform/models/tools/grounding/grounding-with-google-search) as in [ScholarPeer Appendix C](https://arxiv.org/pdf/2601.22638v2#page=15). The tool supplies candidate links. arXiv and official proceedings provide the text. | `VERTEX_API_KEY` for express mode, or `GOOGLE_CLOUD_PROJECT` with OAuth. |
| `google_scholar` | Google Scholar via the dedicated [Serper](https://serper.dev/) `/scholar` endpoint. Scholar result order, arXiv abstracts where resolvable and dated scholarly snippets. | `SERPER_API_KEY` in the controller environment. Searches can consume credits. |
| `google` | General Google Search via Serper `/search`, arXiv metadata and selected conference proceedings. Serper ranks the results. | `SERPER_API_KEY` |
| `openalex_s2` (default) | [OpenAlex](https://help.openalex.org/api/) and [Semantic Scholar](https://api.semanticscholar.org/api-docs/graph) for seed novelty. Only the separate ScholarPeer retrieval path can supplement a shortfall via arXiv and Crossref. | `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` |
| `public` | [arXiv](https://info.arxiv.org/help/api/tou.html) and [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/access-and-authentication/) directly | No search key. Public rate limits apply. No calls to Google or Serper. |

The optional `vertex_google` provider uses the Vertex `googleSearch` REST tool with `gemini-3.1-pro-preview`
and temperature 0.7 for discovery. The project OAuth option accepts a short-lived
`GOOGLE_OAUTH_ACCESS_TOKEN` or refreshes via the signed-in `gcloud` CLI. Express
mode takes precedence when both credentials exist. Availability depends on
the Google account, project, supported model and quota. Search and generation
can incur charges beyond the Codex budget. Search receipts record the Google
query count and available usage metadata. The controller discards generated
answer text and only accepts article identifiers from grounding metadata.
The controller uses Codex max for the actual ScholarPeer roles.

All providers require explicit permission for outbound literature queries. Rankings
and coverage differ across providers. Reports keep them separate.
A key-free search still uses the network. Codex usage and computing resources
are separate. The model receives the manuscript and reviews. Only use material
you have permission to process with these services. Model-generated search terms
can reveal topics from a manuscript. Standalone ScholarPeer does not submit a PDF to an external reviewer.

## OpenAlex and Semantic Scholar

New paper problems and standalone reviews default to `openalex_s2`. Set both keys in the controller environment through your secret
manager. Keep them out of the input JSON and source tree. The usual opt-in for
literature networking still applies. A live run can use API quota. Offline
replay reads recorded responses without credentials.

For each query, the controller requests OpenAlex and then Semantic Scholar,
interleaves their ranked results and filters by publication date, identifier,
normalized title and abstract availability. OpenAlex uses up to six topical
terms. Semantic Scholar gets the longer query. A year without an exact date
qualifies only when its entire year is inside the requested window. The
indexes return current abstracts, which may have changed since publication.

ScholarPeer tries up to three pages of the two indexes before requesting
arXiv and Crossref for a shortfall. For optional lookups the target is two
papers. The search log records the services used and eligible source IDs.
An incomplete search limits novelty claims. G.7 requests two to three
related papers. When the retrieval service supplies exactly one verified
candidate, the reviewer can cite it alone if relevant. The review records
the shortfall even when the candidate is unrelated. Seed novelty screening still needs two
distinct papers.

Following [ScholarPeer §3.1 and G.7](https://arxiv.org/abs/2601.22638v2),
the initial survey, three expansions and claim-specific novelty searches
select arXiv records and top-tier conference papers. The implementation uses
established conference aliases and additional venue names suggested during
domain and claim analysis. It checks venue metadata before merging the two
index rankings, so a journal entry cannot hide an eligible arXiv copy. The
G.5 baseline scout applies its own three-year window. The transcript records
the selected references, sources for missing baselines and citations supporting
individual answers. [PaperOrchestra discovery](paperorchestra.md#literature-review-on-a-new-scientisttwo-draft)
has a separate matching policy.

Semantic Scholar requests, including retries, share a 1.05-second minimum
start interval across controller processes using the same home directory.
The lock in `~/.cache/scientisttwo/` stores a timestamp. Other applications
and hosts using the same API key must share the provider's one-request-per-second
allowance separately. OpenAlex receives its key as a request parameter and
Semantic Scholar receives its key in a header. Stored request URLs omit both.

## Codex Desktop browser

Choose `browser` in the input, then open this checkout in Codex Desktop. Use the bundled
[`$scientisttwo-browser` skill](../.agents/skills/scientisttwo-browser/SKILL.md)
and give it the exchange folder for your run. The worker cannot launch the
desktop session. A skill must be working on the requests while the worker runs.

The folder defaults to `<run>/browser`. If the worker runs on a remote node,
set `SCIENTISTTWO_BROWSER_DIR` on that node to a private shared directory.
Tell Codex Desktop the corresponding local path. You can also transfer the
individual request and answer files with their original names. No database,
cookies or manuscript files need to move between machines.

```sh
# Optional worker setting for a shared folder
export SCIENTISTTWO_BROWSER_DIR=/shared/study-01/browser
```

The worker emits a `*.request.json` with public topic phrases, inclusive dates,
the minimum number of new papers, used IDs and opaque identifiers. The skill
works from the desktop checkout using these commands.

```sh
uv run --frozen scientisttwo workflow browser-pending "$EXCHANGE" --wait-seconds 60
uv run --frozen scientisttwo workflow browser-submit "$REQUEST" "$URL_1" "$URL_2"
```

Here `EXCHANGE` is the local folder, `REQUEST` is the returned path and each
URL is a direct HTTPS link observed in the browser. Use arXiv abstract or
PDF links, or doi.org links. One answer can include up to 60 unique links.
An optional search can explicitly return `--no-results` after a real search.
A missing answer always stays pending. The worker accepts no supplied abstract
text. It checks exact metadata, revision dates, abstracts and duplicates.
A shortfall generates another request for the missing count. The initial
ScholarPeer search still requires 30 distinct eligible papers. Restrict write
access to the folder to trusted participants. A file records the submitted links
and cannot prove which browser visited them.

A running worker continues automatically when the answer arrives. The default
wait is 1,800 seconds **per request** within the original job deadline. Set
`SCIENTISTTWO_BROWSER_WAIT_SECONDS=0` for immediate checkpointing. After a timeout,
submit the links, then use `live resume` with the original permissions or repeat
the standalone review command. A waiting suite assignment can be resumed with
`live suite resume`. Waiting counts toward the wall-clock budget. The recorded
answers and exact metadata responses support offline replay without the shared
folder. Existing frozen runs keep their provider and require their pinned code.

## Review a single paper

Copy [this JSON template](../examples/scholarpeer-review.example.json). Supply
the anonymous title, abstract, complete manuscript text or LaTeX and actual
submission date. Use an ISO date for `cutoff_date`. The template uses `openalex_s2`.
Specify venue guidance and examples if available.

```sh
uv run --frozen scientisttwo scholarpeer check submission.json

uv run --frozen scientisttwo scholarpeer run submission.json runs/review-01 \
  --model gpt-6.3-astra --allow-live --allow-literature-network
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
controller uses the raw score to guide rebuttals. At 8 or above it proceeds
to meta-review. Below 8 the planner receives the complete report if a
rebuttal cycle remains. A score alone does not authorize new experiments.
Independent reviews can reuse local concern IDs. If the text or category
changes, the controller preserves the original response and records a distinct
ID for the new concern. The audit checks both representations against the
planner's inputs, execution records and reported coverage.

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
The reviewer returns a structured report and one overall score. Only the
controller applies the score threshold. Report sections are preserved separately
through rebuttal and meta-review. The supplemental planner retains a local
10,000-character limit per question or weakness. Earlier serialized review
requests use their original schema during verification.
The split across aspects is also unspecified. We group related subclaims into
one to nine primary contributions, reserve at least one soundness question and
assign the rest of the ten questions to soundness. The controller schedules
searches from the preceding role's keywords. The selected provider handles
those requests separately from the Codex reasoning calls. The original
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
