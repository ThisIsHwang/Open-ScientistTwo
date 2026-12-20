# Held-out manuscript review

[ScientistTwo §4](https://arxiv.org/pdf/2609.19644v1#page=10) uses ScholarPeer
during development and reserves Stanford for a separate evaluation. This
implementation runs the latter only for a completed paper campaign with a
successful improvement. The reviewer sees the integrity-checked submission PDF.
It has no access to protected grading results, the internal score, the final
grading appendix or research-agent memory. It cannot change research outcomes.

## Choose the destination

Use an English academic PDF up to 10 MiB. The submission window covers its
first 15 pages. The target venue is ICLR because the [Stanford website](https://paperreview.ai/)
offers its numerical rating for that venue. Neither route submits to a conference.

| Permission | Effect | Configuration |
| --- | --- | --- |
| `--allow-stanford-upload` | Submit the entire frozen PDF and a notification email to the Stanford service, then automatically poll for the review. Its operators control the models and search. | Set `PAPERREVIEW_EMAIL` in the controller environment. |
| `--allow-ade-upload` | Send the first 15 pages and selected public reference PDFs to LandingAI ADE, use Tavily to find arXiv papers and run the independent reviewer with Codex max. | Set `VISION_AGENT_API_KEY` and `TAVILY_API_KEY`. Search, extraction and Codex may incur charges. |

Use `live run` or `live resume` for a campaign with a held-out review.
Authorize only a destination permitted to receive the manuscript. Use one flag
per run. Without either flag the research still completes and the report
records `awaiting_upload_permission`. Neither route silently selects the other.
The literature provider of the research campaign is a separate choice.

```sh
uv run --frozen scientisttwo stanford check
uv run --frozen scientisttwo live run study.json runs/study \
  --allow-live --allow-literature-network --allow-stanford-upload
uv run --frozen scientisttwo live resume runs/study \
  --allow-live --allow-literature-network --allow-stanford-upload
```

For the Codex reconstruction use `--allow-ade-upload` on the same commands.
When available, supply the independent weights with `--stanford-calibration fit.json`.
Use the same inputs and permission when resuming. A successful review is
saved under `runs/study/stanford/stanford.json` with its own ledger. The paper
summary and report reference it separately. The [benchmark summary](scientisttwo.md)
keeps website scores and explicit decisions separate from reconstructed ratings.

## Review a suite

The same flags work on `live suite run` and `live suite resume`. All research
assignments must finish before any held-out review starts. Each successful
paper assignment has its own review directory, permission applies to every
eligible assignment, and each independent evaluation has the separate limits
listed below. Re-running the suite reuses completed reviews. Read the
`stanford` entry on each assignment in `suite-summary.json`.

## Review a standalone submission

These commands leave the research campaign unchanged. A standalone Codex
evaluation requires its own model argument. The example uses the same model
as a new [ScientistTwo campaign](scientisttwo.md#prepare-a-run).

```sh
uv run --frozen scientisttwo stanford run manuscript.pdf runs/external \
  --allow-live --allow-literature-network --allow-stanford-upload

uv run --frozen scientisttwo stanford run manuscript.pdf runs/reproduction \
  --model gpt-6.3-astra --allow-live --allow-literature-network --allow-ade-upload

uv run --frozen scientisttwo stanford verify manuscript.pdf runs/reproduction
```

The two examples are independent. Run both only if cleared to share the
document with both providers. Repeating a run reuses committed work. The
offline verification checks the submission hash and review receipt. For
Codex it also replays the searches, prompts and score from saved evidence.

## Website behavior

We found no author-released source code or supported public automation API.
The web adapter follows the upload form protocol also described by
[ReviewLoop](https://github.com/Acture/reviewloop/blob/a24ecadcfeca35ef2c11346146c456360a347804/docs/providers/stanford.md)
and [paperreview](https://github.com/cnfjlhj/paperreview/tree/e5ab2c73583428993eed67c07550a916fd4761ea).
This independent client may require changes if the website changes.

The controller requests a signed S3 upload, sends the PDF as `paper.pdf`,
confirms the ICLR submission, and stores the access token in a private
`.paperreview.token` file with mode 0600. Keep the job directory private.
The token, email and temporary upload credentials are excluded from reports.
A pending review is polled up to 61 times per execution with increasing delays
from 30 seconds to five minutes. Resume a pending review with the same command.
After confirmation, only status reads are repeated. If confirmation was
interrupted before the token was saved, check the notification email. An
uncertain submission is never automatically submitted again.

The website supplies the review and any numerical score. If a decision or
score is absent, the corresponding field stays null. No acceptance threshold
is inferred. The service response is bound locally to the submitted PDF hash.
This receipt has no independent digital signature.

## Independent reconstruction

The [authors' technical overview](https://paperreview.ai/tech-overview)
describes the stages. We could not locate public prompts, regression weights
or the original submission split. The prompts, search counts, limits and
rating anchors here are reconstruction choices.

1. Convert the submission using [LandingAI ADE](https://github.com/landing-ai/ade-python).
   Extract the title and check academic content and English language.
2. Generate one or two distinct queries for each of three perspectives,
   covering baselines, the same problem and related methods.
   [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)
   limits discovery to arXiv. Each query returns up to ten records.
3. Fetch canonical titles, authors and abstracts from arXiv. Remove duplicates
   and the submission itself. Evaluate every candidate and retain up to eight.
   The Stanford overview describes recent work. This search uses current
   literature, independent of ScholarPeer's submission-date cutoff.
4. Use the abstract where adequate. For up to four closer comparisons, select
   focus areas, download the corresponding arXiv revision, convert the whole
   PDF with ADE and produce a focused summary with evidence locations.
5. Compose a review grounded in the original document and selected sources,
   then rate the seven published dimensions. All five to nine reasoning calls
   use Codex max. The evaluation has a separate four-hour deadline, a limit
   of nine model calls and a two-million observed-token stop threshold.
   Unknown paid operations block automatic repeat dispatch.

## Fit an independent score

The authors describe a linear regression over seven inputs. Until an
independent fit is supplied, the reported `estimated_score` is the uncalibrated
equal-weight mean on a 1–10 scale. Neither this value nor a new fit reproduces
the authors' private calibration.

```sh
uv run --frozen scientisttwo stanford fit iclr2025.json fit.json --seed 2025
```

Provide a JSON array of 300 distinct ICLR 2025 papers. Each row needs
`submission_id`, boolean `withdrawn`, `human_score` on a 1–10 scale and
`dimensions` containing numerical ratings for `originality`,
`importance_of_question`, `claims_supported`, `experimental_soundness`,
`clarity`, `community_value` and `prior_work_context`.
Set both score fields to null for the three unscored withdrawals. The
command fits ordinary least squares on 150 seeded examples. It evaluates
prediction error and rank correlation on the remaining 147. The resulting
file records the feature order, split hashes, seed and coefficients.
Pass it as `--calibration fit.json` for a standalone Codex review. Do not
use research benchmark outcomes as training labels.
