# Revise an existing paper

`scientisttwo revision until-accept` is an optional extension for an existing
manuscript. It uses the ScholarPeer v2 review workflow, Codex role selection,
experiment and model budgets, and the paper meta-review prompt. It leaves the
published discovery profile and its two rebuttal rounds unchanged. Each new
round needs a successful supplementary execution, an affirmative experiment
critique and a changed, compiled paper. The stop criterion is the first raw
ScholarPeer score of at least 8/10. Each meta-review is reported separately.
Repeated adaptation introduces selection bias. These scores cannot estimate
conference acceptance or independent held-out performance.

## Inputs

Use a dedicated directory with `project.json`, `paper/manuscript.tex`,
any class or figure files under `paper/`, and a nonempty `materials/`
containing the reproducible data and code. Optional, locally licensed fonts
can go in `fonts/`. Use one self-contained UTF-8 TeX source with an inline
bibliography. ScholarPeer receives the full TeX and title, not the rendered
pages or files reached through input commands. Supply literal abstract
delimiters for nonstandard formats. Use an immutable title.

Only include material you can share with the model. File names and selected
excerpts, manuscript text, reviewer comments and execution outputs enter
Codex prompts. Literature queries can disclose topic information to search
providers. Exclude secrets, author identities, protected evaluation splits,
links and unrelated files. Output contains confidential research materials.
Keep it in a separate private directory.

Example configuration, replacing the image IDs with local trusted Docker
image digests, the title, review date, guidelines and resource ceilings:

```json
{
  "title": "An empirical study",
  "cutoff_date": "2026-09-17",
  "review_guidelines": "Assess empirical validity, contribution and reproducibility.",
  "author_guidelines": "Keep the original format and language. Report adverse results.",
  "abstract_start": "\\begin{abstract}",
  "abstract_end": "\\end{abstract}",
  "pages": 10,
  "python_image": "sha256:REPLACE_WITH_64_HEX_DIGITS",
  "tex_image": "sha256:REPLACE_WITH_64_HEX_DIGITS",
  "campaign_seconds": 43200,
  "max_calls": 160,
  "max_experiments": 18,
  "token_stop_threshold": 6000000
}
```

Omit `pages` if there is no fixed count. The Python image needs Python and
the project's dependencies. The TeX image needs sh, XeLaTeX, pdfinfo,
base64 and the selected template's dependencies. Use a local Docker socket.
Both workers run unprivileged with no network, no shell escape for TeX,
read-only inputs, temporary scratch, two CPUs and 3 GiB memory. Generated
programs run via stdin and return one JSON report. Treat their conclusions
as model-assisted findings subject to independent scientific review.

## Execution and recovery

```sh
scientisttwo revision check project/project.json
scientisttwo revision check project/project.json --check-containers
scientisttwo revision until-accept project/project.json runs/revision \
  --allow-live --allow-experiments --allow-literature-network
```

The first check only parses and hashes inputs. The second also uses the
two local images. Neither makes model calls. Live mode needs a ChatGPT
login in Codex CLI, OPENALEX_API_KEY and SEMANTIC_SCHOLAR_API_KEY in the
controller environment. The default free-index guard requires a verified
remaining daily OpenAlex allowance and zero prepaid balance before requests.
It cannot guarantee provider billing. Codex plan usage is separate. The
default research model is `gpt-6.3-astra`. ScholarPeer, the meta-reviewer
and the experiment roles use the research model with `max` reasoning.
The manuscript editor uses `gpt-6.3-astra` with `high` reasoning. The
`revision check` output includes `writer` and `writer_effort`.

Read `status.json` for the active operation and `scores.json` for the
full trajectory. Each round contains the submitted TeX and PDF, ScholarPeer
trace, review and meta decision. Below threshold it also retains the plan,
generated Python, execution receipts, critique, evidence and proposed edits
for the next round. Original data, reports, failed attempts and unfavorable
results remain available. Budgets include failed dispatches. Tokens are an
observed stop threshold, not a hard spending cap. Failed calls can have
unknown usage.

Run the same command with the same input and output directories to resume.
Recorded model and experiment results are reused. Unresolved in-flight calls
block duplicate dispatch. After a reviewed implementation repair,
`--resume-with-fix` records a new source identity while retaining the
original project, scores, operation hashes, deadline and limits. Changed
requests cannot reuse existing completions. Use a separate run for a
different project or scientific protocol. An exhausted budget, unavailable
execution, repeated invalid revisions or an integrity failure stops the loop
without declaring acceptance.

### Inspect a stopped run

Use the original manifest and output directory. The status command reads the
local files and database without starting a model, container or search.
It reports an active writer as `busy`. For a stopped run, it inspects
the frozen inputs, request and result records, recorded attempts, source
identity, elapsed budget and outstanding searches. The status report is a
diagnostic. The workflow verifies each round again before advancing.

```sh
scientisttwo revision status project/project.json runs/revision
scientisttwo revision resume project/project.json runs/revision \
  --allow-live --allow-experiments --allow-literature-network
```

Use `resume` for an existing campaign. A misspelled output path fails before
any dispatch. The same command with `--resume-with-fix` admits a reviewed
implementation change. It still checks the original project and the exact
inputs of recorded operations. Keep the original checkout available if
the fix changes a recorded request.

| Observation | Recovery |
| --- | --- |
| Another process holds the campaign lock | Wait for that process. Read its latest stage in `status.json`. |
| The quota check fails before a search | Restore access or wait for the quota to reset, then resume. No search is charged to the request count until admission. A confirmed prior response leaves only the unused retries. |
| A review finished before the meta-review | Replay the recorded review against its saved search results and continue the meta-review. |
| A supplementary program failed or the critic rejected it | Reuse the execution record as feedback within the original attempt limit. Only verified results approved by the critic can support a revision. |
| An edit was rejected or failed compilation | Replay its recorded feedback. Continue from the same parent manuscript with the remaining edit attempts. |
| A request has no confirmed completion, or an artifact changed | Stop and inspect the original records. Do not erase claims, fabricate results, or change the budget to force a retry. |
| The budget or attempt limit is exhausted | Retain the incomplete run and its scores. Resuming cannot grant extra attempts, extend the deadline, or promote a failed result. |

Recovery reuses the same assessment and experiment protocol. It does not
change search providers, rating thresholds, scientific criteria or the
number of rebuttal rounds in the original discovery workflow. A completed
threshold check and a meta-review decision remain separate observations.

### Recover a terminated local Codex timeout

If status reports `confirm_local_termination`, inspect the original timeout
and verify that the local Codex process and its process group have exited.
Only then append `--retry-terminated-timeout OPERATION` to the resume command,
using the exact operation printed by status. This explicitly acknowledges
that the discarded invocation may have consumed credits. Its usage remains
unknown. The confirmation is bound to the original failed receipt under the
campaign lock. The next invocation consumes an ordinary attempt and call,
with the original deadline and request. Another timeout needs its own check.

This option is restricted to a recorded, unqualified timeout at the full
configured call duration with attempts remaining. It cannot resolve a running
claim, a missing receipt, authentication errors, usage limits or a changed
request. Never use it when termination is uncertain.
