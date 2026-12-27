# ScientistTwo with Codex

A live campaign starts with one research problem, a prepared benchmark and a
trusted evaluator. It can produce a source snapshot, an ICLR 2025 manuscript,
a compiled PDF and an audit trail. A scientific rejection can end the search
before drafting.

The [ScientistTwo v1 paper](https://arxiv.org/html/2609.19644v1) describes the
algorithm. [Appendix A.2](https://arxiv.org/pdf/2609.19644v1#page=30) reports
Gemini, Claude Code and Google Search. This implementation uses **Codex**
for research agents and **OpenAlex plus Semantic Scholar** for discovery. Its
default Codex model is `gpt-6.3-astra`. [PaperOrchestra](paperorchestra.md)
uses pinned public source files. [ScholarPeer](scholarpeer.md) uses the
published v2 prompts in an independently implemented controller. The original
ScientistTwo role prompts and historical search results are unavailable. Scores
from a campaign describe that campaign only.

## Prepare a run

For public experiments, [start from one paper URL](from-url.md) to automate
data and protocol preparation. See the [107 original papers](appendix-papers.md). The manual path below also
supports trusted adapters and privately prepared data.

1. Prepare an isolated [workspace](benchmark-grid.md#prepare-the-task)
   or [native task](benchmarks.md). A workspace can omit its protected final
   grader. The trusted adapter must support baseline reconstruction and
   per-cell benchmark scoring. Specify the data,
   split, evaluator, metric units, direction, constraints, seeds and tolerances
   in the task and development manifests. Supply the [original benchmark
   grid](benchmark-grid.md) and its digest. The grid must describe the
   published evaluation, including every split and its aggregation.
   Creation can save an incomplete manifest for preparation. Both `live check`
   and execution require a matching grid. A digest binds the chosen files.
   Independently check their provenance against the publication.
2. Save [the problem template](../examples/scientisttwo-problem.example.json)
   as `problem.json` beside `native.json`. Replace the synthetic values with the
   source paper's title, URL, objective, method, constraints, full-set table
   location and reported value. Include the pertinent text in `problem`. The
   controller uses the URL for provenance. Leave `benchmark_id` null for an
   independent project. Set `review_cutoff` to the submission date. Omitting it
   freezes the UTC date at creation. The example contains a historical date.
   You can provide `review_guidelines` and `review_examples` for the venue.
3. Authenticate a Codex CLI with max reasoning effort, MCP, image input and
   image generation support. Build the [PDF and plotting worker](paperorchestra.md#prepare-the-pdf-container)
   and export `SCIENTISTTWO_PDF_IMAGE` as its local `sha256:` image ID. A
   compiled PDF is required. The worker image must be available to the runtime
   that executes the campaign.
4. Configure `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` in the controller
   environment for the default `openalex_s2` search. Seed novelty uses only
   these two indexes. ScholarPeer can supplement sparse results from arXiv
   and Crossref during manuscript review.
   The [writer](paperorchestra.md#literature-review-on-a-new-scientisttwo-draft)
   has its own matching rules. Only public scholarly terms belong in queries.
   See [search configuration](scholarpeer.md#choose-a-search-provider).

Create and check the manifest before spending model or experiment quota.

```sh
uv run --frozen scientisttwo live create native.json study.json \
  --development development.json \
  --compiler-image "$SCIENTISTTWO_PDF_IMAGE" \
  --max-calls 360 --seconds 43200 --token-stop-threshold 6000000
uv run --frozen scientisttwo live check study.json
```

For a different problem location, add `--problem path/to/problem.json` to
`live create`. The example allows 360 model calls over 12 hours and sets a
six-million-token stopping threshold. These are example ceilings. The default
limits allow 180 experiment operations and 1,800 seconds per model call.
Use `--max-experiments` and `--call-seconds` to change them. Allow for
model calls inside the writer, figure generation, repeated reviews and
matched experiments. Inspect the experiment and per-call limits before
launching a large benchmark. Direct local ScientistTwo runs accept an explicit
threshold up to 60,000,000 tokens. The queue relay still caps the threshold at
10,000,000. Estimate usage from similar tool calls in the model ledger and
allow for the writing and review stages. A completed call can cross the
threshold. Resuming preserves the original budget and the tokens already used.

### Local Codex retries

New direct local ScientistTwo runs allow an initial call and up to three
automatic retries per identical model request. Each attempt consumes one
call and its reported input and output tokens, including failed attempts.
The original campaign deadline and per-call timeout apply throughout.
Budget for these attempts when choosing limits.

The CLI enables timeout recovery by default for eligible direct local Codex
studies authorized with `--allow-live`. **A cancelled request can incur
additional charges of unknown size.** Use `--no-allow-timeout-retries` on
`live run`, `live resume` or the short `run` command to disable it. An explicit
choice persists for later resumes. `--allow-timeout-retries` enables it again.

```sh
uv run --frozen scientisttwo live run study.json runs/study \
  --allow-live --allow-literature-network --no-allow-timeout-retries
uv run --frozen scientisttwo live resume runs/study \
  --allow-live --allow-literature-network --allow-timeout-retries
```

A recoverable completed turn needs a zero CLI exit status, exactly one
completed turn, known usage and a top-level error event that caused the relay
to discard the response. Timeout retries share the **same three retries**
with these errors. The local runner must have killed the isolated process
group, reaped the CLI, closed its streams and verified that the group is gone.
A response-only turn with no generated content or tool use can qualify when
all notices match recognized reconnect, idle timeout or closed stream events.
An arbitrary unknown error during a timeout, a truncated stream, missing
cancellation evidence, a refusal, a quota or permission error or forbidden
tool use blocks recovery.

For a completed, billed response-only turn, the relay can recognize one
uncoded CLI error alongside exactly one agent message and one completion.
The message must satisfy the wire schema. If the CLI also wrote a response
file, the file must match the message. The relay checks denials separately
from logger prefixes, timing fields and schema filenames. It records
`paper_transient.kind=completed_response_error` for an unclassified error
that meets these checks. This includes individual figure critiques running
concurrently. Only the affected request repeats. Tool, experiment and diagram
generation roles cannot use this exception.

Codex exec 0.177.4 can print a startup advisory mentioning
`approval_policy`. The relay recognizes the exact four lines, optionally
preceded by its standard stdin notice. Additional stderr disqualifies this
exception. An accounted response-only turn still needs recognized transport
notices, a single final message, a matching output file and a valid wire
response. The same advisory can appear on a successful text-only turn with
the exact four-event sequence required for validation recovery.

On a hard timeout, the same advisory is permitted only for an empty
response-only turn containing recognized transport notices. The relay checks
the full advisory, both stream digests and lengths, the event sequence,
the absence of output and the local process group cancellation. The audit
checks the recorded warning digest and counts again. Additional stderr,
partial answers, tool activity, unknown notices and denials still stop
the run. The existing timeout opt-in and shared retry limit apply. Old
discarded streams cannot be certified retroactively from counts alone.

A failed event with an accounted completion records event counts, the
message digest and whether a discarded response file matches it. The relay
records a fixed reason in `transient_blocked` when it rejects a retry.
Optional `transport_notice_counts` distinguish exact transport notices from
unrecognized messages and extra metadata. `stderr_filter_matches` names the
rules triggered by stderr. Rule matches alone do not prove a denial.
The controller discards the failed answer in every case.

Attempts use `model/<request>/0` through `model/<request>/3` in
`live_operations`. Each has a separate claim, dispatch and response in
`model-ledger`. Resume checks the request, schema, attachments, executable
identity and receipts. It reuses a committed success and preserves the original
allowance. Tool audits follow the successful attempt. API providers, remote
queues, pilot runs and archived implementations keep their own policies.

Each timeout consumes a call. Known token charges count toward the original
stop threshold. A verified cancellation without a usage event leaves
`observed_tokens` in its receipt and the operation's `tokens` field null.
The accounting report lists `unknown_calls`. The campaign summary lists
`unknown_usage_operations`. Both retain `known_observed_tokens`, report
`usage_complete: false` and leave `total_tokens` null while any usage is
unknown. Actual charges can exceed the observed-token threshold.

### Correcting a rejected structured response

New local ScientistTwo studies created by the CLI default to three output
corrections for eligible roles. Set `--agent-output-retries` from 0 to 3 when
creating the study. Frozen specifications retain their recorded limit. Agent
output correction, transport retries and timeouts share **three additional
dispatches** per local paper invocation. For example, two transport retries
leave room for one correction. Every physical call consumes budget. The
one-action Engineer rule still prevents another output correction.

A completed response can satisfy the wire schema and fail a domain rule.
For eligible direct local text calls, the controller verifies the paid
receipt and single completed message, then reproduces the validation
failure. The original operation remains failed and charged. Its evidence
is recorded under `validation-rejection/<request>`. Feedback contains
bounded field locations and fixed guidance. The rejected response
stays out of the prompt and the successful response cache. An ambiguous
completion, refusal, malformed wire payload or tool execution prevents
this recovery path.

A parsed response can also fail an application rule, such as assigning
one reviewer concern to both planned and unaddressed work. The controller
records the rejection and supplies the parsed answer and validation
feedback to the next correction. Corrections use distinct
`<request>/output-correction/1` through `/3` keys. Restarting verifies
previous receipts and preserves the remaining allowance.

For new v2 reviewer tasks, a metric diagnostic has only `kind` and `metric`
on the wire. A separate diagnostic describes any additional analysis.
The planned and unaddressed concern sets must be disjoint and cover all
supplied IDs. Previously recorded planner requests retain their original
schema and instructions during replay.

### Local controller recovery

Direct local paper runs with Codex can also recover **between operations**.
While the CLI is running, a temporary OS error such as a connection reset
can trigger up to three controller restarts over the life of the campaign.
The CLI retains its lock and waits one, two and four seconds before the
respective restarts. Each restart rechecks the frozen sources, evidence and
dispatch ledger. The same campaign directory, deadline and spending limits
apply. The controller reuses committed results. If interrupted between a
verified retryable failure and its next reservation, the model retry loop
retains only its original remaining attempts.

A replayed stage can reuse saved calls without starting new work. When the
next real local dispatch begins, the controller records the previous stop
by artifact reference and restores the running state.

The journal records these restarts under `live/auto-resume/` in the
`events` table. Unknown usage, unresolved calls, pending literature
requests and running jobs prevent recovery. Authentication failures,
refusals, invalid data and user cancellation do not trigger it. To prevent
controller restarts, create `.no-auto-resume` in the campaign directory.
The separate timeout setting above controls retries within a model request.

If the CLI process itself exits, in-process recovery ends. Use
[`live resume`](#inspect-resume-and-audit) after checking the saved state.
The optional [watcher](live.md#automatic-recovery) runs in a separate process
and shares the same three controller restarts.

### Launch a study

Explicitly authorize live model use and literature access when launching.

```sh
uv run --frozen scientisttwo live run study.json runs/study \
  --allow-live --allow-literature-network
```

Alternatively, `uv run --frozen scientisttwo run --allow-live --allow-literature-network`
opens `study.json` in the current directory and creates a fresh
`runs/study-<id>` directory. Choose one launch command. To continue an
existing campaign, use `live resume` with the actual run directory.

A [held-out Stanford evaluation](stanford.md) requires separate authorization.
Use `--allow-stanford-upload` with `PAPERREVIEW_EMAIL` only when authorized to
send the submission PDF to the service. The independent Codex reconstruction
uses `--allow-ade-upload` and the documented LandingAI and Tavily credentials.
These flags also apply to `live resume`. External reviewers receive the frozen
submission and cannot change the research outcome.

## Codex workspace

New local Codex studies use `gpt-6.3-astra` at `high` reasoning effort for
initial drafts and Draft Enhancer revisions. PaperOrchestra uses the same
settings for outlines, literature synthesis, section writing, content
refinement and formatting edits. Literature search, experiments, figures,
critiques, format review, ScholarPeer and meta-review keep the study model
(default `gpt-6.3-astra`) at `max`. The role determines the effort even when
both models are identical. Dispatch receipts record the model and effort.
All roles share the study limits.

Use a fresh manifest for this policy. Resume older studies with their
original implementation. Fixed-model remote queues and API providers retain
their configured model.

The controller starts an isolated stdio MCP workspace for baseline coding,
subset and full-set implementation and engineering, ablation and rebuttal coding,
specification checks, method–code alignment and draft enhancement. Plot code
also uses the workspace. For revisions the Draft Enhancer edits the submitted
TeX in a single tool session, using the review and measured evidence. The controller handles
planning, selection, initial prose and ScholarPeer judgments through structured
responses. Diagrams use the [dedicated image tool](paperorchestra.md#figures-and-revisions).

A specialist inspects the supplied files with `read_file` or `search_text`,
stages a complete artifact with `stage_artifact` and returns the artifact digest.
`list_files` and `show_diff` expose the virtual tree and staged changes. The
controller checks tool events, the digest and the role's output contract.
An unchanged repeat requires the exact parent snapshot, command and accepted
fresh seeds. Missing tool evidence or a mismatched parent blocks the handoff.

When the workspace rejects a `read_file` request, the local relay can record
up to 32 reason labels in `dispatch.json` under
`cli_diagnostics.workspace_read_failures`. These describe exceptions observed
by the workspace in order, without arguments, paths, file contents or error text.
A CLI failure outside the workspace may have no label. An offset past the end
of a file is a successful empty read. The optional labels do not affect
inspection, staging, acceptance, retries or replay.

The approved coding output leads to an execution turn. The agent calls
`run_experiment` without arguments. This turn has its own model-call cost.
The trusted executor runs the approved candidate on the specified subset or
full grid and returns measurement details, log excerpts and an observation
digest. A coding agent cannot change inputs, submit scores or access a shell
through this tool. A retry of a completed measurement reuses the same verified
receipt. Missing or ambiguous execution evidence stops the handoff.
The agent's implementation turn and execution turn have distinct records in
the model ledger. The execution request names the originating coding decision.
Only the time spent waiting for the approved runner inside `run_experiment`
is excluded from the local model timeout. The controller records it separately.
The campaign deadline and each experiment's time limit still apply. A cached
response adds no waiting time to a retry.
The outline request includes the upstream prompt, measurements, evaluation
protocol and attribution judgment. The section writer receives the complete
method context including the source excerpts.

## Scientific decisions

The first column follows [§§3.1–3.6](https://arxiv.org/pdf/2609.19644v1#page=6)
and Appendix A.2. The second describes how the controller implements those
steps, including local choices where the paper leaves parameters open.

| Published step | Behavior in this implementation |
| --- | --- |
| Extract limitations and rank novel seeds | Accumulate extraction and verification feedback for up to 16 rounds. Seed generation supplies public topical search terms. Each seed is assessed against two retrieved scholarly sources and the previous seeds. Keep a cumulative record of rejected proposals and verifier feedback. Regenerate until the requested number of distinct accepted seeds is reached, subject to available resources. Sort accepted seeds by novelty. Evolved ideas and later method changes carry no new seed novelty score. |
| Evaluate and evolve ideas | Interpret Figure 9 as an initial batch at `k=0`, followed by up to four rounds. `initial_count` defaults to two and accepts one through four. Each later round pairs the next unused seed with an idea informed by earlier results. Use the same reproduced subset code as the starting point for both candidate types. Stop at four successful candidates. Regenerate an evolved proposal that duplicates a seed or earlier trial. Each evaluated candidate contributes its terminal full-set decision once, even when repairs to different inputs converge on the same wording. Zero successes end the search before drafting. |
| Compare against the baseline | Reproduce the reference on the subset and compare subset candidates with that measurement. Compare full-set candidates with the published value in the declared units. A task with a relative guardrail such as `max_degradation` also requires a measured full-set reference to check that constraint. The critic receives the publication as its primary reference and a separate matched execution for the relative constraint. Record both in the writing evidence. The baseline has no engineering loop. Each decision by `subset_critic` or `full_set_critic` permits at most one completed `subset_engineer` or `full_set_engineer` repair, respectively. Carry the revised hypothesis with the code to the next evaluation. Permit up to two such decisions per candidate stage. A full-set repair of an evolved candidate can edit the union of its original change plan and the approved full-set changes. The first full trial cites the approved subset trial as its direct parent. The full-set coder can reuse its snapshot or edit declared scaling paths. The full engineer can revise the method after full evaluation. Screen successful measurements for task compliance. |
| Select and ablate | The selector sees eligible full-set successes. Use the incumbent’s verified full-set result as the common reference for removals under the same protocol and seeds. Only the removal runs enter the ablation results. The planner can use the five to six experiments reported in Table 15 as guidance. Reserve resources for every selected plan. Execute each plan and exclude task-rule violations. Give the Ablation Critic all compliant results together, including confounds and diagnostic limitations. It may reject gains attributable only to conventional training changes. Allow one refinement attempt and repeat ablation after strict improvement. |
| Draft | PaperOrchestra runs its literature and plotting agents in parallel after outlining. The section writer and internal reviewers produce the manuscript and PDF. The initial writer permits up to three complete attempts after ordinary exceptions. Send the compiled submission directly to ScholarPeer. Preserve the original TeX, PDF, experiment inputs and subsequent revisions. |
| Review and rebut | Use the raw ScholarPeer score on a 1–10 scale. Stop at 8 or above. Below 8 the planner receives the entire report. As in Table 5, round zero is the initial assessment. Allow up to two rebuttal and re-review cycles. |
| Meta-review | Review the exact submission and latest ScholarPeer report. `Accept` ends refinement. `Refine` permits one attempt to improve the method. Strict improvement triggers new ablations, drafting and review. Retain the previous reviewed outputs when the new method fails to improve or establish attribution. |

### Seed and scaling decisions

The limitation verifier can approve any number of supported findings. After
16 unapproved rounds the controller stops, following the general failure rule
in Listing 1. Each accepted seed requires a positive novelty score and an
explicit acceptance decision. Zero denotes no novelty on the local scale.
An exact duplicate of a rejected proposal receives its prior feedback without
another search. Model calls, elapsed time, tokens and index requests remain
bounded. A generation or verification call cannot spend the reserved budget
for finishing the study. A partially filled pool cannot advance.

When the configured indexes return fewer than two distinct works,
record the shortfall and request a broader query or a fresh proposal. No
novelty judgment is made on that result. Authentication, parsing and transport
failures retain their error status. Exact duplicate checks normalize whitespace
and canonical Unicode while preserving case and mathematical notation.
Reserving distinct seeds for future rounds is a local diversity rule.
The evolver and selector receive full diagnostic logs when the serialized input
fits. If necessary, preserve both ends within the available space and archive
the original logs and a record of the omissions. Setting the log allowance to
zero disables log presentation.

The standard runners switch datasets through the evaluation protocol. The
adapter declares the scale-specific edit scope. The CSV runner derives it
from the active training entry point. Prepared tasks use the editable recipe
modules, excluding fixed code and interfaces. Each scope is intersected with
the approved parent paths. An empty scope permits snapshot reuse only.
Adapters accepting a function body validate the assembled program. The
original proposal and executed source remain independently inspectable.
File boundaries and parent digests are checked automatically. The meaning of arbitrary edits still needs
review. Older manifests can contain a fixed proposal limit or a different
scale-up contract. Replay them with the source revision that created them.

### Review evidence and stopping

Live runs verify the bibliography of the selected TeX compilation. The worker
records expanded citation keys from the auxiliary file, resolved keys, BibTeX
entries and the database digest. The final reference check can request a
grounded edit from the Writer. Failed compilation uses the
writer retry policy. Synthetic runs use a literal TeX scanner. Other engines
and the scientific meaning of citations need separate evaluation. The
alignment check uses the actual materialized source, declared fixed files,
measured evidence, history, attribution and submitted manuscript.


The [ScholarPeer paper](https://arxiv.org/abs/2601.22638v2) describes a
literature survey, three expansions and ten question–answer pairs. The
controller uses 20 scheduled calls per review. The initial survey requires
30–50 references. With OpenAlex and Semantic Scholar, the survey, expansions
and claim-specific novelty searches filter for arXiv or top-tier conferences.
Venue matching combines recognized aliases with names proposed for the domain.
The baseline scout uses its own three-year search. The controller retains dated
retrieval receipts and selected source IDs. Venue matching and the division of
questions across claims are implementation choices.

Each review has local concern IDs. Distinct questions and weaknesses can also
be addressed by the planner when structured concerns are absent. If an ID recurs with different text or a
different category, the controller preserves the original report and assigns
a distinct ID for downstream tracking. A low score alone authorizes no invented
concerns. The planner may submit an empty plan or document unsupported requests.
The planner chooses the number of supplementary tasks for the supplied
feedback. It can request a repeat, a matched comparison or a standalone
`reviewer_experiment` derived from the selected source. The rebuttal coder
implements the requested change and runs it under the approved evaluation
contract. Preserve any coding, execution or compliance failure in the response.
The controller accounts for distinct execution arms and checks
shared runs once. It keeps every response across review cycles, including
reasons a requested task could not run. Each group of concern IDs and each
diagnostic request must still fit the execution contract. The enhancer
receives the review, measured results and limitations. A failed
comparison supplies no measurement. A successful arm can still support another
completed plan. A specification violation excludes the affected comparison.
Missing execution provenance or an unauthorized edit stops the handoff. The internal score threshold determines
when to stop reviewing. Publication decisions remain separate.

A request to refine the method after ablation or meta-review goes to a
single full-set engineering workspace. It returns a hypothesis, change plan
and patch together. The agent invokes the execution tool, which supplies the
incumbent and revised measurements to a separate comparison agent. Keeping
the revision requires strict improvement and a favorable comparison.

### Drafting after an unsuccessful refinement

Follow the Result Compare branch in [Figure 7, page 9](https://arxiv.org/pdf/2609.19644#page=9)
and [§3.4](https://arxiv.org/html/2609.19644v1#S3.SS4).
When a revision ties, loses, or fails promotion, keep the incumbent and send
its observations to the initial drafter. A promoted revision goes through
ablation again. When the refinement allowance runs out, draft the retained
method. The ordinary peer review, rebuttal, meta-review and integrity checks
still apply.

A `Refine` judgment without supporting control IDs permits descriptive
reporting only. The writer must disclose the unresolved attribution, adverse
results and limits of the comparisons. The audit binds the handoff to the
retained candidate, critique and observed controls. `development_improvement`
describes the development comparison. It does not certify the proposed
mechanism. Explicit rejection, missing usable measurements, and invalid
evidence retain their existing stop conditions.

Fresh studies go straight from a failed comparison to drafting. If a
checkpoint already contains an additional isolation batch, replay its
committed design and include the new and earlier observations together,
including null results. Archived studies remain pinned under ordinary resume.

### What the audit establishes

The [integrity evaluation in §4.2](https://arxiv.org/pdf/2609.19644v1#page=14)
includes a compliance check immediately after execution. A violating
candidate cannot progress. After the final meta decision the retained
submission undergoes a reference check against retrieved records and a
coding-agent review against its actual implementation. The Writer can
address outstanding findings in up to three successive edits, each based on
the latest audited manuscript. Each edit is compiled and checked again.
The paper leaves this bound unspecified. Each step retains its own source,
feedback, tool receipts and verdict. The accepted method, data, original
ScholarPeer review and measurements remain fixed throughout recovery.

The coding agent checks the number index when staging an alignment report.
Derived statistics need input observation IDs. Other non-score categories
require an empty ID list. An incomplete or duplicate mapping is returned to
the auditor for correction within the same tool session or the existing
output-correction allowance. The validator never assigns evidence by value.
A failed scientific finding still requires the Writer and a new review.
The final auditor receives the same frozen, non-final method and protocol
context, typed inventory and research history available to the Writer.
Execution receipts, evaluator duration and paired timing are separate records.
A source digest cannot substantiate descriptions of omitted code. Replay
checks the shared context against the frozen ledger. Previously issued
requests retain their original evidence scope.

Unresolved findings prevent delivery. ScholarPeer's original review remains
attached to the exact manuscript it assessed.

The publication comparison uses the aggregated full-grid result and the
published value. For maximization, subtract the published value from the measured result. For
minimization, reverse the subtraction. Divide by the absolute published value
and multiply by 100. A zero published value leaves percentage gain undefined.
Such a result still counts toward the number of successful tasks if the
method meets the success criteria. Gain statistics omit undefined values.

### Submission identity

If a concern recurs, its response carries forward completed experiments,
including when another request cannot be fulfilled. A method change starts a
fresh review history. Rollback and resume reconstruct only the retained
method's active reviews and diagnostics. Prior methods remain in the audit trail.

Meta-review receives the exact reviewed manuscript and latest peer report.
The retained submission and any final correction have distinct evidence
references. The research result contains the selected candidate and the final
manuscript. No additional protected split, candidate freeze stage or final
grading call participates in this workflow.

### Post-hoc score verification

```sh
uv run --frozen scientisttwo live verify-scores runs/study
uv run --frozen scientisttwo live audit runs/study
```

The first command re-executes the selected method, its comparison and
supplementary measurements, and other local observations identified in the
submitted results. It makes no model calls. It applies to standalone local
campaigns under their original time and experiment limits. The parent suite
controls the budget for a suite assignment. Each distinct measurement uses
one experiment slot. A second
invocation verifies saved results and reuses completed checks. Grid scores
are checked by cell, seed and aggregate under the declared tolerances.

The audit command checks saved evidence. It reports `not_run` and zero
verified replays until verification actually runs. A failed verification
does not change the manuscript, earlier decisions or the campaign outcome.
Check `posthoc_score_verification` and `verified_score_replays` separately.
The existing final alignment reviewer identifies local scores in the
authoritative TeX, including repeated values, and distinguishes them from
other numbers. Each reported metric points to the observation and its
aggregate, seed or grid row. The receipt preserves exact source offsets and
a link to the replay proof. The check respects display precision and verifies
raw metric values with the task tolerances. Missing and duplicate positions
invalidate the receipt. The classification of scientific claims still depends
on the reviewer. The scanner cannot interpret arbitrary TeX macros or pixels.
The reviewer gives a reason for each group of other numbers and identifies
the inputs to local derived statistics. The existing Writer correction can
address a missing subject or a score mismatch before replay. Supplied results
and identified historical observations are in scope. Only archived manuscripts
without this index use the conservative numeric search through history.

`coe_report_refs` preserves the review before any Writer correction and
each follow-up report in order. `result_stands` requires a
`pass` for score verification, specification compliance, reference
verification and method-code alignment in `coe_checks`. Missing, failed and
unverified dimensions leave the verdict false. This post-hoc assessment does
not change the research decisions.

## Inspect, resume and audit

```sh
uv run --frozen scientisttwo live inspect runs/study
uv run --frozen scientisttwo live resume runs/study --allow-live --allow-literature-network
uv run --frozen scientisttwo live audit runs/study
```

Resume uses the original implementation, budget, run directory and deadline.
Keep the manifest and source snapshots intact. Inspect uncertain billable
operations, pending literature requests and completed experiment receipts before
retrying. A completed scientific stop is terminal. The optional
[watcher](live.md#automatic-recovery) can monitor an active campaign.

Inspect `summary.json` and the content-addressed records referenced by its
`scientisttwo` section. Outcomes include `no_successful_idea`,
`unsupported_contribution` and `development_improvement`. The last identifier is
retained for compatibility. Check `scientisttwo.evaluation` to distinguish
`original_benchmark_grid`, archived development runs and synthetic tests.
Blocked, interrupted
and budget-limited runs remain incomplete. A failed execution cannot establish
an ablation result.

## Single-node H100 study

The [ten 2026 research topics](h100-2026.ko.md) use one allocated H100 per
execution. Each catalog entry specifies the source paper, author commit,
selected table cell, parameter ranges and resource settings. The research
questions and limits are independent design choices.

```sh
uv run --frozen scientisttwo workflow h100
uv run --frozen scientisttwo workflow h100 h100-emnlp26-01
uv run --frozen scientisttwo live create native.json study.json \
  --h100-topic h100-emnlp26-01 --development development.json \
  --compiler-image "$SCIENTISTTWO_PDF_IMAGE"
uv run --frozen scientisttwo live check study.json
```

Supply a prepared workspace with an explicit single device and the matching
metric and direction. Pin data and weights locally. The preset supplies the
problem and defaults for development fields, resource limits and budgets.
Check the allocation before launching. To use your own resources, seeds and
metric constraints, export the inputs with `workflow h100 --output inputs` and
select a file with `--problem`.

## Optional 107-paper evaluation

The [Appendix A.1 roster](https://arxiv.org/pdf/2609.19644v1#page=28)
contains 107 separate research problems. Each requires prepared data, code,
an evaluator, an adapter and a budget. The repository checks title fingerprints
and roster coverage.

```sh
uv run --script scripts/scientisttwo_roster.py scientisttwo-v1.pdf > roster.json
uv run --frozen scientisttwo workflow paper-summary runs/paper-* > coverage.json
```

Use the original title and ID for each task. The summary rejects duplicates,
synthetic runs, altered evidence and mixed rosters. It withholds the overall
success rate until every input has a scientific outcome. It reads attached
[Stanford reviews](stanford.md) and groups independent Codex estimates by
calibration. For separately obtained decisions, pass `--held-out reviews.json`
to `workflow paper-summary`. Each array entry needs `benchmark_id`, `reviewer`
equal to `Stanford Agentic Reviewer`, `pdf_sha256`, a numeric `score` and a
boolean `accepted`. The importer checks submission identity and duplicates.
The provenance of an externally supplied decision remains the user's responsibility.

## Offline tests

```sh
uv run --frozen pytest -q tests/test_scientisttwo_v1.py tests/test_paper_*.py \
  tests/test_openalex_s2.py tests/test_scholarpeer*.py tests/test_stanford.py
```

These tests use synthetic model responses, search results, training and PDF
operations to exercise the controller and bundled writer. Their passing status
provides no measured benchmark result or review acceptance rate.

### Dedicated PaperOrchestra model

For a new direct local ScientistTwo v2 Codex study, set
`workflow.paperorchestra_codex_model` in the study specification before
preparation. For example, `"gpt-6.2-sol"` routes all PaperOrchestra calls
including outline, plot planning, internal review and revision to that model
at `max` effort. Research, external reviews and meta-review retain the study
policy. Omitting the setting preserves the original role routing.
The local policy, run specification, runtime report, per-call logs and
dispatch receipts must agree. An already frozen run cannot switch models
through ordinary resume.
