# Revise an existing paper

`scientisttwo revision until-accept` continues a supplied TeX manuscript using
the review and method refinement schedule from [ScientistTwo §§3.5–3.6 and
Appendix A.2](https://arxiv.org/html/2609.19644v1#S3.SS5). It shares the
`paper` profile's limits. The discovery pipeline remains unchanged.

1. ScholarPeer reviews the submitted version. Below 8/10 the controller plans,
   runs and critiques supplementary experiments. It edits and recompiles the
   paper using verified evidence and repeats the review. Each method gets an
   initial review and at most two rebuttals.
2. At a score of 8 or higher, or after the second rebuttal, the meta-reviewer
   judges the last reviewed manuscript and its actual review. Only its
   `Accept` ends the workflow with `meta_accepted`. A low score remains visible
   even if the final meta-review accepts after both rebuttals.
3. A `Refine` decision can trigger one method change per campaign. Before
   execution the planner specifies a hypothesis, incumbent, objective,
   direction, full evaluation population and protocol. The worker compares
   both methods using the frozen materials. A strict measured gain and
   favorable checks are required. The controller then plans matched component
   removals and runs the same implementation for each control. The intact
   result must reproduce. Attribution requires a measured loss on removal
   and support from the ablation critic. Under [§3.4](https://arxiv.org/html/2609.19644v1#S3.SS4),
   an ablation critique can request one further change within that method
   cycle. It must strictly improve on the previous candidate, then undergo
   a new ablation plan and evaluation. This does not reset the meta budget.
4. A verified method change gets a new draft based on the existing source and
   a fresh peer cycle, including its own final meta-review. An infeasible
   comparison, tie, regression, invalid result or unsupported attribution
   keeps the last reviewed manuscript (`retained_incumbent`). A second
   `Refine` ends with `refinement_limit`. Neither outcome is acceptance.
5. The retained submission goes through the four integrity checks in
   [ScientistTwo §4.2, Table 7](https://arxiv.org/html/2609.19644v1#S4.SS2).
   The original peer scores and meta decision remain attached to the submission
   that the reviewers saw.

This adaptation preserves the supplied title and template and runs offline
Python on a frozen archive. It cannot collect new observations. A descriptive
study may have no defensible optimization objective. The controller checks
arm sizes, unit digests, finite measured differences and code identity. The
generated program reports these measurements. Model reviewers assess the
meaning of the objective, data coverage and validity of the implementation.
Independent scientific verification is still needed. Repeated adaptation
introduces selection bias. Scores cannot estimate conference acceptance.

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

By default a new revision or CoE experiment can use the remaining campaign
time. A long run can leave too little time for later reviews. Set
`experiment_seconds` to impose a shorter per-experiment limit. Resuming a
frozen campaign preserves its original settings, including a legacy implicit
900-second limit. No experiment resets or extends the campaign deadline.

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
trace and review. Intermediate peer rounds have `meta: null`. The flag
`meta_for_decision` identifies final meta-reviews. Plans, generated Python,
execution receipts, critiques, evidence and edits remain in the parent
round. Method comparisons and ablations use separate `method-*` files.
`result.json` records the terminal outcome and the exact retained submission.
An interruption or resource limit can leave a run without this file.
Failed dispatches consume the original budget. Tokens are an observed stop
threshold. A verified cancelled local Codex turn with no output can use the
remaining retries. Such a call may incur charges of unknown size. An old
timeout receipt without proof of cancellation requires the explicit
termination check described below.

Run the same command with the same input and output directories to resume.
Recorded model and experiment results are reused. Unresolved in-flight calls
block duplicate dispatch. After a reviewed implementation repair,
`--resume-with-fix` records a new source identity while retaining the
original project, scores, operation hashes, deadline and limits. Changed
requests cannot reuse existing completions. Use a separate run for a
different project or scientific protocol. An exhausted budget, unavailable
execution, repeated invalid revisions or an integrity failure stops the loop
without declaring acceptance.

On the first explicit upgrade from the former score-only workflow, the
controller freezes the historical meta calls and started rebuttals in the
revision schedule. Existing intermediate meta-reviews remain attached to
their manuscripts and their original downstream requests. They do not
consume the final method refinement. The workflow replays the recorded
prefix and counts prior rebuttals before making new calls. A saved score
of 8 with a final `Refine` now continues to the method comparison within
the original budget. Review the version change before using
`--resume-with-fix`.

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

### Keep an approved revision open across controller changes

A new project uses its finite launch configuration. With explicit approval
to remove local spending and time limits for an existing revision, use
the same manifest and output directory.

```sh
scientisttwo harness run PROJECT OUTPUT --resume --resume-with-fix --open-budget \
  --allow-live --allow-experiments --allow-literature-network
```

Use the original literature permission and effort settings. For an active
controller, add `--wait --takeover` to request release between operations.
The harness checks the frozen project, original clock and settled operations
under the campaign lock. A verified release, including a legacy v1 receipt,
follows that campaign when another controller resumes it. Subsequent resumes
can omit `--open-budget`. The original launch configuration stays in the
ledger. Status reports the previous deadline separately and shows null for
the active deadline, model and experiment timeouts, call and token ceilings.
This supersedes a saved coding timeout such as 5,400 seconds. It leaves
provider limits, access permissions, resource isolation, output safeguards,
review decisions and scientific stopping rules in force.

The response-only runner watches for repeated reconnect notices followed by
three minutes without new output. Silence alone cannot cancel a turn. Before
retrying, it checks that the whole process group exited, the response file
is absent and the final event streams contain no work or refusal. A known
startup advisory is harmless when a real deadline expires or a disconnect
is verified. The initial call and at most three retries share the same
request and remain individually accounted. A partial or ambiguous response
still blocks automatic dispatch.

If a local Docker integrity replay loses its receipt, an approved open
revision can recover after the earlier owner releases its lock. The
harness checks that the local worker has stopped, Docker is healthy and
the exact code, task, image and read-only materials match an admitted
experiment. It records the lost reservation as failed and runs the same
verification in a new reservation, with at most three retries. A measured
failure, an outstanding model call or an ambiguous worker cannot take
this route. Provider access and Docker Desktop must still be available.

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

### Resume a call you deliberately stopped for an upgrade

Use `--resume-with-fix --retry-interrupted-call FILE` only if you personally
stopped the local child, verified that its process group exited and observed
the controller record a discarded status-1 failure. Use the redacted
`operation` and `diagnostic` JSON format described under usage limits.
An unknown or network diagnostic alone cannot establish termination.
This option attests to the operator's check and verifies the full exception
digest, empty error-code list and remaining attempts. It never retries a
running operation. Unknown usage, prior failures and the deadline remain.

### Apply high reasoning to all subsequent roles

Use `--all-high` on `revision until-accept` or `revision resume` to select
high reasoning for every future local Codex invocation, including experiments
and reviews. This persists across resumes. Model routing stays unchanged.
The ledger records a boundary over all previous operations and verifies
each request using the effort in force when it was made. Report this change
when comparing review scores. Prior reviews are reused without rescoring.

### Resume after a cleared usage limit

A CLI exit with a rate or usage limit remains blocked by default. The broad
category can also indicate a context limit. Check the local process has
exited and available account capacity before using the remaining attempt.
Pass `--retry-after-limit FILE` to `revision resume` with a small JSON object
containing `operation` (the exact last operation from status) and `diagnostic`
(the redacted JSON object after the discarded status-1 exception). Supply
only the fixed diagnostic fields and stream hashes. The controller checks
the full error digest, binds the confirmation to that failed operation and
retains its unknown usage. This never retries automatically on another
limit. It cannot reopen a running claim, an exhausted attempt sequence,
an explicit insufficient-quota code or an authentication failure.

### Continue after a failed coding request

When status reports `confirm_discarded_rewrite`, verify that the local
process group is gone. Pass `--discard-timed-out-rewrite OPERATION` to
`revision resume` to leave the full rewrite failed. This requires a discarded
timeout on its fourth dispatch and at least one remaining program attempt.
The failed call stays closed. When an executed program needs repair, the
next ordinary attempt asks the coder for numbered line edits against the
prior source and critique. The controller applies the
edits, executes the entire program and submits the result to the same
critic. Invalid edits consume a program attempt. Only approved results
can support revisions. The four-program limit, evidence rules, model
budget and deadline remain unchanged.

If no implementation exists yet, the next ordinary attempt requests a
complete program for the same task. This handles initial generation and
requests for additional material, including a previously authorized archive
transition. The same rule applies to initial full-set implementation.
The ledger replays the frozen plan, selected files and prior feedback.
The controller advances the program counter and records no experimental
result for the discarded slot. A missing or inconsistent execution receipt
for an existing source cannot authorize a fresh implementation. Exhausting
the final program slot cannot create more attempts.

An earlier timeout after a supplementary coder requested files can leave
a task without any executed implementation. When status shows both
`confirm_local_termination` and `can_split_next`, first check the local
process group has exited. The normal retry remains available. Choosing
`--discard-timed-out-rewrite OPERATION` instead forfeits the timed-out
program slot and its remaining dispatches. Only this task switches to
function assembly in its remaining slots. The controller checks the
frozen request and prior ledger for any execution or earlier assembly,
even if a new file request obscured a previous execution. The same
single-worker execution, screening, critic and budgets apply.

For an already executed supplementary program, `can_edit_next` instead
allows the same explicit timeout discard to switch the next existing slot
to numbered line edits. The task, source text and digest must match the
immediately preceding execution. A failed execution, rules rejection or
critic request remains in the recorded history. The complete edited program
must run and pass all applicable checks. Neither optional path is selected
by a normal retry or by an unconfirmed network failure.

One bounded delivery fallback applies to an unfilled final supplementary
slot. If all four dispatches of the identical full-program request failed,
the last one has an exact confirmed timeout or network receipt, and there
is no source to repair, the corresponding discard command can authorize
assembly in that slot. The planner partitions the same fixed task into
two to five independent functions. The planner and coders receive the
task, protocol requirements and selected archive context. The original
request remains sealed. The controller joins the functions for one worker
execution, followed by the original compliance screen and experiment critic.
All planning and coding calls count against the same budget and deadline.
There is no fifth slot, repeat of an executed program, new hypothesis or
additional review. Failed assembly cannot supply evidence. An interrupted
assembly resumes from the existing function receipts.

If the fourth dispatch ends with a failed Codex turn or a discarded
status-1 exit and status reports `inspect_failed_call`, check that the local process group has exited.
For a network-only failure, pass `--discard-network-rewrite FILE` to
`revision resume`. Use the same two-field receipt format as for usage limits,
with the diagnostic from that failed turn. The controller matches the
recorded error digest and requires exactly the network category and an
empty event error code list. The same program and budget limits apply.
An uncertain completion or missing diagnostic cannot authorize this step.

### Fit an overlength revision

If the last full edit compiles but exceeds the specified page count,
the editor can propose one ranked set of independent prose condensations.
The controller filters them by original line, length, numeric literals,
math, commands and citations. It tests cumulative batches of six changes
(up to eight builds) with the original compiler, page requirement and
review checks. The first passing build is retained. The remaining choices
are never scored. The proposal, selected lines and document hashes are
recorded. No passing build means no further review. This pass consumes the
same model and time budgets. Mechanical checks cannot establish semantic
equivalence. Authors should verify the wording of the condensed passages.

If all applied reductions still produce a verified overflow, the editor
can receive up to two further sets of per-line length targets. Each targets
up to 48 paragraphs and uses the same batch size and compilation checks.
The targets account for protected literals and the original paragraph
length. A later pass cannot shrink a line below 45% of its original length.
This backoff does not apply to a compiler error or an undersized document.

After persistent verified overflow, the typesetter can relax fixed
single-column figure and table anchors from `[H]` to `[!htbp]` in progressively
larger suffixes of the float list, then try conventional top, bottom or
float page placement (`[!tbp]`) for the full set. At most seven placements are tried. It leaves
the class, fonts, margins, captions, figures and prose intact. The first
placement passing the original compilation checks records its changed lines
in `page-fit-selected.json`. Check figure proximity and reading order before
submission. This fallback is intended for templates permitting ordinary
LaTeX float placement.

### Resolve an annotated path in a sealed proposal

If a method plan failed before any comparison because its filename field
contained a trailing unavailability note, check the original inventory.
Use `revision resume` with `--resume-with-fix --resolve-annotated-paths`
only when each annotated entry names a unique existing frozen file.
The controller replays the original outcome offline, checks its receipts,
and removes recognized availability notes only. It cannot add a new file,
replace an absent source, revise the hypothesis, change the target or
repeat an empirical decision. No earlier score is regenerated. The original
result and failed proposal remain on disk. The linked continuation writes
`method-resolved-*` receipts and `result-resolved.json` under the same limits.

For a subsequent method refinement with a fully executed incumbent,
`--discard-timed-out-rewrite` can also abandon a confirmed terminated
full-source request before all transport retries are used. This forfeits
the entire implementation slot. The next slot starts from numbered lines
of the verified parent. The original parent is executed unchanged in the
comparison. The new implementation must still pass full-set replication,
a strict gain, controls and independent attribution checks. This option
for early termination requires a verified incumbent.

### CoE integrity audit

Both revision commands use the same audit by default. Allow time, model
calls, experiment slots and search requests for these checks within the
original campaign limits.

* **Specification compliance.** A coding reviewer screens every new successful
  supplementary experiment, method comparison and ablation before promotion.
  A required fix withholds the measurements. The execution receipt survives.
  Retained experiments from before an upgrade receive a retrospective check.
* **Score verification.** The worker independently executes retained programs
  with the corresponding frozen inputs and compares the complete JSON output.
  For an inherited study, a supplied `materials/reproduce.py` runs in the same
  isolated worker and should print a single nonempty JSON object or array of
  measurements. This is an executable entry point. Include only reviewed code.
  The alignment reviewer links local scores to replayed results using JSON
  pointers. The shared score binder checks occurrence coverage, units and rounding.
  Missing evidence cannot establish a pass. Variable execution times or other
  nondeterministic output fields can cause a mismatch.
* **Reference verification.** The controller resolves literal citation and
  bibliography keys, looks up titles through OpenAlex and Semantic Scholar
  under the publication cutoff and supplies retrieved metadata to a reviewer.
  Use standard BibTeX titles or inline bibliography entries with the title
  in the first `\newblock`. When a subtitle separator or length limit
  prevents a literal title search, the lookup uses bounded title keywords.
  The retrieved title must still match the entire normalized bibliography
  title. Unsafe queries stay unresolved. Unresolved keys prevent a pass.
* **Method-code alignment.** A coding reviewer compares the submitted TeX
  with executed source and results. The writer can make one corrective
  pass using the reports. A compiled correction receives a fresh citation
  and alignment check against the same replay evidence. The files
  `coe/corrected.tex` and `coe/corrected.pdf` remain separate from the peer
  submission and have no additional peer verdict.

Inspect `coe.json` for the audited hashes, evidence references, individual
outcomes and `result_stands`. Only four explicit passes establish the latter.
The path-resolution continuation uses `coe-resolved.json`. A terminal
`result.json` can coexist with a pending audit. Resume the same campaign
to continue a stopped audit. The checks cover the supplied implementation
and machine-readable TeX. They cannot certify unprovided code, rasterized
figures or the correctness of a reviewer's interpretation.

### Optional numerical check after each edit

Add `--verify-numbers` to `revision until-accept` or `revision resume` to
enable this extra check for new drafts. It defaults to off and persists
once enabled. Previous audit receipts stay replayable. The final CoE
score verification runs independently of this setting.

Before the next ScholarPeer review, the revision controller checks the
compiled candidate, including the output of page fitting. A separate
numerical auditor receives changed numerical lines, the candidate TeX and
validated measurements. It links reported values to evidence IDs and JSON
pointers, explains contextual numbers and flags discrepancies. The controller
checks literal coverage including duplicates, finite numeric types, signs,
unit conversions and rounding to within half a displayed unit. The report
`numbers-<attempt>.json` binds the parent and candidate, PDF, archive and
evidence hashes. Historical revisions sealed before this upgrade retain their
original receipts. They are not retroactively certified.

This is a consistency check within manuscript enhancement under
[ScientistTwo §3.5](https://arxiv.org/html/2609.19644v1#S3.SS5).
A mismatch consumes the existing edit attempt and supplies feedback.
When a fitted draft fails this check, the writer gets up to two focused
corrections against the fitted text. The original rejection remains in
`numbers-fit.json`. A distinct correction must compile within the page
limit and pass the same check against the original parent and evidence.
The controller retains separate `numbers-fit-fix-<attempt>.json` receipts
for checked corrections. If the last correction only overflows the page
limit, it can use the same bounded section fitter once with separate
`correction-` receipts. The resulting text must clear the original
numerical check. An unresolved numerical mismatch can trigger the evidence
reconciliation below. Other failures stop before scoring. This grants
no additional votes, acceptance rules, rebuttal rounds or campaign budget.
Selecting the right measurement and distinguishing background from new
results still require judgment. The check does not extract raster figures,
reproduce data collection or prove the validity of an experiment.

#### Recover missing evidence before scoring

A completed numerical mismatch that survives the ordinary correction path
enters one bounded reconciliation inside the same peer round. Resume a
stopped run on updated code with `revision resume`, the original options
and `--resume-with-fix --verify-numbers`. Do not edit any stored receipts.
The same outcomes replay without repeated execution. No new peer ballot,
campaign budget, deadline or method change is authorized by reconciliation.

A planner assigns up to three checks. The offline worker receives the frozen
archive and the validated measurements for this revision as `verified_inputs`.
Those operands are part of the recorded script so that the final audit can
replay the exact calculation. The coding reviewer and experiment critic
screen executions before use. Report archived observations and computations
as such. Neither constitutes new independent validation. Reconciliation
cannot supply unavailable measurements, prove source authenticity or turn
an exploratory comparison into a confirmed result.

The writer has up to three edits of the rejected draft. Exhausting the
paragraph fitter on one overlong edit returns the measured overflow and
lengths to the writer within those three attempts. It does not re-run
evidence checks or suppress compilation timeouts or integrity errors. The original
rejection and separate `reconcile/` receipts remain available. The controller
requires a distinct, compilable correction, exact literal coverage on changed
lines, and a measured link to a reconciliation result. In these new checks,
commas in conventionally grouped integers are normalized. Use explicit spaces
between list elements to avoid ambiguity. The auditor still decides whether
the selected cells and exemptions are appropriate. Unresolved discrepancies
stop before the next review. The final four integrity checks remain separate.

For a repeated, discarded reconciliation coding timeout before an executed
parent exists, `revision status` can offer `confirm_discarded_rewrite`.
After verifying that the corresponding local process group is gone, use
`--discard-timed-out-rewrite OPERATION`. This forfeits the current program
slot. The next remaining slot and subsequent coders in this reconciliation
omit the full manuscript and duplicate archive notes. The original task,
data, requested files, audit findings, operands, budget, previous failures,
critics and evidence requirements remain unchanged. A running claim or
unconfirmed timeout cannot authorize this transition.

If compact generation also times out or exits with a discarded network-only
failure before any worker execution, confirm termination and use the
corresponding discard option. For a network failure, supply the original
redacted diagnostic via `--discard-network-rewrite FILE`. It must match the
operation and recorded failure digest. This can spend a remaining program slot
on two to five independent function bodies for the unchanged task. Those
functions are assembled without executing them on the host. One worker
runs the combined program within the original limits. The same specification
reviewer and critic check the complete program. A function is never promoted
as its own experiment. No extra peer votes or experiment slots are created.

If every planned task exhausts its attempts without a validated result,
`revision status` reports `evidence_exhausted` and the affected phase.
The controller binds its stop to the rejected evidence and operation
count. A repeated resume will not issue another model call or peer score.
Inspect the recorded limitations and missing inputs before defining a new
study. A task without verified evidence cannot support the revised paper.

If measurements qualify but all three corresponding manuscript amendments
are rejected, status reports `reconciliation_exhausted` and
`inspect_amendments`. The controller binds the rejected proposals, numeric
reports, prior verdict and ledger prefix before stopping. An ordinary
resume cannot reopen this stage or send the failed draft for review.
This is distinct from exhausting the experiments without verified evidence.

#### Resolve outstanding findings in the final rejected numerical audit

When `revision status` reports both `reconciliation_exhausted` and
`can_resolve_numbers`, a campaign may opt in to one bounded resolution pass.
Inspect the rejection and remaining budgets first.

```sh
scientisttwo revision resume project/job.json campaign --resume-with-fix \
  --resolve-numbers --allow-live --allow-experiments --allow-literature-network
```

This extension to ScientistTwo §3.5 stays inside the current rebuttal.
It pins the rejected amendments, prior verdict, project and operation
prefix. The last rejected TeX, compiled PDF, findings and evidence must
replay exactly. A final build failure without a numerical audit is ineligible.
Use the ordinary resume flags without `--resolve-numbers` after activation.

The planner assigns each original finding exactly once. Missing evidence
can trigger up to three checks with fixed files and operands, the same
screen, critic and exact rerun as evidence strengthening. Each check has
at most three program attempts. An unavailable result must remain explicit.
The writer gets up to three distinct corrections, using the latest compiled
candidate and its diagnostics. The normal page and numerical gates still
compare against the prior peer submission. When the only remaining defect
is a literal count mismatch, one localized audit can replace the affected
rows. Both reports are saved. The full counter and signed pointer checks
run again and distinct prior measurement bindings must survive. A separate
audit must confirm closure of each original finding and no regressions.
If all three proposals overflow without reaching numerical review, the
controller fits prose in the last sealed proposal under separate fit keys.
The same TeX guards and exact page count apply. Only diagnostics after
a successful fit can trigger up to two targeted corrections within this
pass. Older runs showing `can_fit_resolution` use `--resume-with-fix` once
to bind the stopped prefix and the three exact page-limit receipts. Existing
executed checks and proposals remain frozen. The supervised runner can
replay a direct-only implementation after a prior supervision boundary
when both versions are recorded and no supervision decisions were used.
It seals that prefix without expanding the exemption to future operations.

Failure ends at `numeric_resolution_exhausted`. No extra peer votes,
meta rounds, budget, deadline changes or automatic retries of a closed
resolution pass are authorized.

After a numerical resolution stops with a failed audit, use
`revision diagnose-numbers MANIFEST OUTPUT --allow-live` for a one-time
comparison under the same model and budget. Add `--resume-with-fix` for a
reviewed implementation update. The report maps each initial finding
to an advisory disposition and each remaining issue to its cause and
possible prior source. The command does not authorize edits, alter the
stop, publish a draft, promote measurements or dispatch a peer vote.
Repeated invocations use the same diagnosis receipts. If a historical
source is subsequently verified and a new draft fails, the command
compares that later audit in a separate record. It cannot run a second
source recovery or overwrite the earlier comparison.

#### Strengthen evidence after an exhausted numerical reconciliation

Use `--strengthen-evidence` when creating a revision campaign to enable one
bounded follow-up on a reconciliation with zero verified tasks. For an
existing campaign stopped specifically at `round-NNN/reconcile`, use:

```sh
scientisttwo revision resume project/job.json campaign --resume-with-fix \
  --strengthen-evidence --allow-live --allow-experiments --allow-literature-network
```

This option enables draft number verification. Later resumes use the usual
resume flags without the one-time option. The extension binds the exact
previous verdict, rejected evidence, input identity and operation prefix.
It does not reopen any exhausted program slot or change the model, clock,
experiment and model budgets, peer schedule or acceptance criteria.

The planner assigns every audit finding to one of up to ten independently
scoped checks before the first execution. If every planning attempt was rejected
and the final proposal has only invalid paths, an index-only repair can
resolve those slots against the frozen catalog. An unavailable path is
omitted, never opened. All original issue, operand and minimum source
checks still apply. A finding can include several
measurements. Each check has up to three program attempts. The code reviewer
and critic inspect the original scope, frozen operand provenance and result.
A qualifying execution is repeated in the isolated worker and the complete
JSON output must match. The additional run is a reproducibility check,
not another independent observation. Failures and findings without support
remain explicit. Only a validated result can be linked to a revised claim.
Archive lookup and arithmetic cannot establish independent replication.
Only the originally screened execution is submitted to the final CoE
replay. The normal numeric, page and review gates still apply.

If no check qualifies, `evidence_exhausted` remains terminal. The same flag
cannot authorize a second pass. This is an engineering extension to
ScientistTwo sections 3.5 and 4.2, not a claim that the paper specifies
these implementation limits.

For deterministic project checks, include a reviewed `verify_revision.py`
at the root of the frozen materials. This reserved file runs as experimental
code in the same isolated, offline worker on each compiled candidate.
Define `verify(tex, measured)`, where measured maps evidence IDs to outputs.
Return a JSON object with nonempty `results` and a nonempty `checks` map.
All check values must be exactly true. Report actionable discrepancies in
results on failure. On success the auditor may also reference these results
as `project-protocol`. Use this hook to recompute named table cells,
subgroup ranges or annotations from data, including unchanged rows.
The worker output cap and ordinary experiment and model budgets apply.

### Attach missing records to a discarded supplementary program

After confirming the local process group has terminated, use
`revision resume` with `--resume-with-fix --extend-after-discard FILE`
and the usual live opt-ins. This one-time transition requires a discarded
status-1 network-only Codex exit, no event error codes, the exact latest
failed supplementary coder operation and a remaining program slot. Use
the redacted two-field receipt described above. It never resolves an
unknown completion, modifies an old result, or resets an attempt counter.

Keep the original manifest and materials. Beside `materials/`, prepare
`extended-materials/` with every original file byte-identical, additional
shareable data and a new UTF-8 `SUPPLEMENT.md` (at most 12,000 bytes)
describing provenance, coverage and limitations. Include no credentials.
The ledger binds the expanded inventory and original operation prefix.
Earlier calls replay against their original requests. The next program
slot and subsequent experiments use the expanded read-only archive at
`/src`. The scientific task, existing review and schedule stay fixed.
Preserve both trees for subsequent resumes. Further changes fail closed.

If a later revision has no fixed anchors but inherits ordinary single-column
`[!tbp]` or `[!htbp]` settings, the fitter can toggle the here option in up
to nine distinct groups. It leaves captions, body, margins and all other
placement flags intact. When enabled, the first valid build must pass the
draft numerical check before review. A compilation timeout interrupts fitting
without caching the source as a rejected manuscript.

For continued overflow after line and float placement attempts, the editor
can condense disjoint blocks of adjacent prose within a section. One pass
covers at most three groups of 32 blocks. The controller keeps the original
ordering of numeric literals, inline math and citation commands, rejects
edits outside the selected blocks, and never changes the class, font
size, margins or page count. This consumes normal model and time budgets.
The selected candidate goes through the same compilation and optional numerical
audit as other fitted revisions. This procedure cannot guarantee semantic
equivalence or turn a failed scientific check into acceptance.

### Audit a fixed submission again

Use a new output directory and a separate reproduction project. This command never invokes a writer,
changes a peer decision or grants a new experiment budget to the old campaign.

```sh
scientisttwo revision reaudit study/project.json new-audit \
    --allow-live --allow-experiments --allow-literature-network
```

Supply the usual project, including paper/manuscript.tex, its original paper/manuscript.pdf,
and materials/. Put any additional offline data under archives/NAME/. Each archive is mounted
alone as /src. All archives including materials must be used. Put programs and expected outputs
under bundle/, together with a bundle/audit.json like this one.

```json
{
  "tex": "<SHA-256 of manuscript.tex>",
  "pdf": "<SHA-256 of manuscript.pdf>",
  "trials": {
    "baseline": {
      "archive": "materials",
      "program": "compute.py",
      "task": {"protocol": "Recompute each fold and its aggregate under the frozen split."},
      "dependencies": ["scoring.py"],
      "expected": "original-output.json"
    }
  }
}
```

Programs must produce the normal results/checks JSON. Expected outputs are compared in full.
If expected is omitted, the same program executes twice and both results must match. This
tests repeatability only. Reading a historical record does not establish a fresh measurement.
Include all relevant upstream sources as text dependencies relative to the selected archive.
These are sent to the reviewers together with tasks, programs, protocol excerpts and outputs.
Only supply shareable, credential-free material. The PDF is hash-bound, not recompiled.

Optional bindings are a list of observation_id, metric (a /results/ JSON pointer), field,
percent and zero-based positions from revision.coverage.spans. They are independently checked.
Use aggregate with percent true for ratios scaled by 100 and aggregate_percent with percent
false for archived percentage units. A conflict remains visible even when other numbers lack
evidence. A proposal alone cannot establish a pass.

Optional authorities maps active bibliography keys to exact public identifiers in their entries.
After ordinary indexed search, the controller can check a cited arXiv or ACL Anthology URL,
a public Hugging Face model URL, or a DOI via Crossref. Responses and conflicting index
records remain in the audit. Repository creation and commit dates can differ.

Repeat the command with the identical package to resume. All roles use high reasoning.
The ledger freezes the study, budget and implementation and refuses changed inputs.
Use --resume-with-fix only after checking an implementation change. Inspect coe.json and its
report and scores.details references. The result stands only if all four checks pass.

Large method comparisons are grouped by complete program. Every partition receives the
full manuscript. A separate coverage check reconciles the partition reviews, retaining
all required corrections. An oversized indivisible program remains unverified.

If an older standalone audit stopped on its first large method call with an explicit
discard, check that the CLI exited. Save the logged operation and exact redacted
diagnostic in a JSON object with keys `operation` and `diagnostic`. Resume the same
command with `--resume-with-fix --partition-discarded receipt.json`. This consumes
the failed attempt and uses the original frozen comparison. A successful, running,
unrelated, or unconfirmed invocation cannot be replaced. Subsequent resumes omit
the receipt option. The original deadline, experiment count and token budget hold.

### Correct a sealed audit and verify the new manuscript

Use a live standalone audit with reproducible trial receipts as the parent. Keep the
original reproduction package and the parent directory unchanged. Choose a new sibling
directory for the revision.

```sh
scientisttwo revision refine-coe study/project.json previous-audit corrected-audit \
    --allow-live --allow-experiments --allow-literature-network --allow-archive-excerpts
```

This is a separate post-hoc campaign. It does not assign a new peer score or meta decision.
The controller checks the sealed project, manuscript and all prior execution receipts,
then binds the previous audit reference into the new campaign. Only use shareable study
materials. Archive excerpt permission covers sending catalogue names and selected text
including source files, documentation and table previews to the configured model.
Numbered files are grouped for discovery. A family size is never evidence of a measured
sample size. ZIP members are read in place. No archive is extracted on the host.

The controller reserves one fresh execution per original trial for the final comparison
with its sealed output. From the remaining budget the planner may request up to three
offline supplementary checks. The coding agent writes these programs. Each accepted
result must pass specification screening and an identical independent repeat. Failed
attempts consume budget. Supplemental evidence can explain provenance across trials but
cannot excuse an incorrect implementation. Discarded attempts remain in the ledger.

The Writer uses the prior findings and screened evidence to propose line edits. The
controller checks originally bound line structure, displayed conflicts and the page of a
detectable section heading immediately after a hard break. Compilation runs in the pinned
container. It writes manuscript.tex, manuscript.pdf and revision.json to the new directory.
The final four checks apply to these new manuscript bytes. The numerical reviewer reads
bounded excerpts with global occurrence IDs, together with the reproduced outputs.
Every position must still be accounted for. Missing evidence is reported, and an oversized
comparison cannot silently pass. The coe.json result links the full report and per-position
details. Reading or verifying archived values does not demonstrate independent training.

Resume with the same command. Use --resume-with-fix only after reviewing a source change.
Credentials are read from the environment. No scientific files belong in the source commit.

### Recheck the same refined submission against additional archive evidence

Use a completed `refine-coe` campaign as the parent. Supply the original frozen project
and a different directory for the new ledger. The command does not call the Writer,
change the original experiment, or request another acceptance decision.

```sh
scientisttwo revision reconnect-coe study/project.json corrected-audit evidence-audit \
    --allow-live --allow-experiments --allow-literature-network --allow-archive-excerpts
```

The controller checks the parent source and PDF hashes, original package identity,
experiment requests, sealed outputs and accepted supplement repeats. It runs all retained
programs again. A different output stays a reproduction failure. The same manuscript
goes through all four checks. Previously measured locations are suggestions for
independent review against fresh outputs. No old score is promoted automatically.

The archive opt-in includes file names, selected text, table headers (including gzipped
CSV) and possible links from code or documentation to a data file. Review the data
for sharing before use. These links only guide discovery. Programs must verify full
keys, eligible populations, versions and units in the isolated worker. The catalogue
looks one ZIP level deep. A worker may read additional layers in place.

By default the new audit uses the project experiment limit, reserving one execution
per retained program. To set a separate discovery allowance for this new campaign,
pass `--evidence-executions N` (0 through 48). The bound then becomes the number of
retained programs plus N, within the project schema ceiling. Existing ledgers and
their limits do not change. Model, token and wall-clock limits still apply. Specify
the same allowance on resume. Use `--resume-with-fix` after inspecting a source
upgrade. Failed executions and repeats consume slots.

The planner separates checks by source or calculation. Each candidate gets up to
three attempts within the allowance. An accepted program requires a passing rule
review and an independent identical repeat. A replacement exporter must satisfy
the original task and preserve every existing output field while adding evidence.
The new `coe.json` records superseded execution receipts and unsuccessful attempts.
Missing evidence, unsupported language and unresolved method discrepancies can still
prevent certification. Keep both audit directories for provenance.

When a table exists in multiple releases, new audits supply candidate versions
and nearby manuscript claims to the coder. Check the complete record keys and
the generating protocol before selecting a release. Where earlier scope checks
needed supporting programs, their successful fresh replays precede the original
checks. An archived program alone cannot justify an implementation claim.

For one further audit of unresolved findings, add `--prior-evidence evidence-audit`
to the command above, retain the same corrected parent and use another fresh
output directory. Only approved, repeated, non-replacement discovery programs
from an intact first audit of those exact bytes can carry forward. They require
new execution and screening. The harness starts from the original trials again
for repairs, preserves the prior ledger and stops on a prior replay mismatch.
Budget enough slots for the retained programs. Additional discovery is bounded
to leave space for numerical verification. An oversized context cannot pass.

### Resuming a supervised integrity check

After reviewing a source upgrade, use the original project, output directory,
effort and time limits with `scientisttwo harness run PROJECT OUTPUT --resume
--resume-with-fix --allow-live --allow-experiments --cached-literature-only`.
Use the literature network option instead when a new lookup has been authorized.
A completed submission replays its peer decisions and experimental receipts.
The controller never grants a fresh vote for an unchanged submission.

During CoE correction the Writer can select verified records to repair
unambiguous active BibTeX entries. The harness derives escaped fields from
those records and compiles a separate copy. It binds the resulting assets to
the PDF and passes the actual entries to independent reference and alignment
checks. The corresponding files are in `coe/corrected[-N]-assets/` alongside
the corrected TeX and PDF. The original paper and its score remain frozen.
A comment alone is not a correction. Unavailable or conflicting evidence can
remain unresolved.

The four checks are independent. Exhausting the allowed strategies during
correction preserves the last complete audit in `coe.json`, with a stop
reason and failed or unverified checks intact. After bibliography review,
three consecutive assessments retaining an identical unresolved item
without a reduction in the number of open findings also stop correction. These are operational safeguards.
A nonmatching replay is not repaired by editing text or selecting a more
favorable run. Check `result_stands` before interpreting a completed audit.

New supplementary tasks ask the coder to keep required work deterministic
and fail incomplete runs explicitly. The independent screening prompt checks
for time-driven omissions and variable diagnostics outside the protocol.
These measures cannot guarantee determinism. Replays still compare the full
output, including all checks, and the policy never rewrites an earlier task.

### Check a specifically missing earlier measurement

When a stopped fitted resolution has a recorded comparison and status
shows `can_recover_prior`, use `revision resume` with the normal live flags,
`--resume-with-fix` and `--recover-prior-evidence` once. This path requires
a final failed fitted audit and a specific earlier execution and scalar
reference in the diagnosis. The original source, execution image, method
and archive must still apply. Up to three identified programs are replayed
and screened. The complete JSON must match, and an independent critic must
verify the match to the disputed claims. Without a verified source the
writer cannot run. The original and latest findings are both retained for
closure. Up to two focused amendments may use the recovered operands. Each
accepted link must refer to the specific verified historical pointer.
Unsuccessful recovery is terminal. Prior work keeps its original ID for
the final CoE replay and is never counted as another sample. The existing
study budget, peer decisions and schedule remain in force.

### Author a source-linked revision

Add `--source-linked` to a fresh `revision until-accept` command. This
opt-in workflow for existing TeX manuscripts replaces free-form rebuttal
edits with joint text and measurement assignments. It enables numerical
review and keeps the ordinary peer, meta and final audit schedule.
A supplied starting paper is still reviewed as received. The authoring
contract applies to revised drafts, including method revisions.

To continue a closed, diagnosed prior-source resolution, create a separate
output. The required window in hours is capped by the original project
duration and 48 hours. The original deadline stays recorded in the parent
and the fork lineage. The child inherits all operation receipts, consumed
tokens, prior votes, models, data, project thresholds and call limits.
The fork command has no model or literature access.

```sh
scientisttwo revision fork-linked project/job.json old-campaign new-campaign --hours 12
scientisttwo revision resume project/job.json new-campaign --allow-live \
  --allow-experiments --allow-literature-network --verify-numbers --all-high
```

The controller replays the old schedule and rejected drafts. It binds the
last rejected text and original diagnostics to the frozen executions. A
fork of a fork is ineligible. Regular resume never renews a deadline.

The author supplies ordered selectors on the same turn as the TeX edits.
For example, `p2/results/rate` uses source 2 and the JSON pointer
`/results/rate`, with a factor of 100. The other prefixes are `i` for the
recorded units and `f` for division by 100. Every numeric occurrence gets
its own ordinal. Non-observations have explicit categories. The author
must verify retained assignments. Equal numbers alone supply no evidence.
Only previously accepted results with matching executed source and output
are eligible. The controller tests signed values, units of display,
precision, paths, multiplicity and internal artifact locators before
compilation. It stores program digests, selectors, scalars and locations
in the separate `source-linked` folder. Reader-facing text should explain
the study design, data origin and reproducibility conditions in domain
terms. Do not print file paths, workflow labels or JSON pointers.

A protected prose fit must retain the full ordered numeric sequence.
The independent numerical reviewer inspects the entire manuscript with
its author map, including unchanged claims, context classifications,
conclusions and adverse results. Project-specific checks still run.
An exhausted campaign also requires independent closure of all inherited
findings. The workflow allows at most seven writing/contract-repair turns
and at most three fully reviewed builds per round. A validation failure
does not earn an extra peer review. These bounds are implementation choices
for the revision system, extending ScientistTwo section 3.5.

### Experiments that return partial success

New revisions screen nested completion flags, clock-dependent control flow and
shorter replay arrays. A rule reviewer distinguishes a required timed protocol
from an implementation that lets elapsed time select part of a planned study.
A partial candidate returns to the existing repair loop before admission.
Historical requests and previously sealed reviews remain frozen.

For retained generated code with a complete original result and a partial
replay, CoE records the original discrepancy and can request up to three
anchored repairs. The local Codex coder inspects a read-only snapshot, stages
edits through the ScientistTwo workspace and returns a verified receipt. Only
the isolated worker runs experimental code. The controller reserves remaining
replays and requires room for two replacement runs. The original reference
stays out of the code request. Only varying numeric timing or memory diagnostics
under the top-level execution log may be compared separately, with explicit
approval and independent review. Both runs must record the actual values.
Timing or resource endpoints must stay intact and match. The comparison uses
a copy with only approved scalar values masked, keeping every field name.
Older sealed audit policies replay under their original rules.

The replacement must match the complete reference, pass a specification check
and a separate critique, and match all required fields on a second execution.
The audit records the failed original, retained diagnostic names, attempts and
receipts under each affected execution's workload field. A successful replacement
certifies the corrected implementation only. The original replay stays failed.

### Optional separate appendix for existing TeX manuscripts

Use `revision until-accept --source-linked --separate-appendix` with a
page target. For an ongoing source-linked study, add `--separate-appendix`
once to `revision resume --resume-with-fix` at a completed linked writer
boundary before its next operation. Resume normally thereafter. The
boundary records the existing operation prefix. It preserves consumed
calls, the deadline, all previous writing requests and review decisions.

The writer ranks self-contained secondary prose for transfer. The
controller tries prefixes of those moves with at most two plans per
draft. Selected text and its exact ordered numerical references travel
together. A plain qualitative bridge may remain in the main article.
This replaces the line and section compression passes for new drafts.
Structural elements, citations, cross-references, tables and figures
stay in the article. This mode needs a standalone document start line
and conventional section headings. Projects with custom continuation
layouts are unsupported.

Both documents compile separately. The primary paper must meet its
original page policy and keep all required historical evidence. The
optional PDF has an independent build cache. The auditor checks coverage
and meaning in both documents, including whether the main paper stands
alone. A failed split or audit returns to the existing bounded writer
loop with the full text. Only the main paper goes to ScholarPeer.
The source-linked directory contains appendix TeX, PDF and a separate
source map tied to the main manuscript and PDF digests. This option
does not presume a venue allows extra submission pages or file uploads.

The transfer planner receives character counts and prior page-fit
failures. It can nominate up to 48 optional moves. The estimate only
sizes the candidate pool. Actual, independent PDF compilation determines
the first fitting prefix. Earlier plans replay with their original schema.

The compiler reserves the final primary occurrence of each required
historical result. If both plans fail, one layout fallback uses the last
plan without optional bridges, leaving those required lines in the main
article. Both documents still need a complete independent audit. For an
older source-linked run stopped immediately after the last unaudited
second appendix plan, `revision resume --resume-with-fix --recover-appendix-layout`
enables just that fallback once. It preserves the old stop and its
operation prefix, does not reopen an audited draft, and adds no writer
turns or review budget.

### Addressing the last independent audit

A stopped source-linked run whose **last** operation was a failed
scientific assessment by the numerical auditor can use
`revision resume --resolve-findings --resume-with-fix` with the usual
live, experiment, and literature flags. The audit operation itself must
have completed normally. This option cannot reopen a passing audit, a
reviewed revision, a layout failure, or an earlier stage. Supply it only
once. An interrupted run resumes normally.

This opt-in extension to ScientistTwo section 3.5 preserves the earlier
rejection, operation prefix, deadline, cumulative usage, reviewer votes
and acceptance rules. It assigns stable numbers to the final findings
and replays the exact manuscript, optional appendix, and experimental
records. Each writer patch identifies its document, line, ordered source
selectors and relevant issue numbers. Every finding needs a response
or an explicit unresolved disposition. The main paper must stand alone.
If necessary, the writer can nominate optional transfers of supplementary
detail. Layout recovery preserves mandatory primary measurements. New
prompt text uses UTF-8 JSON without changing the stored request values.

At most five writing or contract repair turns and two compiled audit
attempts share the remaining campaign budget. No new experimental
results are inferred. Every candidate must pass the original project
checks, evidence bindings, compilation, and independent scope verification
of both documents. The auditor must also evaluate each original target
exactly once. Any negative decision or additional finding blocks review.
Earlier independent closure requirements still apply. A passing draft
rejoins normal peer and meta-review. No score is inferred from issue
counts. The focused directory holds the target list, per-turn author
patches, source maps, PDFs and numerical reports with decisions. Inspect
the final report before using any unaccepted draft.

On a deterministic selector failure the next writer turn can repair only
the erroneous rows. The controller diagnoses all broken bindings in a
copy, requires exact row coverage, preserves unrelated edits and issue
IDs, and verifies the entire pair again. If the revised text grew, the
writer may also rank extra optional appendix paragraphs. Such recovery
uses the same five-turn allowance.

After exhausting the ranked transfers, new focused runs may omit optional
newly suggested bridges in reverse priority. This preserves every
transferred paragraph, subject to the same coherence and numeric review.
For a legacy run stopped at the last layout-only repair, use
`revision resume --resume-with-fix --finish-focused-layout` once.
This cannot authorize further writing turns, repeat a completed review,
or change the clock or token threshold.

### Repeated appendix overflow

When a focused revision with a separate appendix overflows twice on the
same text, source selectors and page target, the next available turn
tries a local layout search before requesting another proposal. Earlier
requests replay as recorded. The search ranks intact author proposals
by remaining primary length, tries up to three, and never pools individual
paragraphs across proposals. It uses the existing protected transfer
rules. Only newly suggested optional bridges may be omitted in reverse
priority. Unchanged original text, tables, adverse evidence requirements
and the primary page target remain protected.

Each plan permits up to twelve actual pair checks. Measured overflow
and undershoot steer the search. Float placement may break monotonicity,
so neighboring alternatives are also tried. Only a successful PDF build
and valid source maps for both documents can advance to the unchanged
independent scientific checks. An audit may still reject the result.
The focused directory records the proposal hash, omitted bridge count
and both source digests in the bridge search receipt.

If the search fails, the author receives the formatting problem once
for substantive restructuring. Repeating that same failed manuscript
ends the cycle. A new layout does not earn a new review allowance, alter
the required score or reset usage. This is a local production recovery
within the manuscript enhancement step of ScientistTwo section 3.5.
