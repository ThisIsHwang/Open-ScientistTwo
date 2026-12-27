# Running PaperOrchestra with Codex and OpenAI Responses

The Python entry point `research.live_pilot.run_prepared_live` accepts an optional
`mixed_writer` on a direct ScientistTwo v2 Codex campaign. Specify
`workflow.paperorchestra_codex_model` before freezing the run. The dedicated
model must be available to both transports at max reasoning effort. Supply
the credential through a private callable. Keep it out of the study file,
the Codex environment, and the command line.

```python
from scientisttwo.integrations.paperorchestra.mixed import MixedWriter, WriterPolicy
from scientisttwo.research.live_pilot import run_prepared_live

policy = WriterPolicy(
    model=config.workflow.paperorchestra_codex_model,
    max_calls=32,
    token_stop=2_000_000,
    expires_at=store.get("live_deadline"),
)
writer = MixedWriter(policy, credential=load_from_keychain)
run_prepared_live(store, config, adapter, runner, allow_live=True,
                  allow_network_literature=True, mixed_writer=writer)
```

The caller holds the campaign lock and supplies a prepared store, an absolute
Unix deadline, the runner and its adapter. Keep the same policy on every
resume. The default execution path remains Codex only.

* The API receives response-only PaperOrchestra writing, literature synthesis,
  internal review and visual planning or critique requests. Attachments use
  verified bytes. The endpoint is fixed to OpenAI Responses with storage disabled.
* The CLI retains workspace edits, plot code, diagram generation, manuscript
  binding, experiments, external scientific review and all other roles.
  Figure calls are serialized for admission against a shared budget.
* Both paths reserve ordinary model operations. Codex physical receipts remain
  in the Codex ledger. API receipts live under `paperorchestra-api/` in the
  store and can be checked with `mixed.verified_operations(store)`.
  Use the operation ledger for combined usage. The token threshold is checked
  before each request and can be exceeded by one response. Make separate
  provision for that final call and verify billing eligibility before starting.
  Recovery is opt-in. Failed requests stay visible and never fall back to Codex.

## Importing a previously completed outline

A caller with a separately verified, trusted outline can supply
`outline={"wire_sha256": ..., "response": ...}` and set
`outline_sha256=digest(canonical(outline))` in the policy. The response fields
are `id`, `model`, `usage`, `output` (the original structured response string)
and `response_sha256` (the digest of the full provider response).
The wire digest covers the canonical streaming request body, including
schema, evidence, model, effort and output limit. The first API slot must
match this body exactly. The controller records the import separately,
counts its tokens once and runs the original parser. A hash checks identity
against the caller's trusted record. It cannot establish provider authorship.

For an explicitly prepared child store, record the original research
declaration under `handoff/mixed-writer/live_spec_ref` to retain its numeric
source references. The writer checks both declarations and allows only
changes to execution budgets, implementation and the dedicated writer model.
Keep prior receipts with their original policy. Expired or failed campaigns
require a separate authorized continuation and cannot be converted in place.

## Bounded recovery

While holding the campaign lock and after binding the mixed writer policy,
call `mixed.enable_recovery(store, retries=3, unknown_reserve=token_bound)`.
Use a conservative per-request bound for the selected model. This policy is
frozen separately from the writer policy so existing responses keep their
original identity. A retry is a new physical operation for the same logical
request. It does not advance a research, ablation or review round.

The default is to stop. With recovery enabled, only selected HTTP 5xx
responses, explicit server failures and broken connections qualify. A
refusal, authorization or quota error, malformed event, incomplete output,
or unresolved live reservation stops dispatch. A broken stream may have
incurred charges. Each failed attempt consumes a call and its known usage
or the configured reserve against the writer threshold. Unknowns remain
null in the accounting ledger. The campaign deadline remains unchanged.

For a pre-upgrade failure with only the exact legacy BackendError marker,
an operator may additionally supply `legacy_operation` to the same call
after verifying the process has ended and authorizing possible duplicate
usage. This binds a single failed operation, original request, result and
reconstructed streaming body. It does not classify the original failure as
transient. On subsequent attempts the normal rules apply. A changed input,
missing receipt or discontinuity fails verification. Use a separately
verified runtime handoff for source changes and preserve the parent store.

## Continuing without a cumulative token stop

For a new dedicated v2 direct Codex paper run, explicitly supply
`token_stop_threshold=None` in the LiveSpec and `token_stop=None` in
WriterPolicy. Omitting a required campaign threshold does not opt in.
A queue, seed continuation, inherited allowance, standalone writer or
ordinary API campaign cannot acquire this permission from the writer.

For a stopped campaign, retain the original ledger and writer policy.
On a separately verified child store freeze the new implementation and
explicit campaign threshold, retain the original experimental declaration,
and archive the previous local dispatch ledger. Under the child lock,
before dispatch, call

```python
mixed.authorize_continuation(store, open_tokens=True, retry_uncoded=True)
```

These options are independent and default to false. The approval binds
the exact settled operation prefix and recovery policy. Earlier receipts
still use the original writer threshold. Later operations retain usage
accounting, including unknowns. Call counts, per-response limits, deadlines
and provider billing still apply. Set a separate spending guard if needed.
This flag does not establish eligibility for free API use.

With recovery enabled, retry_uncoded permits a single probe for a first
terminal HTTP 200 SSE error with no usage and no code, including legacy
receipts where the previous classifier discarded a code. The operator
accepts possible duplicate usage. Newly observed unrecognized codes are
marked as other. Unrecognized messages, authentication, quota, invalid
input and incomplete responses are ineligible. Only bounded diagnostic
categories survive. No prompt or raw error text is included in diagnostics.
The probe uses the same request and original parser and consumes a retry.
It cannot supply a missing review, alter evidence or advance a research round.

If the prior CLI epoch contains generated diagrams, verify the dispatches
and call `mixed.restore_diagrams(store, archived_ledger)` after archiving
that ledger in a sibling folder of `model-ledger` under the child root.
The helper reloads the PNGs by the original completion hashes. It neither
renders new diagrams nor copies old dispatch claims to the new service.

## Same-model image requests on an authorized Codex session

After a terminal media permission error, an operator with a separately
authorized signed-in Codex session can call
`mixed.authorize_codex_media(store, failed_operation)` under the campaign
lock. No API permissions change. This is a separate opt-in from transport
retries. It requires a dedicated model, a verified failed image request
without reported usage and room left in the shared attempt count. It
cannot apply to a rate, quota, moderation, pending or text-only failure.

The original API attempts keep their numbers and usage. The next physical
attempt for that slot uses the ordinary direct Codex ledger. The controller
checks the same request, model, max effort, structured schema and ordered
image digests. Subsequent new image-bearing writer requests use this route
automatically. Successful API calls remain on their original receipts.
Text requests continue through Responses. Account and usage limits for
each service remain in force.

## Reconnection in response-only paper turns

Under the lock, call `codex_retry.enable_completed_reconnects(store)` to
validate new response-only PaperOrchestra turns across reconnect notices.
The direct paper controller applies the same checks to image and text
turns. It never filters tools, experiment activity or failed turns.

Each top-level transport notice must be recognized independently between
the start of the turn and the sole final answer. The count is limited by
the normal capture size. The original CLI must have exited successfully
without truncation, with empty stderr, a stdin banner or an exact startup
advisory. The final message and response file must agree. A complete turn,
positive known usage, structured decoding and controller validation are
required. No exception applies to unrelated errors or access denials.
The receipt binds the notice count and ordered notice digests to the clean
stream and output. Replaying a completed call incurs no extra dispatch.

An old harness may have discarded the only answer and kept its digest.
After verifying and archiving the original CLI ledger in a child campaign,
use `codex_retry.authorize_archived_reconnect(store, prior_policy, archive_name, operation)`.
This enables the above validation and binds a new attempt to the rejected
receipt. Historical reconnect hints alone cannot establish success. All
reported errors must be consistent with reconnect hints, a known startup
advisory, one completed message, matching discarded response and recorded
usage. The discarded answer is never reconstructed or used.

When the ordinary retry count was exhausted, explicitly pass
`extend_exhausted=True` to authorize one additional physical attempt for
that exact operation. This authorization is single-use per campaign, does
not reset the original attempt history, and cannot override the global
call budget or deadline. The same executable, request, schema, model and
attachments are required. This is transport recovery and does not create
a research, ablation or review round.

### Empty Codex turns

Direct paper runs with timeout recovery enabled can retry after confirmed
local process group cancellation. A response-only turn with the fixed
startup advisory must contain exactly the thread and turn starts, followed
by zero or more individually recognized transport notices. The completed
and timed-out paths share the notice validator. A silent start requires
permission at dispatch. A partial response, extra event, denial, malformed
record or unconfirmed cancellation blocks this recovery. A cancelled call
still consumes an attempt and its unknown token count stays unknown.
Cancellation does not prove that remote computation or billing stopped.

Dedicated direct paper policies may set `call_seconds` up to 3600 before
freezing the policy. Ordinary and queued policies retain the 1800 second
ceiling. The campaign deadline always takes precedence.

For a legacy relay that redacted reconnect notices before recording their
classification, inspect its termination logic and exact failed dispatch.
Only in a separately verified child campaign, with the original ledger
archived under the campaign root and the campaign locked, use

```python
codex_retry.authorize_archived_timeout(
    store, prior_policy, archive_name, operation,
    reviewed_relay=inspected_relay_sha256,
    reviewed_dispatch=inspected_dispatch_sha256,
)
```

The operator must supply the inspected digests independently. The old
relay must have emitted `unsafe_or_unrecognized_stream` only after a
confirmed local cancellation with no partial file and no tool activity.
This one-time handoff cannot certify the redacted messages. It requires
the same response-only writer request and an executor with
`allow_timeout_retries=True`. It permits a replacement and, if needed,
one subsequent verified timeout retry beyond the ordinary cap for that
request. Existing receipts, unknown usage, model, executable, attachments,
campaign limits, scientific checks and review counts are preserved.


### Image routing before the first request

When a provider cannot serve images, a fresh mixed study may select
`MixedWriter(policy, credential, codex_images=True)` before attachment.
Image requests go directly to the signed-in CLI with the same model and
reasoning effort. Text requests retain the API policy. The routing choice
is frozen on attachment. An existing study with an API image failure still
requires the receipt-bound handoff described above.
