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

## Reconnection during signed-in image evaluation

A prior CLI may have discarded its only completed answer because an
unclassified reconnect notice appeared with the exact noninteractive
startup advisory. A reconnect count alone cannot establish the cause.
After authenticating and archiving the prior local ledger, the operator
can authorize another attempt with
`codex_retry.authorize_archived_reconnect(store, prior_policy, archive_name, operation)`.
This verifies the claim, dispatch, response digests, diagnostic category,
startup warning digest, known usage, matching discarded file and message
hashes, and the remaining attempt count. It preserves the failed receipt
and never recovers text from a digest. A new attempt must use the same CLI
executable, input, schema, model and images.

On this opt-in path a new image response can survive a single recognized
transport notice in a completed response-only CLI turn. The original
exit status must be zero. The unique final message and file must agree,
structured decoding must succeed, and normal controller validation still
runs. Unrecognized or denied events, extra activity, partial responses
and unknown usage remain blocked. The CLI ledger retains the diagnostic
and notice hashes. No review decision or research result is synthesized.
