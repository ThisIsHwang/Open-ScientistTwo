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
