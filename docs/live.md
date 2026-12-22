# Live execution

[Prepare a ScientistTwo study](scientisttwo.md) with `live create`. The
controller reads `problem.json` beside the task manifest by default.
`run` uses `study.json` unless you explicitly specify a different input.
Both `live run` and the short command require authorization for model calls
and literature retrieval. Keep credentials out of JSON, logs and commits.

## Adapter diagnostics

Providers include Codex CLI, OpenAI, Anthropic/Claude, and custom
OpenAI-compatible endpoints. See [model providers](model-providers.md) for API
configuration, supported response modes, image capability and secret handling.
One provider/model is frozen per campaign; the same backend supplies its research
and integrated writing roles.

Every live attempt needs an explicit model identifier, maximum calls, observed
token stop threshold, campaign and per-call deadlines, and experiment limit.
The threshold stops new calls after recorded usage reaches it; an in-flight call
may cross it. It is not a guaranteed billing cap. If completion or usage is
unknown, preserve the evidence and resolve that state before authorizing a retry.
Direct local ScientistTwo studies can explicitly opt into
[verified timeout recovery](scientisttwo.md#optional-timeout-recovery) with
unknown charges. This permission does not extend to pilots or API providers.

## A bounded pilot configuration

Copy [live-options.example.json](../examples/live-options.example.json) to a
local options file and replace `MODEL_ID` with an available, explicitly selected
model. This template defaults to Codex CLI. The
[provider templates](model-providers.md#configure-a-campaign) select direct API
backends without requiring Codex. The example declares 40 calls, a 400,000 observed-token threshold,
30 experiments, 1,800 campaign seconds, and 120 seconds per call. These are
illustrative ceilings, not an estimate that the full workflow will finish.
The writer is explicitly `canonical` and literature is local-only.

After preparing the [CPU worker](../README.md#offline-cpu-example), freeze
the launch without making model calls:

```sh
export SCIENTISTTWO_WORKER_IMAGE="$(docker image inspect scientisttwo-worker:0.1 --format '{{.Id}}')"
uv run scientisttwo live-pilot create \
  examples/quickstart.json live-options.local.json live-manifest.local.json \
  --image "$SCIENTISTTWO_WORKER_IMAGE"
uv run scientisttwo live-pilot check live-manifest.local.json
```

Review the generated manifest. The explicit execution commands are:

```sh
uv run scientisttwo live-pilot run \
  live-manifest.local.json runs/live-quadratic --allow-live
uv run scientisttwo live-pilot resume runs/live-quadratic --allow-live
```

These commands can make model calls. Resume preserves the original deadlines,
limits, source binding, and completed operations; it does not grant a new budget.
The ordinary `resume` command refuses live-pilot campaigns. A source change
requires a new manifest and campaign rather than editing a frozen launch.

## Automatic recovery

Run the watcher from a second terminal after starting a direct Codex pilot.
The first command inspects once. The second stays attached and can spend
the remaining live budget.

```sh
uv run --frozen python scripts/watch_live_pilot.py runs/live-quadratic
uv run --frozen python scripts/watch_live_pilot.py runs/live-quadratic --allow-live
```

The watcher checks the campaign lock every five seconds. An active controller
keeps that lock even while it reuses saved results. After an exit, the watcher
checks the deadline, jobs, operations and model receipts against the original
budget. It reports the diagnosis as JSON and resumes from the same directory
after a clean interruption, an exit between operations or a recognized
temporary service failure. Three restart attempts without progress end the
watch. The delay doubles between attempts.

Completion ends the watch. A missing receipt, uncertain model charge, pending
operation, exhausted limit, final evaluation or terminal validation failure
requires review. The watcher preserves the original evidence and limits.
Create `runs/live-quadratic/.no-auto-resume` to prevent further restarts.
Keep the watcher process running for the duration of the pilot.

Direct local paper campaigns already handle [temporary controller service
failures](scientisttwo.md#local-controller-recovery) within the live CLI.
An optional watcher can cover an exit of the CLI process itself. For these
campaigns, pass `--paper --allow-live --allow-literature-network`. In new
version 2 CSV grid studies this network permission also allows the planner
to [request public datasets](benchmark-grid.md#downloading-a-new-public-evaluation)
from arbitrary public HTTPS hosts during rebuttal. The experiment container
remains offline. Existing sealed requests keep their recorded scope. The
watcher only considers a campaign last recorded as running with its lock
released. It stops on cancellation, a blocked state, exhausted controller
restarts or a failed relaunch.

Older campaigns need the exact implementation that created their manifest.
For an older Codex pilot that omits effort, use its original CLI with
`live-pilot resume` and pass the absolute path to this project's
[`scripts/codex-max`](../scripts/codex-max) via `--executable`. The wrapper
applies only to future calls and rejects conflicting effort flags. New
campaigns in this project already include the setting.

## Optional writing and benchmark research

To use PaperOrchestra in a live pilot, set the options' `workflow.writer_backend`
to `paperorchestra` and supply the immutable `workflow.compiler_image` after
preparing the [PDF container](paperorchestra.md#prepare-the-pdf-container).
An API provider must also declare `provider.vision: true` and use a model that
supports the page images; unsupported image capability is rejected before work.
The pinned writing engine is included and is used by default;
`workflow.paperorchestra_root` is an optional external-source override. Its inner
calls, binding steps, and PDF work consume the same overall campaign budget.
Do not infer a sufficient budget from the scripted example.

Use `live-pilot native-create` for legacy provider and adapter fixtures.
The research command always prepares the full ScholarPeer and PaperOrchestra workflow.

A useful live result must report the exact status, accounting completeness,
development/final boundary, and any operator intervention. A budget-exhausted
attempt can contain valid development measurements while failing the campaign's
completion contract. Current live end-to-end and full 13-slot acceptance remain
unverified; see [validation status](validation.md).

### Observing direct tool runs

The local paper relay strips MCP arguments and result bodies as each JSONL
record arrives. Every tool event retains its type, server, name and status.
The 4 MiB artifact limit remains separate from the 14 MiB projected event
log and 16 MiB individual input record bound. A discarded overflow can use
the existing three-retry allowance only for an isolated workspace call with
a clean process exit, recognized events and exactly one final usage report.
The experiment executor cannot be retried through this path. A stitched log
is never a valid answer or a source of usage.

`research.observer.observe` reads status independently of detailed verification.
It publishes degraded health and retries failed reads, including foreground
controller exit. Observing a failed call with unknown usage never authorizes a
new dispatch.
