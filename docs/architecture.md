# Architecture

Open-ScientistTwo separates scientific proposals from execution and evaluation.
The shared `ResearchController` persists stage decisions before moving through
limitation analysis, hypothesis search, experiments, refinement, writing, review,
and final evaluation. Scripted and live agents use the same structured contracts.

`live create` prepares the [ScientistTwo workflow](scientisttwo.md) from a
native task and a research problem. The controller uses Codex max and defaults
to OpenAlex and Semantic Scholar for discovery. Coding and inspection roles
use a [restricted MCP workspace](scientisttwo.md#codex-workspace). The offline
CPU demonstration runs scripted agents. Native adapter tests have a separate
[`live-pilot native-create` entry point](benchmarks.md#check-a-native-adapter).

```text
Task + frozen policy + source evidence
                 |
        ResearchController <----> Agent backend
                 |                  scripted / live
            Task adapter
                 |
         Isolated experiment
                 |
     Trusted scoring + comparison
                 |
      Frozen development evidence
                 |
       Writer + review / rebuttal
                 |
       Method freeze -> final evaluation
                 |
          Sealed report bundle
```

## Execution and evidence

The task adapter defines candidate-visible inputs, data partitions, metrics,
controls, and promotion rules. Candidate source is data until the runner executes
it inside a constrained container. Trusted scoring consumes observations and
checks the declared protocol. Subset screening uses the reproduced subset
reference. Full-set promotion uses the paper's published value and any
declared metric constraints. A relative limit such as `max_degradation`
also requires a measured full-set baseline.
Installed adapters and evaluator code are part of the trusted computing base.

The store combines SQLite state with content-addressed artifacts. Operation
records bind requests, source identities, results, and usage. Resume reuses
committed operations and rejects incompatible source or protocol changes.
An ambiguous live completion is not assumed to have consumed zero tokens and is
not automatically safe to replay.

Development results can influence hypothesis selection and revisions. Final
evaluation occurs after method freeze. The writer receives frozen development
evidence, while final results enter a deterministic appendix after the adaptive
loops. The offline audit checks the committed observations, screens and
submission against the stored evidence. Re-executing an evaluator and
reproducing a training run are distinct checks. None establishes novelty.

## Writers and review

Live ScientistTwo campaigns use [PaperOrchestra](paperorchestra.md) to prepare
the outline, verified references, figures, manuscript and compiled PDF. The
integration binds the authoritative TeX and PDF to an evidence index. Internal
writing reviews, figure generation and PDF operations share the campaign
budget. The offline CPU example uses a scripted canonical writer by default.

After integrity checks, [ScholarPeer](scholarpeer.md) reviews the manuscript.
A score below 8 can trigger up to two rebuttal and re-review cycles. The
enhancer receives the original report and supplementary coverage, including
requests that failed or could not run. The meta-reviewer can accept the paper
or request one method refinement. A strictly improved method returns to
ablation and drafting. An optional [held-out review](stanford.md) evaluates
the frozen submission separately.

## Extension points

The bundled TaskSpec path exposes the `TaskAdapter` protocol in
[`tasks.py`](../src/scientisttwo/tasks.py). A separately installed trusted package
can register an adapter under the `scientisttwo.tasks` entry-point group; see
[`examples/test-adapter`](../examples/test-adapter). Native development adapters
use the `scientisttwo.native_development` group. Their schemas, preparation
contracts, and graders are separate from the small CPU demonstration.

Key source modules are [`research/controller.py`](../src/scientisttwo/research/controller.py),
[`research/policy.py`](../src/scientisttwo/research/policy.py),
[`store.py`](../src/scientisttwo/store.py), and
[`runner.py`](../src/scientisttwo/runner.py).
