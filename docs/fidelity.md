# Reproduction scope

The standard [research command](scientisttwo.md) implements the workflow
described in [ScientistTwo v1](https://arxiv.org/html/2609.19644v1).
The public paper describes the agents and control flow. Some prompts, decision
boundaries, resource limits and failure handling require implementation choices.

| Source | Default behavior | Scope and assumptions |
| --- | --- | --- |
| §3.1 and A.2 | Verify limitations for up to 16 rounds. Generate and rank seed hypotheses by novelty against two works each. | Six seeds by default, two initial candidates and four held in reserve. Generate public keywords with the hypothesis. The initial count and the rejection of a zero novelty score are local choices. Continue until the accepted pool is full or resources run out. OpenAlex and Semantic Scholar replace Google Search. |
| §3.2 and Table 1 | Reconstruct a subset baseline. Screen ideas there before full evaluation against the published target. Scale the approved subset implementation directly. The subset and full-set critics use phase-specific criteria. Each engineering decision permits one completed repair of both hypothesis and code by the corresponding engineer. The full-set coder handles scaling only. | Up to two rounds of joint hypothesis and code refinement per candidate stage. Relative degradation constraints need an additional measured full reference. The [original grid](benchmark-grid.md) pins inputs, answers, metrics and aggregation. The operator must verify that the source data actually implement the original benchmark. A missing grid blocks live research. |
| §3.3 | Run the initial batch, then up to four rounds with one unused seed and one evolved idea. Stop at four successes. End an unsuccessful search before drafting. | The evolver sees prior eligible trials and diagnostics. Both seed and evolved ideas start from the reproduced subset implementation. Seed-only novelty scores do not transfer to revised hypotheses. Deduplicate incoming hypotheses using canonical Unicode and whitespace. Count one terminal success per evaluated candidate, including candidates whose engineering revisions converge. The paper does not specify semantic equivalence. |
| §3.4 | Select among successful full results. Test component removal and allow one refinement. | The planner can vary the number of removals. Table 15 reports five to six in its comparison. Reserve for all selected plans and run each against the verified incumbent. Exclude specification violations. Replay recomputes every metric's removal loss from the matched runs. The Ablation Critic assesses the collected evidence and decides whether to retain, refine or reject the method. |
| §3.5 and A.2 | [PaperOrchestra](paperorchestra.md) drafts in ICLR 2025 format. After the outline, the literature and plotting agents feed the section writer in parallel. | Up to three complete write-up attempts for ordinary writer exceptions, each with up to three internal editing rounds. The outline agent may choose zero or more figures. Later review responses go directly to the enhancer. The initial draft and each rebuttal revision go to ScholarPeer directly. Reference and method checks operate once on the retained manuscript after meta-review, with a bounded Writer correction if needed. GPT image generation and isolated Matplotlib replace provider-specific rendering. Local reference examples and style guides require prepared assets. |
| §§3.5–3.6 | [ScholarPeer](scholarpeer.md) review, rebuttal, supplemental work, enhancement and meta-review. Stop at score 8. Allow one method refinement. | Table 5 shows round zero and two subsequent feedback cycles. The planner derives the number of supplementary experiments from the review. It can request repeats, matched controls and independent reviewer experiments. The controller reports a rejected coding task as unfulfilled after checking every rejection receipt. Other independent tasks can continue. An unconfirmed failure stops the batch. External manuscript evaluation is separately authorized. |
| §4.2 and Appendix B | Re-execute reported measurements separately with `live verify-scores` after research. Screen experimental code, use a separate reviewer for retrieved references and inspect implementation alignment in a coding workspace. Retain the before and after reports. Only four explicit passes establish `result_stands`. Bind reported scores to the submitted source, observation, metric and re-execution evidence. | Ten repeated table reads belong to the AutoSOTA comparison. Ordinary runs compute change directly from full measurements versus the published score. A zero denominator yields no percentage. |
| A.2 | Codex max for every research role. Scope tool access by role and record approved artifacts. | This replaces Gemini and Claude Code. Image receipts identify the Codex image tool. The underlying image model is not attested by the CLI. |

## Regression checks for the default workflow

These checks exercise configurable campaign contracts. They do not measure
research quality or establish equivalence to the authors' private runtime.

| Public requirement | Executable checks and local choices |
| --- | --- |
| [§3.1](https://arxiv.org/pdf/2609.19644v1#page=6) and A.2 | [Sparse retrieval](../tests/test_paper_seed_recovery.py) distinguishes zero or one valid result from an unavailable index. Two qualifying works are still required. Regenerating the public query is a local recovery policy. |
| [§3.2](https://arxiv.org/pdf/2609.19644v1#page=7) | [Scale-up](../tests/test_paper_builtin_scaling.py) uses the active executable and adapter edit scope, including transformed function bodies, multi-file candidates and fixed recipes. |
| §3.3 and Eq. (3) | [Search replay](../tests/test_paper_round_audit.py) checks the terminal outcome of each evaluated input. [Log presentation](../tests/test_paper_publication_contract.py) exercises several history lengths, seed counts and prompt budgets. |
| [§3.4](https://arxiv.org/pdf/2609.19644v1#page=8) | [Experiment handoffs](../tests/test_paper_experiment_handoffs.py) exercise matched removal, diagnostic outcomes, strict comparison, repair and repeated ablation. |
| [§§3.5–3.6](https://arxiv.org/pdf/2609.19644v1#page=9) | [Review restoration](../tests/test_paper_review_restoration.py) and [submission checks](../tests/test_paper_publication_contract.py) cover repeated concerns, interrupted decisions, method changes and rollback. Protected grading cannot add an unreviewed appendix. |
| [§4.2](https://arxiv.org/pdf/2609.19644v1#page=14) | [Numeric replay](../tests/test_paper_score_replay.py) follows local observations behind prose and diagnostics. [Bibliography checks](../tests/test_paper_citation_repair.py) reconcile TeX and BibTeX. [Source substitution](../tests/test_paper_publication_contract.py) must fail before approval. The proof formats and bounded correction are local choices. |
| [Appendix A.2](https://arxiv.org/pdf/2609.19644v1#page=30) | [Dispatch through manuscript delivery](../tests/test_paper_pipeline_dispatch.py) exercises planning, tool routing, figure generation, retries, review and score replay with scripted providers. [Workspace tests](../tests/test_paper_tools.py) cover tool access. |

## Operational differences

The [upstream driver](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/paper_writer_with_plotting.py#L114-L158)
starts the literature and plotting agents together. The default controller
does the same, including the Introduction and Related Work synthesis. The controller
accounts for concurrent requests and binds images to the generating calls.
Up to ten OpenAlex workers pool candidates before sequential Semantic Scholar
verification. The pinned example passes three search workers to its Google
agent. This implementation follows [the ten-worker experiment in Appendix C](https://arxiv.org/html/2604.05018v2#A3).
Up to five figure workers run independent critic loops. Direct local Codex
executes their pending model calls concurrently, with receipts in plan order.
Index requests obey provider limits. Google-specific SDK retries and the timing
of concurrent network calls are provider details.

The [three-attempt limit](https://github.com/google-research/paper-orchestra/blob/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b/methods/paper_writer_with_plotting.py#L64-L68)
includes the first draft. Ordinary writer exceptions, including confirmed
TeX compilation failures, qualify for [a fresh attempt](paperorchestra.md#write-up-attempts).
Interrupts, unknown charges, evidence or integrity failures, missing authorization
and exhausted budgets stop the run. The controller records failed attempts and
preserves completed calls for resume.
Experiments outside the adapter's declared operations are recorded as unsupported.

## Execution boundaries

Run budgets, source and artifact digests, isolated workers, immutable evaluation
protocols and permission gates are implementation controls. A coding role uses
a separate execution turn to trigger the sandboxed worker and read its result.
The benchmark workflow has no additional protected grading stage. A failed or uncertain dispatch can stop a campaign. A tool receipt establishes
use of the tool. Scientific validity, statistical significance, novelty and
external acceptance require separate evaluation.

The [CPU example](../README.md#offline-cpu-example), pilot fixtures, provider
tests and benchmark preparation utilities are separate diagnostics.
Older campaigns require the source revision and configuration that created them.
[Historical validation](validation.md) applies only to the versions it names.
The 107-task success rate, reviewer scores, human judgments and costs remain
unreplicated.

## Pinned upstream dependencies

- [PaperOrchestra](https://github.com/google-research/paper-orchestra/tree/4e3c0c0a9a8407653d751ca9f44e77dd7498e01b),
  revision `4e3c0c0a9a8407653d751ca9f44e77dd7498e01b`: 23 hash-locked upstream
  files include the single-paper driver, original parsers, agents and prompts. Initial ScientistTwo drafts
  use the controller's configured search provider and citation keys. Offline
  exports keep their existing library. The adapter supplies model and PDF services.
  Compiler errors stop the attempt even if a partial PDF remains. Draft
  receipts record replay and actual dispatch times separately.
  The frontend, provider SDKs and example data remain outside the bundle.
  An external pinned checkout is an optional override. See [third-party notices](../THIRD_PARTY_NOTICES.md).
- [MLAgentBench](https://github.com/snap-stanford/MLAgentBench/tree/5d71205cc20a8e95d43aa7cb7120e89ca3323e31),
  revision `5d71205cc20a8e95d43aa7cb7120e89ca3323e31`: benchmark references and
  adapted task preparation/evaluation. Task-specific changes are declared in the
  [recipe catalog](../src/scientisttwo/testbed/catalog.py).

These references establish provenance. Their availability does not establish
that this implementation reproduces either upstream project's results.

### Rebuttal data access

Section 3.5 describes reviewer-directed tasks without specifying a data
authorization protocol. [Named supplementary evaluations](benchmark-grid.md#supplementary-evaluations-requested-during-review)
and planner-selected public HTTPS downloads for CSV grids are local
implementation choices. New runs can evaluate the selected method
on additional frozen data or individual cells without changing the main
benchmark. The planner records unsupported requests explicitly. It cannot
infer an independent holdout from a new random seed.
