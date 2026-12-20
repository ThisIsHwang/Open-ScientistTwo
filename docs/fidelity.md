# Reproduction scope

The standard [research command](scientisttwo.md) implements the workflow
described in [ScientistTwo v1](https://arxiv.org/html/2609.19644v1).
The public paper describes the agents and control flow. Some prompts, decision
boundaries, resource limits and failure handling require implementation choices.

| Source | Default behavior | Scope and assumptions |
| --- | --- | --- |
| §3.1 and A.2 | Verify limitations for up to 16 rounds. Generate and rank seed hypotheses by novelty against two works each. | Six seeds by default, two initial candidates and four held in reserve. Generate public keywords with the hypothesis. The initial count and one regeneration per rejected seed are local choices. OpenAlex and Semantic Scholar replace Google Search. |
| §3.2 and Table 1 | Reconstruct a subset baseline. Screen ideas there before full evaluation against the published target. Revise hypothesis and code together. | Up to two rounds of joint hypothesis and code refinement per candidate stage. Relative degradation constraints need an additional measured full reference. A different split or metric implementation limits any comparison with the paper. |
| §3.3 | Run the initial batch, then up to four rounds with one unused seed and one evolved idea. Stop at four successes. End an unsuccessful search before drafting. | The evolver sees prior eligible trials and diagnostics. Both seed and evolved ideas start from the reproduced subset implementation. Seed-only novelty scores do not transfer to revised hypotheses. |
| §3.4 | Select among successful full results. Test component removal and allow one refinement. | At most six plans, following Appendix B’s five to six examples per paper. Each removal reuses the verified incumbent measurement. Require assessed, unconfounded positive removal evidence to support a contribution. |
| §3.5 and A.2 | [PaperOrchestra](paperorchestra.md) drafts in ICLR 2025 format. Plotting follows the outline. Literature discovery precedes section writing. | Up to three internal editing rounds on the initial draft. Later review responses go directly to the enhancer. Allow one integrity correction before the next review. GPT image generation and isolated Matplotlib replace provider-specific rendering. Local reference examples and style guides require prepared assets. |
| §§3.5–3.6 | [ScholarPeer](scholarpeer.md) review, rebuttal, supplemental work, enhancement and meta-review. Stop at score 8. Allow one method refinement. | Table 5 shows round zero and two subsequent feedback cycles. External manuscript evaluation is separately authorized. |
| §4.2 and Appendix B | Re-execute reported observations after freeze. Screen experimental code, use a separate reviewer for retrieved references and inspect implementation alignment in a coding workspace. Preserve controller measurements. | Ten repeated table reads belong to the AutoSOTA comparison. Ordinary runs compute change directly from full measurements versus the published score. A zero denominator yields no percentage. |
| A.2 | Codex max for every research role. Scope tool access by role and record approved artifacts. | This replaces Gemini and Claude Code. Image receipts identify the Codex image tool. The underlying image model is not attested by the CLI. |

## Operational differences

The default index lookup and figure generation overlap. Model calls, including
literature synthesis, remain serialized for deterministic accounting. The
[upstream example driver](https://github.com/google-research/paper-orchestra/blob/ca1b3fa01c2970fc7cda32d16245db38d57b3f56/methods/paper_writer_with_plotting.py#L64-L68)
can restart a failed write-up three times in total. This controller records failed
attempts and preserves completed calls for resume. It does not blindly resubmit
uncertain model requests. Review requests for runs beyond the adapter's declared
operations are reported as unsupported.

## Execution boundaries

Run budgets, source and artifact digests, isolated workers, immutable evaluation
protocols, permission gates and a protected final split are implementation
controls. A failed or uncertain dispatch can stop a campaign. A successful
tool receipt establishes use of the tool, not scientific validity. Numerical
improvement is not proof of significance, novelty or external acceptance.

The [CPU example](../README.md#offline-cpu-example), pilot fixtures, provider
tests and benchmark preparation utilities are separate diagnostics.
Older campaigns require the source revision and configuration that created them.
[Historical validation](validation.md) applies only to the versions it names.
The 107-task success rate, reviewer scores, human judgments and costs remain
unreplicated.

## Pinned upstream dependencies

- [PaperOrchestra](https://github.com/google-research/paper-orchestra/tree/ca1b3fa01c2970fc7cda32d16245db38d57b3f56),
  revision `ca1b3fa01c2970fc7cda32d16245db38d57b3f56`: 21 hash-locked upstream
  files include the literature agent and its prompt. Initial ScientistTwo drafts
  use the controller's configured search provider and citation keys. Offline
  exports keep their existing library. The adapter supplies model and PDF services.
  The frontend, provider SDKs and example data remain outside the bundle.
  An external pinned checkout is an optional override. See [third-party notices](../THIRD_PARTY_NOTICES.md).
- [MLAgentBench](https://github.com/snap-stanford/MLAgentBench/tree/5d71205cc20a8e95d43aa7cb7120e89ca3323e31),
  revision `5d71205cc20a8e95d43aa7cb7120e89ca3323e31`: benchmark references and
  adapted task preparation/evaluation. Task-specific changes are declared in the
  [recipe catalog](../src/scientisttwo/testbed/catalog.py).

These references establish provenance. Their availability does not establish
that this implementation reproduces either upstream project's results.
