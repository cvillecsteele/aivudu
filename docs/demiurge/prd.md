# Component counterfactuals for Aivudu

**Product requirements · Draft 1 · 30 December 2026**

[Outcome](#1-product-outcome) · [Release sequence](#3-release-sequence) · [Phase 1 contract](#41-user-contract) · [Acceptance](#5-phase-1-acceptance) · [Later phases](#6-subsequent-phases) · [First implementation decision](#8-first-implementation-decision)

**Why Demiurge matters.** Its strongest idea for Aivudu is that the investigator can name a contribution, change it at a particular moment and let the rest of the model respond. In the [evaluation](README.md) a synthetic knockout passed its arithmetic checks, but the external engine could not bind the local Q5_K_M experts. This PRD brings that experimental capability to the model we actually study.

[Implementation status](#implemented-slice) · [Validation results](components.md)

**Proposed scope** — Build Phase 1 on Aivudu's llama.cpp probe. Use the later phases as an ordered product plan. Release each capability independently when its own evidence warrants it.

**Primary user** — The AI investigator working with a human gardener to understand and influence a pretrained model. The investigator chooses hypotheses, cases, controls, assays and stopping rules. Aivudu makes each intervention precise, inexpensive to repeat and possible to audit.

## 1. Product outcome

An investigator should be able to ask *what would this model have done from the same history if this particular contribution had been smaller, absent or different?* The answer should include what actually changed inside the model, what it went on to say, how credible the comparison is and what it cost.

The engineering objective is the smallest sufficient change that recruits a native capability while preserving its contextual regulation. A component address identifies a physical contribution. Evidence about that contribution may bear on several explanations of a behavior. Its name should never imply that an expert or head owns a cognitive process.

### The decision we cannot make today

In the [local lookup study](README.md), Qwen4 called a bay lookup in all 12 baseline cases. Three needed it. A prompt control answered 12/12 correctly while still making four unnecessary calls. Both prompt variants looked up every printed bay. A score based on answer accuracy would have declared the problem solved.

Suppose a proposed expert contributes to choosing the register over the card. Can attenuating **one write** make the model use a printed bay, keep seeking a missing bay and leave unrelated tag answers intact? If the answer stays the same, did we reach the write, did its downstream effect disappear, or did another route take over? The first release must make these questions cheaper to test and distinguish what each result actually establishes.

### Measures of success

| Decision | Evidence required |
|---|---|
| Can I trust the instrument? | A named, witnessed change at the intended token. Independent checks of the change, unchanged neighbors, fresh execution and isolation between branches. |
| Is reusing history worthwhile? | Equivalent results for the same requested comparisons, with lower end-to-end cost across repeated alternatives. Publish where reuse loses. |
| Did it improve discovery? | A prospective comparison against the simplest sufficient method. Count protected failures, incorrect predictions, attempts, investigator effort and total model time. |
| Did it yield an intervention worth keeping? | A separate verification of the exact adapter in stock inference on fresh cases. A successful laboratory experiment may end without an adapter. |

## 2. Product boundary

**First target.** Qwen4-35B-A3B-Unbound Q5_K_M on Apple silicon with llama.cpp and Metal. Use CPU as an independent development and diagnostic backend. Establish fidelity separately on each backend. Grow support through tested capabilities, with checkpoint, quantization, graph and runtime in every claim.

**Build on the existing instruments.** Keep [Runner and Edit](../../src/aivudu/lab.py), [Schedule](../../src/aivudu/schedule.py), [Session and Assay](../../src/aivudu/discovery.py), [ResourceMap](../../src/aivudu/resources.py) and [behavior checks](../../src/aivudu/check.py) as the public foundation. Extend the [packaged probe](../../src/aivudu/discovery_probe.cpp) and its [client](../../src/aivudu/discovery_probe.py) where the required information exists in the live graph. Preserve existing calls, saved findings and their original identities.

**Implement independently.** Use the [reviewed designs, revisions and license inventory](evidence.md) as behavioral references. No upstream source, binaries, patched Gufo, privileged process access, live service attachment or second inference engine is required. Read checkpoints without modifying them. Use an isolated lab process. Temporary interventions may change live computation and state. The deployment target remains a directly constructed, reversible LoRA on the frozen checkpoint, without gradient training, added special tokens or an external controller.

**Keep experiments outside the library.** The product supplies operations that compose. It does not select a theory, prescribe an investigation order, incorporate the parcel task into the API or automatically turn discoveries into adapters.

## 3. Release sequence

| Phase | Priority | Capability delivered | Investigator's question |
|---|---|---|---|
| 1 | High | One routed expert, one token, reusable prefix | What changes if I remove this write? |
| 2 | High | Component observation, selective scaling and replacement across heads and experts | Who contributed, and which contributions matter together? |
| 3 | High | State transplantation and general branching | What persists after a transient change ends? |
| 4 | High | Temporal attribution and causal follow-up | Where was evidence retained, overwritten or used? |
| 5 | Medium | Mutation testing for behavioral validation | Would my suite detect a known loss? |
| 6 | Medium | Interactive breakpoints | Can I inspect an unexpected event before choosing a branch? |
| 7 | Low | Declarative circuits, conditional on demonstrated demand | Can I express a recurring experiment more simply and faithfully? |

Phase 1 includes the minimum observation and branching needed to validate one counterfactual. Phases 2–4 generalize those same objects. Phase 5 can proceed once there are trustworthy, reversible perturbations. Phases 6 and 7 depend on observed investigator needs.

## Implemented slice

**30 December 2026 · Experimental.** [CPU and Metal measurements](components.md) · [Runnable example](../../examples/component_branches.py) · [API contract](../api.md#component-branches). Checkmarks cover the operations below. The full release gates in §§5–6 remain open.

- [x] **P1.2–P1.3 and Phase 2 observation.** Select one supplied token by schedule. Inspect routed expert IDs, slots, weights and writes, the shared expert and both kinds of gated heads. Request vectors explicitly.
- [x] **P1.4 and Phase 2 scaling.** Scale a named write from identity to knockout. Verify the written row and routed sum, and distinguish unrouted, unchanged and changed contributions.
- [x] **P1.2 and P1.7 prefix reuse.** Save one byte-capped, scoped sequence state and independently restore it per arm. Compare with fresh split and full execution. Report the parent, saved bytes and processed and reused tokens.
- [x] **P1.5 and Phase 2 downstream observation.** Compare aligned routes, weights and write norms at later layers and later supplied tokens. Return selected next-token scores and optional greedy continuations.
- [x] **P1.6 and Phase 2 joint perturbations.** Combine distinct addresses at one token. Re-resolve routes after earlier changes. Pair ordinary Run results in Session and compute single and joint effects in the example.
- [x] **Phase 2 donor replacement.** Transfer a complete gated head, shared expert or weighted routed expert write at the same address. Record its source and verify its digest. [Self-transfer and cross-context checks](transfers.md) include an independent head reference on CPU and Metal.
- [x] **Phase 2 repeated events.** [Edit multiple supplied tokens](../api.md#intervene-at-multiple-supplied-tokens) and audit each occurrence. Reject overlapping writes and incompatible observation plans.
- [x] **P1.6 and Phase 2 controls.** Rank observed writes by norm. [Match active peers](../api.md#compare-matched-peers-and-joint-effects) and measure sham, single, joint and leave-one-out effects in assay units. [Planted response tests](../../tests/test_components.py) and a [one-case study with generated openings](transfers.md) exercise the calculations.
- [x] **Phase 2 and 4 alignment.** [Align actual token suffixes](../api.md#aligned-histories), verify reply boundaries and use relative offsets across unequal prompts. Preserve both source runs.
- [x] **Phase 3 boundary transfer.** [Import a recurrent coordinate, value row or head](../api.md#transplant-memory-once) once before the shared suffix. Select convolution history independently. Check the entire patched bank and compare end states.
- [x] **Phase 2 routing.** [Import ordered selections](../api.md#transplant-routing) with recipient or donor weights on recipient activations. Resolve expert edits after selection. [CPU and Metal evidence](aligned.md) covers previously absent IDs.
- [x] **Phase 2 and 4 causal ranking.** [Rank measured effects](../api.md#rank-causal-contributions) for one pair and window. Report removal loss, transfer gain, peer specificity, conditional loss and subsequent token score changes.
- [ ] **Remaining Phases 3 and 4.** Checkpoint trees, sampler replay, paired-register and protected behavioral qualification, attribution of retention versus overwrite and readout, and prospective tests of timing on fresh cases.
- [ ] **Remaining Phase 1 work.** P1.1 capability discovery, multi-token alternative scoring, estimates, fallback policy and full correctness, economics and discovery panels. Restored execution matched fresh split on the tested arms. Both backends exceeded the score tolerance against unsplit prefill. Keep reuse explicit.
- [ ] **Remaining Phase 2 work.** Fixed-gate margin decomposition, comprehensive packed-head permutation tests, independent references for other donor kinds, and broader matched behavioral qualification. The shipped donor operation uses the complete weighted write. Reapplying a recipient gate to a raw donor vector is outside this implementation.


## 4. Phase 1 — One expert write from one history

### 4.1 User contract

Starting with an ordinary case, the investigator chooses a processed token, inspects the active experts at a layer, selects an expert by model ID and runs alternatives from one unchanged prefix. A single operation must support a direct full run and reuse of a previously prepared prefix. No experiment should have to serialize model state, parse graph names, manage sequence IDs or reconstruct routing order.

This is the implemented API for the slice. Here `run` is a Runner, `case` is a generation case and `expert_id` was nominated on discovery cases.

```python
from aivudu import components as c, schedule

with run.history(case, before=schedule.prompt_last) as h:
    options = dict(watch=[24, 25], tokens=[call_id, answer_id], generate=True)
    base = h.branch(**options)
    site = c.expert(24, expert_id)
    sham = h.branch({site: 1}, **options)
    changed = h.branch({site: 0}, **options)
    exposure = changed.exposure[site]
    routes = changed.differences(base)[h.position, 25]
    audit = changed.mismatches(h.branch({site: 0}, mode="split", **options))

score = run.session.evaluate(changed.run, assay, baseline=base.run)
```

The score describes the split experiment. Check the exposure and audit before interpreting it. Repeat every decision arm with `mode="full"` to test ordinary prefill. The investigator supplies peers and selection rules. A control-aware comparison must record a separate finding before making any causal claim.


The illustrative layer numbers carry no recommendation. Selecting an absent ID returns the requested address with an explicit absence record. A selection made from the same case's observed response is exploratory. A nomination policy such as “largest active write” is a different experimental subject from a fixed expert and must be recorded as such.

### 4.2 Required behavior

| ID | Requirement | Observable contract |
|---|---|---|
| P1.1 | Discover support before spending the run budget | Report available layers, component kinds, observation and edit points, supported data types, restore modes, fidelity evidence and reasons for missing capabilities. Separate graph discovery cost from the quoted run price. |
| P1.2 | Prepare an immutable history | Resolve one input position in a rendered or ordinary case, including a supplied reply prefix. Consume only the preceding tokens. Return a scoped handle, stable evidence identity, token count, byte estimate and release operation. |
| P1.3 | Inspect one layer at that position | Report each selected expert's stable ID, temporary slot, normalized weight and weighted output norm. Make vectors opt-in. A disposable observation branch must leave the parent untouched. |
| P1.4 | Change one contribution | Support identity, attenuation and knockout with a finite multiplier in [0, 1]. Act at one position and one layer. Record the realized transformation, including the original and resulting norms and the other slots' integrity. |
| P1.5 | Follow consequences | Return the next-token distribution or selected scores, greedy continuation, stop reason, and requested downstream route changes on aligned inputs. Support scoring fixed alternatives separately from free generation. |
| P1.6 | Compare and preserve | Return paired baseline, sham, intervention and requested peers as ordinary Run-compatible data. Keep exposure, costs, provenance, assay summaries and raw evidence references available independently. |
| P1.7 | Reuse safely | Evaluate multiple alternatives from one parent, bound memory, estimate cost, expose actual reuse and fall back to fresh execution when permitted. Closing the handle frees state even after errors. |

The first release supports one logical sequence per branch, greedy decoding and fixed-token scoring. Existing adapters may be held constant throughout a comparison. Changing them requires a new history. Reject unsupported combinations, including sampled branching and overlapping edits, before execution. Existing Runner sampling and ordinary edits remain usable independently.

### 4.3 What exactly changes

At layer ℓ and input position *i*, let the router select experts S with normalized weights *w*. Let *uₑ* be expert e's output before weighting. Its contribution is *cₑ = wₑ uₑ*. Replace only *cₑ* with *s cₑ*. The expected change in the routed sum is *(s − 1)cₑ*. The shared expert, current selection, other weights and other contributions stay fixed. Never fill the vacated slot or renormalize the survivors. Let all subsequent computation respond normally.

Use integer routing IDs from the actual invocation. Treat them as layer-local, zero-based IDs scoped to a checkpoint. Re-resolve the ID in each execution. Rank, slot and approximate reconstruction from probabilities cannot stand in for identity. On the [observed graph](evidence.md), investigate `ffn_moe_topk`, `ffn_moe_weights_norm`, `ffn_moe_weighted` and `ffn_moe_out`. Verify their correspondence, dtype, strides, token axis and ordering on every supported graph. The original general-purpose hook accepts contiguous float32 data and broadcasts edits across the other dimensions. It cannot by itself supply this contract.

**Illustrative fixture.** Expert 17 is in slot 2 of one token and slot 6 of the next. At the first token its weight is 0.25 and its raw write is (4, −2). Halving it changes the routed sum by (−0.5, +0.25). The next token receives no direct edit. Moving the intervention to that next token must follow ID 17 to slot 6. If the router instead omits 17, the operator leaves every slot unchanged and reports the absence.

**Independent oracle.** On a fixed input, capture the chosen weighted vector and compare the selective edit with adding *(s − 1)cₑ* once at the routed sum using the existing Edit path, where that path is validated. Compare the sum, downstream scores and generated tokens. Also test known synthetic arrays against a direct arithmetic reference so a shared mapping error cannot validate itself. If the sum cannot be intercepted, require a separately verified equivalent check.

### 4.4 What a history means

A history at *i* represents the model immediately **before** processing input token *i*. It includes tokens [0, i), positions, attention cache, recurrent matrices, convolution and other architecture-specific history, active adapters and all earlier effects. Keep the token to process and the prompt boundary in the request. A change at *i* can affect predictions starting at *i + 1*. The final prompt token can change the first answer token. Editing the first answer token cannot.

1. **Reference execution** starts empty and runs the complete requested trajectory. Keep both the ordinary unsplit reference and a fresh reference split at *i* to distinguish batching differences from restoration errors.
2. **Restored execution** starts from an isolated copy of the parent. Prefer supported sequence copy or state save/restore after validating completeness on the hybrid model. Store no opaque runtime blobs in the commons by default. A history belongs to one live process and context generation.
3. **Branch isolation** requires a clean child per arm. Recompute the selected token and everything after it. No use of baseline routes, activations or future cache entries to accelerate a changed trajectory. The read-only parent survives child cancellation, early stop and reordering.
4. **Invalidation** covers changed model, graph, backend, runtime settings, adapters, prefix tokens, positions, earlier edits, context recreation and corruption. On eviction or mismatch, report a miss. Rebuild from the validated request if allowed and affordable. A strict reuse request fails explicitly.
5. **Cost discipline** requires a byte cap, measured high-water mark, deterministic eviction and separate counts for prefix creation, restore, suffix execution and completed-result hits. Avoid snapshotting every token. A repeated identical answer from ResourceMap is not a restored branch.

### 4.5 What the investigator receives

Every comparison has a per-case record. Aggregation must preserve the following distinctions.

| Field | Required contents |
|---|---|
| Identity | Target and probe digests, component map version, backend, graph settings, ordered adapter digests, exact token and boundary fingerprints, case and split, parent, address, position, action and seed. |
| Exposure | Scheduled, reached, routed and changed positions. Record realized ID, slot, weight, pre/post norms, edit magnitude and audit result. Mark an absent expert, a zero write and an early stop separately. |
| Consequences | Per-arm token scores, generated reply and termination, first differing token, fixed-input route additions and removals, requested state deltas, paired assay changes and protected outcomes. |
| Controls | Unedited result, identity sham, peer IDs and match quality, selection policy, failed matches and the independent reference used for fidelity. |
| Execution | Full, restored or completed-result reuse, source record, requested and achieved fidelity, fallback reason, passes, processed and reused tokens, wall and model seconds, bytes and failures. |

**Recording rule.** Use existing `Evidence` kinds for the run, intervention and paired response, with parent links and explicit control results. Keep component exposure details alongside the existing [schedule exposure](../../src/aivudu/schedule.py). Count scheduled-but-unrouted tokens separately from timing failures. Preserve the public meaning of `Exposure.testable` and `Run.reused`. A resumed prefix with a newly executed suffix is new work.

A planned intervention that never reaches a selected expert is **unexposed**. A selected contribution with zero magnitude has **no effective dose**. An audited nonzero edit followed by unchanged behavior is an **observed null** on that assay. Ambiguous mapping, partial execution or a failed integrity check invalidates the comparison. Store these reasons within the existing evidence vocabulary. Never collapse them into the same zero.

Report outcomes across **all assigned cases** and, separately, the exposed subset. Conditioning on routing can change the population. A shift in downstream expert IDs is evidence of rerouting. Calling it compensation requires a further intervention on that response. Compare internal trajectories only through their common input prefix, or explicitly teacher-force the same suffix and label it. Once tokens diverge, report free-running behavior separately.

### 4.6 Controls and inference

- **Baseline and identity sham** must travel through the same observation and execution machinery. Scale 1 exercises the edit path. Verify both against an ordinary unedited run.
- **Specificity controls** draw distinct active peers from the same layer, token and kind. Match weighted contribution norm and, where feasible, router weight. Freeze tolerances, count, seed and tie-breaking before testing. Log mismatches. A missing match leaves specificity unresolved. Scale 1 alone cannot establish specificity.
- **Dose** includes 1, 0.5 and 0 for qualification. Record absolute perturbation size alongside fractional scale. Check for reversals and collateral effects. Do not assume monotonicity.
- **Claims** require predeclared effect and protection bounds in assay units, independent case groups and paired intervals. Keep candidate selection, development and verification separate. Preserve failed and untested candidates. One case can establish a local computational effect, never a general behavioral rule.

## 5. Phase 1 acceptance

The numerical and workload targets below are **proposed release criteria**. The [first measurements](components.md) cover a short fixture. The complete panels remain open. Record any revision and its rationale before opening the corresponding held-out cases. Publish three verdicts separately.

### A. Correctness — required to ship

| Test | Pass condition |
|---|---|
| Component isolation | Synthetic fixtures exercise reordered expert slots, ties, absent IDs, zero vectors, changed ranks, noncontiguous indices and invalid addresses. Only the intended write changes. Untouched slots are byte-identical at the edit point. The aggregate delta agrees with the arithmetic oracle. |
| Timing | Test first, interior and final prompt positions, a supplied reply prefix, early termination and unequal scored alternatives. Exactly the intended input row is edited. Earlier predictions stay unchanged. |
| Restore and sham | Compare fresh unsplit, fresh split, restored and scale-1 runs on short and long prefixes at attention and recurrent boundaries. Include at least one adapter-on fixture. Check route identity, selected writes, scores, termination and generated tokens, including a continuation long enough to expose stale recurrent history. |
| Positive intervention | For each supported backend, demonstrate a nonzero active edit at early, middle and late layers. Compare with the independent oracle at all three doses. Include a fixture with a known downstream effect so a disconnected hook fails the suite. |
| Isolation and recovery | Interleave A/B/A, reverse arm order, cancel a child, exhaust the memory cap, corrupt a snapshot and change the adapter. A matches its fresh reference after every valid recovery. Invalid reuse never yields a successful record. State is released on close. |
| Compatibility | Existing offline tests pass. Add focused CPU fixtures and opt-in Qwen4 integration tests. Existing evidence remains readable. A changed probe identity triggers revalidation. No earlier result is silently upgraded. |

**Fidelity rule.** Require exact matches for IDs, timing, stop reasons and greedy token sequences on the qualification panel. Start with maximum absolute error of 10⁻⁴ nats per scored token and relative L2 error of 10⁻⁵ on audited vectors, using an absolute 10⁻⁶ tolerance near zero. Freeze the tested backend, precision, batch shape, reference and limits in the record. Check every arm used for a final verdict by fresh execution. A changed winner, route under test, decision threshold or verdict disqualifies reuse for that comparison even if a numerical bound passes. Record near ties and report the first mismatch. Never loosen tolerances after seeing verification results.

If splitting alone changes the conclusion, use the ordinary full run for that case. If restore differs from the equivalent fresh split, quarantine that restore configuration until requalified. Report full-only support explicitly. Phase 1 requires a demonstrated restore on the primary target that saves prefix processing under repeated alternatives and passes the fidelity suite. The separate speed target governs automatic use.

### B. Economics — required to enable reuse by default

Use the same model process configuration, prompts, split points, alternatives, controls, assays and observed sites. Compare fresh full execution of the **same component operation** with prefix reuse. Disable completed-result hits. Alternate execution order after warm-up. Count construction, observation, synchronization, copies, rejected branches, fallback and teardown. Report one-time startup separately.

Proposed fixture matrix: 200 and 2,048 input tokens, edits at the midpoint and final token, 1, 4 and 8 branches per prefix, next-token scoring and greedy generation up to 32 tokens. Use at least five paired repetitions per measured workload. Publish raw paired times, median speedup, range, peak extra bytes, hit and fallback counts, and the smallest branch count where reuse pays. A warm branch alone is an invalid denominator.

Compute the speedup for each pair as fresh wall time divided by reuse wall time. Target **at least 1.5× median end-to-end speedup** on the 2,048-token, final-position, eight-branch scoring workload with no fidelity failures and within a caller-specified memory cap. For one-off or short runs choose the cheaper qualified path. If the target fails, retain explicit reuse for diagnosis and keep automatic selection off. A speedup for scoring is no claim about generation.

### C. Discovery — required to recommend the method over simpler tools

Use the [lookup experiment](evidence.md) as a regression fixture. Its 12 cases are spent. Use fresh parcels, fields, layouts and phrasings for the prospective comparison. Use fresh examples of a second, unrelated task from the [discovery ledger](https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/docs/discovery-ledger.md) to test transfer before recommending general use.

1. Establish the unmodified failure rate and inspect replies. On separate matched cases, ask whether the requested fact is printed. Explicit recognition establishes performance under that question only. If the intended deficit is absent, log the tested conditions and stop the behavioral trial.
2. Freeze candidate policies, equal discovery budgets, verification reserve, target improvement, permitted losses, grouping, sample size justification and stopping rule. Compare a prompt-only reference, an existing scheduled activation approach and the component method. Give each search the same information and charge all nomination and control work. Record any hand-selected sites.
3. Before fresh execution predict which cases should change, which should remain protected and what downstream response is expected. Test necessary lookup with correct arguments, redundant calls, direct answers, wrong-field copies, placeholders, guesses, malformed calls and final correctness separately. Keep tool availability, checkpoint, reasoning mode, sampling and scoring fixed.
4. Report prediction error, paired target and protection outcomes, controls, inconclusive cases, seconds, attempted candidates and investigator-written code. Recommend the new method for this task only if it reaches the same frozen behavioral bar at lower total cost, reaches a superior protected outcome at equal cost, or resolves a predeclared mechanism question that the simpler comparison leaves open. State which benefit was observed. A failed search still counts against the budget.

For the lookup comparison, score a redundant call even if the eventual answer is correct. A successful change must reduce printed-bay lookups, retain correct missing-bay requests and preserve direct tag answers. The experiment owner freezes quantitative margins and required precision on development evidence. If any protected bound cannot be resolved, report the comparison as inconclusive.

A valid, economical tool can ship with an inconclusive discovery verdict. A reliable method of producing extra calls or suppressing all calls fails the gardening objective.

## 6. Subsequent phases

### Phase 2 — Addressable observation, knockout and replacement · High

**Question.** Which components participate in the decision, and can another contribution substitute for them?

- Extend the same address and exposure model to full-attention query heads, recurrent value heads, routed experts and shared experts. Identify the signal boundary explicitly, such as a head after gating and before output projection. Keep head output, recurrent state, router decision and expert write distinct. Verify runtime head ordering, including grouped and packed layouts.
- Observe multiple requested sites and schedules in one pass where possible. Return compact route, gate, norm and timing summaries by default. Let the caller request bounded raw rows. Provide candidate rankings with units, selection rules and controls. Label fixed-gate margin decompositions as observational and show reconstruction error and unassigned terms.
- Allow per-event scaling, zeroing, and replacement with an aligned donor contribution. Specify whether the donor supplies an unweighted vector with the recipient's gate or the complete weighted write. Never change routing implicitly. Reject incompatible shapes, ambiguous alignments and overlapping writes without explicit ordering.
- Compare single, joint and leave-one-out changes at matched doses. Estimate the interaction on the caller's outcome scale. Test suspected compensation by blocking the proposed responding component in a separate arm. Report both single effects and the joint effect.

**Exit test.** Reconstruct the supported aggregate within frozen tolerance. Recover planted component identities through rank changes and packed-head permutations. Self-replacement is a sham. Cross-case replacement agrees with an independent reference. Recover a known redundant pair and a known interfering pair, then report at least one real matched-control study with generated replies. A null real result is admissible.

### Phase 3 — State transplantation and branching · High

**Question.** Does a transient manipulation leave the model in a condition that changes later behavior?

- Generalize the single prefix to an immutable tree of labeled checkpoints with explicit parentage, branch-local edits, bounded retention and restore from the nearest valid ancestor. Support unrelated suffixes, repeated interventions and multiple children without sibling contamination.
- Add precisely scoped recurrent coordinate, vector and head-state transfers. Extend the [existing transplant technique](../../src/aivudu/dynamics_qwen.py) and [paired-state checks](https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/examples/compose_verify.py#L203-L250). Identify donor, recipient, before/after-update boundary, alignment, mask and scale. Verify the whole recipient bank outside the mask. Leave KV, convolution history and other layers unchanged at the instant of transfer unless explicitly selected.
- Support sampled branches only after serializing or reconstructing the sampler state and random draw position. Declare common versus independent draws. Separate continued free generation from replay on identical subsequent tokens.
- End the manipulation at a recorded boundary. Measure persistence over delays, distractors and reversals, including conditions where the recruited behavior should cease. Compare self, unrelated donor, neighboring coordinate and textual invitation controls.

**Exit test.** Reproduce the existing paired-register transplant with neither, either and both coordinates exchanged. Recover the same observations after reordering and evicting branches. Demonstrate a transient native-behavior study with fresh protected cases. Report whether persistence survives a forced common suffix, since earlier generated words can carry the effect themselves.

### Phase 4 — Temporal attribution · High

**Question.** Did information fail to arrive, decay before use, or remain available while another strategy won?

- Align token trajectories at investigator-defined events. Show separately what was active, what was readable on held-out groups, what contributed under fixed gates or routing, and what changed under actual intervention. Mark omitted or incomparable positions explicitly.
- For supported recurrent heads, separate retention under decay alone, subsequent overwrite, delivery to the readout and downstream gating. Reconstruct measured state or report residual error. For attention, distinguish attention mass from the value contribution. Charge capture volume and replay cost before tracing.
- Link every proposed origin or loss window to a targeted intervention with matched off-window or irrelevant-event controls. Provide numerical records usable by imaging tools and a compact time-by-component view. Preserve the underlying aligned case IDs and uncertainty.

**Exit test.** On planted delays, overwrite and blocked-read fixtures, distinguish retained but unused information from erased information. On a fresh task, predict a consequential time window before testing it against adjacent windows and a simple last-token reference. Report misses and cost even when the map looks convincing.

### Phase 5 — Mutation testing · Medium

**Question.** How often would our inexpensive validation miss an independently demonstrated regression?

- Use reversible component changes, existing failed adapters and known interference cases as mutations. Start from saved runs when identities match. Require a broader independent reference suite, a candidate suite, no-op repeats and recovery checks. Record overlap and avoid using the same items both to define harm and to score detection.
- Freeze harm and alarm thresholds. Report the fraction of independently harmful mutations detected, missed regressions by protected capability and severity, alarms on clean repeats, failed restorations, mutations that never acted and effects below reference resolution. Compare equal-size random suites using held-out references. Count cost per detected regression.
- When selecting a smaller suite, split by mutation source or affected component family before selection. Evaluate it on unseen families. Keep natural regressions distinguishable from synthetic damage.

**Exit test.** A deliberately incomplete suite misses a planted protected failure. Report the blind spot, validate an improved suite on held-out damage and verify clean restoration between trials. Too few harmful mutations yields an inconclusive verdict with counts.

### Phase 6 — Interactive breakpoints · Medium

**Question.** Can the investigator inspect an unexpected activation while enough of the computation remains to test a hypothesis?

Support bounded conditions on position, layer, component, routing and measured thresholds. Return the exact stop boundary and a summary of available values. Permit inspect, step, branch, edit, resume and abort in the isolated lab. Distinguish a true in-pass pause from a replay to the same boundary. Set resource and idle limits, release abandoned contexts, record commands and export a replayable trial. Human or agent choices made after inspecting verification state spend those cases.

**Exit test.** Pause/resume without an edit matches fresh execution. A recorded interactive edit matches the scheduled equivalent. A dropped client, stale command or timeout leaves no armed edit. Publish the overhead with breakpoints disabled, armed and firing.

### Phase 7 — Declarative circuits · Low, conditional

**Question.** Do recurring experiments justify a more concise representation?

Start only after two independent investigations repeat the same composition work. First serialize typed Python objects for observations, thresholds, windows, gains, replacements and controls. Define ordering, signal lifetime, reset, and whether each rule can affect the current token or only a later one. Reject backward dependencies and ambiguous cycles. Lower to the same checked operations and evidence records. Add a text language only if it materially reduces authoring or review errors.

**Exit test.** Round-trip two real experiments and reproduce their event traces, exposure, control outcomes and replies. Explain unsupported deployment operations explicitly. Only the existing synthesis and independent stock-runtime verification path can establish an adapter result.

## 7. Requirements across releases

- **Evidence.** Version the operation, address mapping, numerical settings and assay. Separate raw execution identity from interpretation so a scorer change permits rescoring but cannot inherit a verdict. Preserve parent records, splits, limitations and failed attempts. Reject verification leakage, including donors used for discovery.
- **Cost.** Supply a wall-time estimate using earlier runs and obtain user approval before significant GPU use. Extend Runner estimates and Session budgets to include observation, restoration, branch multiplicity and control arms. Reserve verification time before exploration. Record partial work on cancellation. Report uncalibrated estimates as such. Keep raw state in memory by default and opt into bounded, local persistence under the [privacy checklist](../../PRIVACY.md).
- **Usability.** Each release includes a capability query, a focused offline example, a real-model recipe with explicit dependencies, a task-index entry and a failure-guide entry. A new investigator should be able to reproduce a comparison without writing a probe client or editing the library.
- **Portability.** Surface a support matrix per runtime, model family, tensor layout and precision. Publish measured support separately from inferred compatibility. An unsupported address must never silently resolve to a broader layer edit.
- **Deployment.** Report separately whether an intervention is diagnostic, a candidate for synthesis, compiled, or verified. Measure a compiled approximation again against the frozen base, a simpler prompt and protected behaviors. A temporary state change carries no deployment guarantee.

### Ownership of the interfaces

| Owner | Responsible for | Must stay independent of |
|---|---|---|
| Probe and runtime backend | Physical tensor mapping, state lifecycle, intervention, integrity witnesses, measured work | Task prompts, success criteria, interpretation |
| Runner and schedules | Token alignment, histories, controls requested by the caller, comparable runs, realized exposure | Selecting the best scientific hypothesis |
| Session and ResourceMap | Budget, provenance, paired analysis, revalidation, status and evidence reuse | Opaque device memory and runtime-specific addresses |
| Investigation | Nomination, donors, protections, scoring, thresholds, stopping and interpretation | Hand-written graph hooks or cache manipulation |

## 8. First implementation decision

The [first feasibility test](components.md) passed for matched split execution. The original decision was to start with an end-to-end feasibility test on one verified Qwen4 layer. Can the probe read the true selected IDs, mute one corresponding weighted output and restore the same preceding history for a second arm? Compare against full execution and the routed-sum oracle before designing any broader interface. Publish the witness, mismatch report, elapsed time and peak state size.

If the graph hides the required identity or the history omits part of the recurrent computation, report exactly which boundary failed. Keep independently validated observation or full-execution capabilities available. Do not substitute a slot for an expert, describe a recomputed prefix as a cache hit or claim a causal result from a trace alone.

**Design basis** — [Evaluation and source links](README.md) · [Local evidence and licenses](evidence.md) · [Aivudu vision](../vision.md) · [Discovery contracts](../api.md#behavioral-discovery) · [Earlier discovery PRD](https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/docs/discovery_prd.md)
