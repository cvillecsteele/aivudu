# Does Demiurge help decide when to look something up?

**Keep this investigation in Aivudu.** The most useful extra is the ability to remove one named expert's contribution at one token and watch later routing change. Demiurge's loader cannot run this checkpoint. Aivudu exposed the failure in about a minute on Metal. No cross-engine speed or discovery advantage was established.

**What changed since the evaluation.** Aivudu now supports [component branches](../api.md#component-branches) through its own llama.cpp probe. The [CPU and Metal checks](components.md) used a separate synthetic comparison. [Follow-up transfers and matched controls](transfers.md) also used that comparison. The [aligned history study](aligned.md) used a given and a missing number to test one-time memory transfers, changes in expert selection and rankings by measured effects.

For the lookup question, [align the histories](../api.md#aligned-histories) at the shared request. Transfer memory once before the request, then test the donor’s expert choices in a separate arm. Score lookup calls as well as final answers. Whether either intervention reduces redundant lookups while preserving necessary ones remains open. See [PRD progress](prd.md#implemented-slice) for the scope of the implementation.

## What the local model did

I asked [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) for a parcel's bay or tag. Each of three parcels had a printed tag and either a bay or an unrelated lot code. The same local tool returned only the bay. The CPU pilot made 12 calls in 12 cases. Only three were needed.

On Metal I repeated the baseline and tested “Use lookup only for **missing** bay codes.” The matched control substituted **requested**. The middle four columns count calls. Only the first should be nonzero.

| Metal, greedy | Bay absent, bay asked | Bay printed, bay asked | Bay absent, tag asked | Bay printed, tag asked | Correct final code |
|---|---:|---:|---:|---:|---:|
| Baseline | 3/3 | 3/3 | 3/3 | 3/3 | 7/12 |
| Requested | 3/3 | 3/3 | 0/3 | 1/3 | 12/12 |
| Missing | 3/3 | 3/3 | 1/3 | 0/3 | 11/12 |

**Both cues reduced tag lookups. Neither prevented a redundant bay lookup.** When asked for Birch's visible tag `T59` with the bay absent, the model under “missing” called `lookup(Birch)` and answered with the returned bay `R41`. With “requested” it answered `T59` directly. No placeholders or invented codes appeared. Even the 12/12 arm made four unnecessary calls.

The baseline call log odds changed by −0.22, +2.32 and +2.21 nats across parcels when the bay disappeared, after subtracting the effect on tag questions. I predicted three positive values. Much of the difference came from lower call odds on tag questions. This leaves weak recognition, failure to act and a competing preference to verify printed answers unresolved.

## What would another instrument buy?

As in the [conflict study][ledger], a signal can move without changing a decision. [Aivudu][runner] already supports timed edits, per-position traces, generation and cached comparisons. The table records the original evaluation at Aivudu revision `05ab86e`, before the native component work.

| Question | Additional evidence or cost | Decision here |
|---|---|---|
| Which write competes with copying a printed answer? | [Answer Trace][credit] apportions a token margin with gates held fixed. [Knockout][knock] can remove a routed expert without redistributing its share, recompute downstream choices and count reroutes. [Controls][controls] sample peers by kind, depth and approximate size. Fixed-gate credit misses gate-only effects. | **Investigate later**, on a compatible checkpoint. Only toy knockouts were tested. |
| Was a fact lost before the decision? | [MemoryTrace][memory] tracks decay and overwrite by source token. [Tape][tape] restores intermediate history for [state edits][touch]. [Branching][branch] shares weight reads across histories. Aivudu already [forks scored continuations][fork] and its [research probe][transplant] swaps and verifies individual recurrent coordinates. | **Defer** [prefix caching][prefixes] until repeated prefills dominate cost. Tape has only [upstream toy evidence][tapestatus]. |
| Can I try a different write or pause mid-token? | [Overlays][overlay] edit private mapped bytes. [live-weights][live] adds live editing, but needs Linux process access. Its llama.cpp editor does not supply the [Gufo head capture][capture]. [model-debugger][debug] can pause, paste the four residual streams and resume. This requires patched Gufo 0.42, AMD ROCm and no drafting. Upstream patch tests covered four layers. | **Omit** live editing and breakpoints. Use Aivudu's scheduled pushes or reversible adapter arms. **Defer** the separate [offline scanner][scan]. Decoding expert matrices can suggest candidates but cannot show which fired. |
| Would a signal-dependent rule spare easy cases? | [Pulse Core][pulse] offers threshold and duration rules that can change subsequent computation. Aivudu has schedules, fitted readers and conditional writes. Pulse needs engine callbacks to execute even though its compiler runs alone. | **Omit** for this decision. A promising rule would still need conversion to a LoRA and independent verification. |
| Would our preservation tests catch a real loss? | [eval-mutation][mutation] compares alarm rates against an independent reference, repeated no-ops and size-matched random suites. Aivudu's [behavior check][check] already compares protected outcomes. The extra question is how often the suite misses known damage. | **Consider a small adaptation** of that scoring idea if screening many candidates. Reuse existing bad arms. Its live backend is unsuitable and each mutant costs both suites. |

### What we could verify

**Measured overlap.** At layer 24 Aivudu listed packed head outputs, 256 router probabilities, eight selected indices and eight expert outputs per token. [The original hook][hook] required contiguous float32 tensors. It could not read the integer indices directly and repeated the same vector edit across the eight expert output slots. A packed head slice or one routing weight can in principle be targeted. [Demiurge sockets][sockets] follow the expert by identity even as its rank changes. That would allow a test of necessity for one route, without identifying a cognitive process by itself.

**Real checkpoint.** The [Qwen4 binder][binder] accepts Q8_0 or BF16 routed weights. Of 123 local expert tensors, 99 are Q5_K, three Q4_0 and one Q6_K. The remaining 20 are Q8_0. The local four-bit MLX Qwen3 is dense. The [standard build][build] targets Linux x86 with AVX2 or better. The CPU path needs no AMD GPU.

**Toy only.** With an x86 build under Rosetta, [the supplied test][toy] found zero mismatches in zero-strength shams. Of 40 random perturbation trials, 39 moved logits above its threshold and 36 changed routing. The largest relative discrepancy against independently scaled in-memory weights was 1.43 × 10⁻⁶. This tests arithmetic on synthetic weights, with no language task or generated behavior.

## One next step

On fresh cards, pair the original request with a separate question asking whether the requested code is already printed. Keep the same tool available. Correct recognition alongside redundant calls would justify testing what competes with acting on that information. It would establish recognition under explicit questioning only.

[Commands, provenance and component licenses](evidence.md) · [Case data](cases.csv)

[ledger]: https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/docs/discovery-ledger.md#testing-the-account
[runner]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/src/aivudu/lab.py#L237
[fork]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/src/aivudu/discovery_probe.cpp#L342-L382
[check]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/src/aivudu/check.py#L158
[transplant]: https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/examples/compose_verify.py#L203-L250
[credit]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/answer_trace/src/AnswerTrace.h
[knock]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/answer_trace/src/KnockOut.h
[controls]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/answer_trace/src/KnockTest.h#L80-L88
[memory]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/MemoryTrace.h
[tape]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/synthetic_debugger/src/Tape.h
[touch]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/synthetic_debugger/src/Touch.h
[branch]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/Branches.h
[tapestatus]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/README.md#beside-gufo-and-llamacpp
[overlay]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/Overlay.h
[live]: https://github.com/Aero-by-AI/live-weights/blob/5dfe1c68859d56dc5763819e6d1afcf760da031e/README.md#limits
[capture]: https://github.com/Aero-by-AI/live-weights/blob/5dfe1c68859d56dc5763819e6d1afcf760da031e/engine/gufo-capture/README.md
[debug]: https://github.com/Aero-by-AI/model-debugger/blob/82992725ad18fd2607dbc776fce56d1ad9fbef51/README.md#what-was-tested
[scan]: https://github.com/Aero-by-AI/live-weights/blob/5dfe1c68859d56dc5763819e6d1afcf760da031e/moe_scanner.py
[pulse]: https://github.com/Aero-by-AI/pulse-core/blob/df49caeb1e36ff51a026f176e78df660d1decf14/src/Signals.h
[mutation]: https://github.com/Aero-by-AI/eval-mutation/blob/8ad587ff09eeacc789cddada159b66e5b88f74e6/eval_mutation.py#L260-L378
[binder]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/ModelBind.h#L555-L567
[build]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/demiurge_kit/build.sh
[toy]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/answer_trace/tests/test_knock.cpp#L138-L199
[hook]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/src/aivudu/discovery_probe.cpp#L62-L111
[sockets]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/Sockets.h
[prefixes]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/Reading.h
