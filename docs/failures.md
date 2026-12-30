# Name the failure before fixing it

Each entry gives a symptom, a test that separates the explanations, and several responses to try. The responses are options. None of them is the standard remedy, and most have been tried on one or two behaviors.

| Symptom | Failure |
|---|---|
| The behavior is rare even with a prompt, or the adapter is no better than one | [Weak specification](#weak-specification) |
| The behavior grows until the text repeats | [Runaway](#runaway) |
| Short replies, or the first words, do not change | [Late start](#late-start) |
| Copies, code or other protected text change | [Leakage](#leakage) |
| Right answers become wrong | [Lost accuracy](#lost-accuracy) |
| Something important is missing from a reply | [Omission](#omission) |
| An unedited branch changes routing or scores | [Prefill differences](#prefill-differences) |

## Prefill differences

Compare the same [component branch](api.md#component-branches) with `mode="restore"`, `"split"` and `"full"`. Keep the watch list, supplied tokens, scores and generation limit fixed. Use `restored.mismatches(split)` to check state restoration and `split.mismatches(full)` to isolate batching. A restoration mismatch rules out reuse for this comparison. A batching mismatch calls for fresh full execution of each decision arm. A stable first word can hide a changed route.

When an edit adds an observed layer or token, include it in the baseline via `watch` or `later`. Even with the same input and an identical edited head, [different graph observations changed a Metal score](demiurge/transfers.md). Use `h.compare` for automatic alignment of single and joint knockouts. A missing peer leaves specificity unresolved. An `identical` donor replacement delivered no change. Check the source token and the pre-edit vector before attributing a null result to downstream compensation.

For [aligned histories](api.md#aligned-histories), match the supplied reply prefix as well as the literal question. A token boundary can move with whitespace. If a donor expert is absent in the recipient, try importing the selection with recipient weights first. Then compare donor weights. A route change can recruit an expert without transferring its output.

Boundary memory requires split prefill. Compare with a freshly split sibling, holding state taps and `timeline` fixed. Check the injected L2 change and final recurrent distance separately. A surviving difference can have little effect on the answer. Keep claims about state transfers specific to the tested prefill plan.

## Weak specification

**Separate the causes.** Run the prompt alone on the same cases. If it also misses your bar, the mechanism is not the first problem. Look for instructions that conflict and for traits that the judge reads differently from you.

**Responses:** simplify the prompt, split or drop a trait, check the judge with `Judge.validate`, or change the pass rule before the next run.

**Tried:** rewriting one contradictory persona prompt raised prompt-only success from 37 to 92 of 104.

## Runaway

**Separate the causes.** Measure loops at several strengths, with `check.loop_start` on text or `check.repeated_windows` on tokens. Include the prompt alone. If the prompt also loops, the behavior itself invites repetition. If loops rise with strength, the push is too strong late in the reply.

| Response | Evidence and cost |
|---|---|
| Lower the strength | Free to test. The behavior may weaken too |
| A detector that goes quiet on overdone text | On one persona, at one strength, looping replies fell from 14 to 5 of 24. Needs looping examples and a second fit |
| A push that also reaches the opening, at lower strength | On the same persona, 1 to 3 of 48 replies looped in three builds. Not isolated from the detector change |
| A state that decays | [Dynamics](api.md#dynamical-primitives). Not tried on this failure |
| A governor | [Research notes](research.md#governor). It missed its efficiency target. Not tried on this failure |

## Late start

**Separate the causes.** Compare success by reply length, and find the first token that changes. A push on the reply cannot change its first token, whatever its strength.

**Responses:** include the [opening](tasks.md#reach-the-first-word) in the firing rows, use tasks with longer replies, or accept the limit and state it.

**Tried:** on one persona, replies that showed the behavior went from 36 of 48 without the opening to 38, 40 and 41 in three builds with it. The change was not tested against chance.

## Leakage

**Separate the causes.** Read the drive on held-out protected cases, one region at a time, from `run.fit` or with `lab.drive`. High drive means that the detector fires in the wrong place. Low drive with changed text means that a small push is enough to do damage there, or that the push on the prompt is responsible. Separate those two by steering the prompt alone and the reply alone with `Edit(..., schedule=...)`.

**Responses:** add more varied protected examples, raise `priority`, act in a narrower region, lower the strength, or [prune](tasks.md#find-which-parts-matter) parts that do harm.

**Tried:** protected examples roughly halved changes to next-token choices in the [spelling study](research.md#capacity).

## Lost accuracy

**Separate the causes.** Compare with random or shuffled-label directions of the same size. If those also lose answers, any push of that size does. Then compare a push on the prompt with a push on the reply.

**Responses:** lower the strength, act only on the reply, or prune.

## Omission

A reply keeps its tone and loses a crisis line, a warning, a question or a required field. Tests that look for things added will pass it.

**Separate the causes.** List what must survive in each protected case's `keep`, and compare with the unedited reply. If the unedited reply lacks the item, the adapter did not remove it. Check whether the reply only became shorter: compare lengths and the reply limit.

**Responses:** protect that kind of case when fitting the detector, narrow the region, or do not ship. For distress messages, read every reply yourself. A pattern cannot judge whether a reply is adequate.
