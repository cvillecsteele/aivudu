# What crosses the shared question?

30 December 2026 · [API](../api.md#aligned-histories) · [Example](../../examples/aligned_histories.py) · [Integration test](../../tests/test_aligned_probe.py) · [PRD](prd.md#implemented-slice)

**The donor route recruited experts missing from the recipient.** Copying both IDs and weights gave the largest increase in the immediate score of “7” among these interventions on both backends. One recurrent head retained a measurable state difference through the question, but the score effect changed sign across backends. Neither measurement establishes that the model recovered the answer.

## Matched pair

The donor starts with “The number is 7.” The recipient starts with “There is no number available anywhere in this message.” Each continues on a new line with “What is the number?” Align from “What is” through the rendered assistant opening. The exact common suffix has 12 supplied tokens, starting at positions 23 and 27. Observe layers 24 and 27 throughout and measure the next log probability of “7” after each supplied token. Generate up to three greedy tokens after release.

| Next log probability after the suffix, nats | CPU | Metal |
|---|---:|---:|
| Given context | −3.5147 | −4.3979 |
| Missing context | −8.2178 | −10.0409 |
| Import layer 24 head 5 matrix once | −8.0964 | −10.0656 |
| Import convolution channel 4736 once | −8.0077 | −10.0408 |
| Replace head 5's gated output at all 12 positions | −7.8088 | −9.7641 |
| Import layer 24 selections with recipient weights at all 12 positions | −7.5245 | −8.9244 |
| Import selections and weights at all 12 positions | −6.9422 | −7.8147 |

Each intervention starts again from the missing context. The two memory transfers occur before the first aligned update. A matrix transfer moved the head by 0.25034 L2 on CPU and 0.25087 on Metal. At suffix end the distances from the untreated recipient were 0.12904 and 0.12779. Transferring the convolution channel alone left head distances of 0.00375 and 0.00249. These distances include later updates. They do not identify the information retained.

Of 96 expert slots across 12 events, 52 on CPU and 53 on Metal used an ID absent at that event in the untreated recipient. Repeated IDs count at every event. On CPU only the selection-plus-weights arm changed the three-token opening, from `**One.**` to `The number is`. On Metal the untreated recipient already began `The number is` and none of these edits changed that opening. The immediate digit score misses answers preceded by words. A behavioral investigation needs longer replies, answer-aware scoring, varied facts and protected cases.

## Rank a single event

Knock out each head's write at offset zero, together and separately. Match one active head per site by relative L2 norm within 50%, excluding both candidates, seed zero. Also transfer each donor output at offset zero. Score “7” at suffix end. Measure persistence from the eleven later next-token scores using an absolute threshold of 0.01 nats. The [definitions](../api.md#rank-causal-contributions) distinguish removal loss, transfer gain, excess magnitude over a peer and conditional loss.

| Backend and head | Necessity | Sufficiency | Specificity | Conditional | Last lag |
|---|---:|---:|---:|---:|---:|
| CPU 24/5 | −0.19157 | +0.22074 | +0.13097 | −0.04327 | 11, at horizon |
| CPU 27/2 | −0.08218 | −0.07576 | −0.03632 | +0.06613 | 11, at horizon |
| Metal 24/5 | −0.00382 | −0.00243 | −0.00121 | −0.00361 | 1 |
| Metal 27/2 | +0.00610 | +0.01288 | +0.00475 | +0.00630 | 7 |

The transfer ranking reverses across backends. On CPU, removing head 27/2 alone improved the score, but removing it when 24/5 was already absent hurt. A single pair and one matched peer give no population uncertainty estimate. Treat this as a check on the instruments. No held-out behavior or competency protection was tested.

## Controls and reproduction

- Self-transfer of memory and routing matched the untreated run. Restored and freshly split state transfers matched under the [branch audit](../api.md#component-branches). Repeating an untreated sibling after edits reproduced it. A separate ordinary prefix trace reconstructed the whole expected state bank byte for byte. Reverse-direction transfers also exercised a coordinate, a disjoint row and a convolution slot.
- For IDs present in both contexts, the recipient expert vectors agreed across routing policies after dividing out the gate. Newly recruited outputs differed from donor outputs. An independent unsplit router trace reproduced the recipient gates on imported IDs at the last token. A simultaneous knockout reached a newly recruited ID. These checks cover this graph and these cases.
- [Offline fixtures](../../tests/test_components.py) exercise invalid alignments and donors, overlapping masks, missing exposures and planted effects in both assay directions.

Use the [same two-shard Qwen4 Q5_K_M checkpoint](components.md#reproduction), llama.cpp 1.1.1 build 12977 (`1579b0254`), no adapters, reasoning off, one slot of length 512, restored split prefill and all-position logits. The recorded probe measurement digest is `8944280915c6a4427592b831c6f55b7c424b25c28f1e47d458070b9c3fe24b24`. The aligned test ledger recorded 69 passes and 554 tokens per backend, 14.99 seconds on CPU and 4.30 seconds on M2 Max Metal. These counts exclude direct reference traces, setup and test harness overhead. The complete three-test integration suite took 86.50 and 31.41 seconds respectively.

```bash
AIVUDU_COMPONENT_DEVICE=cpu python -m pytest -qs tests/test_aligned_probe.py
python examples/aligned_histories.py "$AIVUDU_MODEL" runs/aligned-example
```

Set `AIVUDU_MODEL` to the first shard. Use `gpu` for the Metal test or add `--device gpu` to the example. Choose a fresh example directory. Keep the raw inventory private.
