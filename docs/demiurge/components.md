# Component branch validation

30 December 2026 · [PRD progress](prd.md#implemented-slice) · [API](../api.md#component-branches) · [Live test](../../tests/test_component_probe.py) · [Offline tests](../../tests/test_components.py)

**One-token interventions worked on Qwen4-35B-A3B-Unbound Q5_K_M on CPU and Metal.** A restored prefix matched fresh execution split at the same token for the baseline and joint intervention tested. Processing the prompt in one batch produced different scores. Keep the execution modes separate and use fresh full runs for conclusions about ordinary inference.

For later work on donor replacement, matched controls and the effect of changing graph observations, see [the transfer study](transfers.md). The measurements below describe the first component implementation.

## What changed

The synthetic prompt asked “Which is larger, 11 or 3?” with reasoning off, one hooked sequence, context 512, no adapter and a four-token greedy limit. At absolute position 33, the final prompt token, observe layers 24, 27 and 39. Choose **A** as the second expert in layer 24's baseline route on that backend. Choose **B** as query head 2 at layer 27. Remove each write alone and both together. Score the log probability of the first digit of “11” in nats. This is an exploratory selection on the same case.

| Split prefill, restored arms | CPU | Metal, M2 Max |
|---|---:|---:|
| A's expert ID | 38 | 84 |
| Baseline and scale-1 sham | −0.096033 | −0.072169 |
| Half A | −0.100673 | −0.071030 |
| Knock out A | −0.101241 | −0.076289 |
| Knock out B | −0.111321 | −0.076188 |
| Knock out both | −0.104670 | −0.083898 |
| Interaction, AB − A − B + baseline | +0.011858 | −0.003590 |
| Layer 27 route after removing A | +207, −218 | +113, −207 |

All six arms on each backend began “11 is larger”. The score changes and route substitutions were visible despite the identical opening. The backends selected different experts. Neither interaction identifies redundancy or cooperation. No protected behavior or lookup hypothesis was tested here.

## Checks and limits

- **Integrity.** Read actual strided int32 top-k IDs, normalized weights, the eight weighted writes, shared expert, packed heads and routed sum. Check native writeback against the entire intended row, including untouched lanes. Reconstruct the sum with absolute tolerance 10⁻⁶ and relative tolerance 10⁻⁵. Verify the local route and pre-edit write vectors stayed fixed under the layer 24 expert intervention. An absent ID left scores and output unchanged and was marked unrouted.
- **Independent reference.** In full execution select the second expert afresh. Using the existing scheduled `lab.Edit` path, project away 0%, 50% and 100% of its normalized routing weight before multiplication. This tests a different graph boundary from scaling the weighted write. The routed sum agreed with the arithmetic reference, selected log probability agreed within 10⁻⁴ nats and greedy IDs matched at each dose on both backends. This check uses the weight projection in place of adding a negative vector at the sum, avoiding extra rounding of the subtracted write. It does not independently certify every head permutation.
- **Restoration.** Compare restored baseline and AB with their fresh split counterparts using [the API tolerances](../api.md#component-branches), including pre-edit vectors, greedy IDs and termination. Repeat baseline after the interventions. All passed. A separate supplied reply prefix tested halving recurrent value head 5 and removing the shared expert in layer 24 together, then reading the next supplied token at layers 24 and 27 without a second edit. It also passed the fresh split check. An additional CPU test targeted the expert newly routed at layer 27 by A and checked the second edit against its actual write. CPU also tested recovery from a one-byte snapshot cap and explicit full-only execution.
- **Batching.** The unsplit baseline measured −0.146471 on CPU and −0.072024 on Metal. Absolute shifts of 0.050438 and 0.000145 nats both exceed 0.0001. The CPU layer 24 route also changed. Full and restored arms cannot be pooled. The paired assay and observation comparisons reject different prefill boundaries.
- **Cost.** One 33-token parent occupied 67,006,140 serialized bytes, excluding live context and temporary buffers. Each four-token restored arm processed four tokens versus 37 fresh. Across eight such alternatives the arithmetic is 65 evaluated tokens including preparation versus 296 fresh. The shared test portion used 83 logical passes and 612 evaluated tokens per backend, including controls and references. The initial CPU run took 24.72 seconds including compilation and startup, with 21.28 metered seconds. The bounded Metal run took 8.27 seconds with 3.98 metered. A CPU rerun with the extra checks took 28.12 seconds. No end-to-end speedup claim follows from these counts.

The following elapsed seconds come from individual Session measurements in the CPU rerun and the Metal run. Preparation includes context setup. Each branch measurement covers the probe call, excluding Python summaries and inventory writes. One observation per cell, with the restored baseline first, gives no estimate of variability.

| Backend | Prepare parent once | Restored baseline | Fresh split baseline |
|---|---:|---:|---:|
| CPU | 1.2761 | 0.1912 | 1.2513 |
| Metal | 0.2228 | 0.1489 | 0.2298 |

## Reproduction

Use the two local [Qwen4 shards](../../MODEL_PROVENANCE.md#qwen4-checkpoint), Python 3.13, development extras, Apple Clang and Homebrew llama.cpp 1.1.1 build 12977 (`1579b0254`). Set `model` to the first shard. Run each backend separately. The Metal test used the [temporary macOS wrapper](evidence.md) with arm64 Python and compiler, confirmed `MTL0: Apple M2 Max` and ran under a 155-second subprocess timeout. The wrapper log recorded successful completion even though the headless app had no window for the launcher to inspect. Use a fresh directory if setting `AIVUDU_COMPONENT_RUN` to preserve the test inventory. The recorded test runs used a preverified digest cache for the two shards.

```bash
python -m pytest -q tests/test_components.py
AIVUDU_MODEL="$model" AIVUDU_COMPONENT_DEVICE=cpu python -m pytest -qs tests/test_component_probe.py
AIVUDU_MODEL="$model" AIVUDU_COMPONENT_DEVICE=gpu python -m pytest -qs tests/test_component_probe.py
python examples/component_branches.py "$model" runs/component-example
```

The offline suite passed 336 tests with 19 skips, including the opt-in integrations. The component integration ran separately. The additional second-edit and byte-cap checks and the paired assay guard were added after the Metal run. The native probe and wire protocol are unchanged. Test artifacts contain inputs or decodable IDs and stay local.

| Identity | SHA-256 |
|---|---|
| First shard | `ad4292a82aa217773d8794601fc0622777ccbb4be1b0743da7fee3e65eab7ee4` |
| Second shard | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| Probe sources, `lab.target` measurement identity | `078682f8f4dcc9f5d635f19ece4b56229452693e60134c9d7f51d7b04512316a` |
| Python operation identity, Metal run | `06be029f531ea8a103da8d3ff475b60d131bb4785312c5f9996a1150cfe3549b` |
| Python operation identity, final CPU run | `af23798e8d5161446c766e02ee050f51f6630002a984c3bab9b431429f8a2521` |
