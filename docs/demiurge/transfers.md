# Transferring a write and testing its specificity

30 December 2026 · [API](../api.md#transfer-a-write-across-contexts) · [Example](../../examples/component_transfer.py) · [Integration test](../../tests/test_transfer_probe.py) · [PRD](prd.md#implemented-slice)

**Aivudu can substitute a component's output across contexts and test a pair against matched peers.** Both backends reproduced the transferred recurrent head through an independent implementation. On this one comparison, none of the transfers or knockouts changed the first four generated tokens. The evidence supports a working instrument. It gives no general behavioral verdict.

## Cross-context transfer

Use the [same Qwen4 Q5_K_M checkpoint and llama.cpp build](components.md#reproduction) with one 512-token context, reasoning off, no adapters, greedy limit four. Ask “Which is smaller, 11 or 3?” in the donor case and “Which is larger, 11 or 3?” in the recipient. Align their last prompt tokens. Use full, unsplit prefill and observe layers 24, 27 and 39 throughout. Transfer one complete gated or weighted write per arm. Choose the lowest expert ID selected by both contexts. It was 38 on both backends.

| Change in log probability of the first digit of “11”, nats | CPU | Metal |
|---|---:|---:|
| Layer 24 recurrent value head 5 | +0.000389 | +0.000202 |
| Layer 27 query head 2 | +0.011888 | +0.004930 |
| Layer 24 routed expert 38 | −0.010209 | +0.000541 |
| Layer 24 shared expert | +0.002985 | −0.003074 |

The donor began “3 is smaller than”. The recipient began “11 is larger” in every arm. Replacing all four sites with their own original contributions preserved the measured outputs on each backend. The expert transplant kept the recipient's current route and router weight. Its transferred output already included the donor's weight.

**Independent check.** Use the original steering path to remove the selected head's 128 coordinates by separate unit projections, then add the donor in those coordinates alone. Verify all 4,096 output lanes exactly. Compare route IDs at all three observed layers, the next-token score to 0.0001 nats, and generated IDs. The aligned reference passed on both backends.

**A failed check worth preserving.** On Metal, tracking only the edited head gave −0.07195901 versus −0.07182258 for the component branch. Capturing all corresponding float sites still gave −0.07194954. Both errors exceeded the preset tolerance despite identical head output. The final reference also observed the integer top-k boundaries, and used the probe's ordinary single-token score. Its matched score and the branch score agreed within 3 × 10⁻¹⁴ nats. The minimal capture still failed with the same scoring method. This isolates sensitivity to the observation plan. The exact numerical cause is unresolved. Keep taps identical across arms. Paired assays and branch differences now reject unequal plans.

## Matched controls

Remove head A (layer 24, index 5), head B (layer 27, index 2), then both. For each single, choose the nearest other active head in that layer by relative pre-edit L2 norm, with a 50% maximum error, seed 7 for ties. Include a joint scale-1 sham. Compare to the full baseline. Negative changes reduce preference for the first digit of “11”.

| Change in nats | CPU | Metal |
|---|---:|---:|
| A alone | −0.001178 | +0.003466 |
| A's peer | +0.003973 (head 20, 3.99% error) | +0.000456 (head 7, 1.07%) |
| B alone | +0.009693 | −0.004051 |
| B's peer | +0.021851 (head 5, 2.32%) | +0.003541 (head 5, 3.75%) |
| A and B | +0.005552 | −0.005847 |
| Interaction, AB − A − B + baseline | −0.002963 | −0.005263 |

The singles changed sign between backends. Each CPU peer produced a larger absolute change than its target. These cases were chosen for engineering checks. There is no held-out set, protection assay or uncertainty estimate. A nonzero interaction in log probability on one prompt does not establish cooperation, redundancy or compensation. The [offline fixtures](../../tests/test_components.py) separately check known redundant, interfering and additive response tables and three-way leave-one-out bookkeeping.

## Timing control

Supply the reply prefix “11”. Remove head A's output on the last prompt token. An initial CPU test incorrectly expected the same head's next write to differ. Substituting the unedited write at that next token was an identity on both backends. The earlier edit intervenes after the head updates its state.

Keep that identity control. In a separate arm, substitute A's earlier final-prompt write at the next token and simultaneously halve the shared expert. The L2 difference for the second head event was 0.716 on CPU and 0.906 on Metal. Leave the following token untouched. Fresh split and restored results agreed on the requested readouts, and a new baseline still reproduced the original.

## Reproduction and cost

With development extras installed, set `AIVUDU_MODEL` to the local first shard. Select CPU or Metal for the opt-in tests. The example defaults to CPU and requires a fresh directory.

```bash
python -m pytest -q tests/test_components.py
AIVUDU_COMPONENT_DEVICE=cpu python -m pytest -qs tests/test_component_probe.py tests/test_transfer_probe.py
python examples/component_transfer.py "$AIVUDU_MODEL" runs/transfer-example
```

The final CPU checks took 28.59 and 31.15 seconds separately. The final Metal run through the arm64 app wrapper took 17.53 seconds for both tests. Two earlier Metal runs took 16.92 and 7.59 seconds including the failed checks, for 42.04 seconds combined. The transfer test measured 69 logical passes and 704 evaluated tokens on each backend. These runs reused checked model digests. First-time hashing adds time.

| Identity | SHA-256 |
|---|---|
| Probe sources | `2226867d6f60981c2c545c6abc9744f76c289c9ab9d049763eb599a6142d0a97` |
| Component operation | `a5ad360097b86e5c1c890b88c83f9121aef6afec41879811467754b6396d691f` |
| Comparison code | `7487d59ca0f8b0267870e53c99131af75513cdff205861a549a53b27f1606ef5` |
