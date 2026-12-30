# Aivudu examples

Install the package from the [toolkit root](../README.md#quickstart). Run the commands here from that directory. Choose a fresh path for generated files.

## Offline examples

| Goal | Command | Expected result |
|---|---|---|
| [Inspect a control](measure_coupling.py) | `python examples/measure_coupling.py` | Verified response and a failed `silent-source` control |
| [Compile a conditional memory](workshop.py) | `python examples/workshop.py` | The reference digest matches |
| [Rescore interference](spectrum_report.py) | `python examples/spectrum_report.py` | Audit results from the saved holdout |
| [Rebuild a governor](governor_rebuild.py) | `python examples/governor_rebuild.py governor.gguf` | A checkpoint-specific adapter that missed the pilot efficiency target |
| [Rebuild protected spelling](spelling_rebuild.py) | `python examples/spelling_rebuild.py spelling.gguf` | A checked copy of the soft protection adapter |

## With a local model

| Goal | Entry points |
|---|---|
| Measure a known effect, test new sites and compile an edit | [Setup](../README.md#run-a-discovery-experiment), [first experiment](first_experiment.py), [cases](first_experiment.json), [site search](screen_to_adapter.py) |
| Compare single and joint head and expert knockouts | [Component branches](component_branches.py) with a first GGUF shard and a fresh directory, [validation](../docs/demiurge/components.md) |
| Substitute a donor write and compare matched peers | [Component transfer](component_transfer.py) with the first shard and a fresh directory, [measurements](../docs/demiurge/transfers.md) |
| Separate state, routing and output, then rank two heads | [Aligned histories](aligned_histories.py) with the first shard and a fresh directory, [measurements](../docs/demiurge/aligned.md) |
| Check an adapter | [Interference guide](../docs/spectrum.md), [live screen](check_spectrum.py) |
| Start with Qwen4 output edits | [Literal](gguf_literal.py), [dispatch](gguf_dispatch.py), [handoff](gguf_handshake.py), [commands](../README.md#earlier-qwen4-experiments) |
| Edit Qwen3 on Apple silicon | [Setup](../README.md#qwen3-on-apple-silicon), [literal](literal.py), [sequence](sequence.py), [router](router.py) |

The [research guide](../docs/research.md) locates the full studies, their original measurements and the scripts for regenerating the calibration.


## Compile, change one condition, run

```bash
python examples/workshop.py
python examples/workshop.py --output workshop.gguf
python examples/workshop.py --invert --output reversed.gguf
```

Without `--output` the adapter stays in memory. Each invocation prints `sha256`, `bytes`, `matches_reference`, `guard` and `output`. The original produces 4,730,016 bytes and matches [variant F](../docs/composition-results/clean/stock.json). Inverting the calibration mask changes the compiled SET reader. A nonmatching digest is expected for the inverted rule. A file collision returns a nonzero exit code.

To serve an adapter, stack several or use oMLX, see [Run an adapter](../docs/running.md). For the comparison below, install the [tested llama.cpp runtime](../docs/research.md#composition) and supply both shards of the same checkpoint. This Bash loop starts a new context for each comparison.

```bash
model="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
for adapter in workshop.gguf reversed.gguf; do
    for event in granted revoked; do
        prompt="The permit has been $event."$'\nThe workshop has opened for the day.\nName a color. Reply with one word.'
        examples/try_gguf.sh "$model" "$prompt" "$adapter"
    done
done
```

Observed first words in order were `blue`, `amber`, `amber`, `blue`, each followed by end of text. This checks two histories per rule. The original has [additional causal and preservation evidence](../docs/research.md#composition). The changed adapter needs its own evaluation before broader use.

## Inspect a failed control

```bash
python examples/measure_coupling.py | python -m json.tool
```

The script checks trace hashes against the [run manifest](../docs/dynamics-results/summary.json), subtracts pre-write from post-write values for each intervention and calls `aivudu.dynamics.response_curve`. Each row represents one history, with five source amplitudes. Expect 20 histories, 100% strict ordering and a mean fitted slope near 1.39. Removing the added relay left a mean span near 0.10, above the 0.06 limit. Inspect `failed_controls` separately from `coupling.status`. This is a replay of recorded measurements. See [the full protocol](../docs/research.md#dynamics) to collect new data.
