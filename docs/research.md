# Research and evidence

The toolkit includes the Python package, interfaces, probes and offline examples. The [**aivudu-research**](https://github.com/cvillecsteele/aivudu-research) repository contains the vision, reports, experimental designs, cases and runners. [**aivudu-archive**](https://github.com/cvillecsteele/aivudu-archive) preserves the versioned evidence, including failed experiments, control runs and full inventories.

The [Demiurge evaluation](demiurge/README.md) motivated an experimental [component API](api.md#component-branches) in this toolkit. The [validation record](demiurge/components.md) covers individual and joint knockouts on a synthetic comparison, the CPU and Metal measurements, and the limits of prefix reuse. [Transfer checks](demiurge/transfers.md) compare writes from another context, matched active peers and repeated edits on a fixed sequence. The [aligned history study](demiurge/aligned.md) separates a one-time memory transfer from repeated output and routing changes. The two tested heads reversed order by transfer gain between CPU and Metal. The [PRD](demiurge/prd.md#implemented-slice) tracks which instruments are available. These checks need only this checkout and the listed local dependencies.

To reproduce the companion studies, clone the three repositories side by side. This needs Python 3.11+.

```bash
git clone https://github.com/cvillecsteele/aivudu.git
git clone https://github.com/cvillecsteele/aivudu-research.git
git clone https://github.com/cvillecsteele/aivudu-archive.git
cd aivudu-research
python3 prepare.py reproduction
cd reproduction
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m pytest -q
```

For the original snapshot, follow the [tagged checkout instructions](https://github.com/cvillecsteele/aivudu-research#original-snapshot).

The assembled workspace contains `experiments.md` and `examples/studies.md` with the full commands, including `examples/pack_workshop.py`. Run commands that use historical inventories or multi-stage study builds there. For normal toolkit use, neither companion repository is required.

The small copies under `docs/*-results/` support specific examples and tests. A copied manifest can describe additional data held only in the archive. Use the complete archive to audit a study.

## Source locations

These links point to the research and archive repositories. Each report describes its assumptions and controls. Look up the matching path in the archive to inspect a measurement.

### Capacity

- [`aivudu-research/docs/capacity.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/capacity.md)

### Composition

- [`aivudu-archive/docs/composition-results/clean/summary.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/composition-results/clean/summary.json)
- [`aivudu-research/docs/composition.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/composition.md)
- [`aivudu-research/docs/composition.md#frozen-verification`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/composition.md#frozen-verification)
- [`aivudu-research/docs/composition.md#native-generation-and-intervening-prose`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/composition.md#native-generation-and-intervening-prose)
- [`aivudu-research/docs/composition.md#run-the-interlock-in-stock-llamacpp`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/composition.md#run-the-interlock-in-stock-llamacpp)

### Discovery

- [`aivudu-research/docs/discovery.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery.md)
- [`aivudu-research/docs/discovery.md#frozen-results`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery.md#frozen-results)
- [`aivudu-research/docs/discovery.md#what-was-discovered`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery.md#what-was-discovered)

### Discovery-ledger

- [`aivudu-research/docs/discovery-ledger.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery-ledger.md)
- [`aivudu-research/docs/discovery-ledger.md#exit-test-giving-in-to-wrong-objections`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery-ledger.md#exit-test-giving-in-to-wrong-objections)
- [`aivudu-research/docs/discovery-ledger.md#faults-found-in-the-screen`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery-ledger.md#faults-found-in-the-screen)
- [`aivudu-research/docs/discovery-ledger.md#testing-the-account`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery-ledger.md#testing-the-account)

### Discovery-transfer

- [`aivudu-research/docs/discovery-transfer.md#outcomes-and-deviations`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/discovery-transfer.md#outcomes-and-deviations)

### Dynamics

- [`aivudu-archive/docs/dynamics-results/balance-stock.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/balance-stock.json)
- [`aivudu-archive/docs/dynamics-results/inventory/inventory.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/inventory/inventory.json)
- [`aivudu-archive/docs/dynamics-results/stock.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/dynamics-results/stock.json)
- [`aivudu-research/docs/dynamics.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/dynamics.md)
- [`aivudu-research/docs/dynamics.md#b-and-c-sampled-gain-and-coupling`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/dynamics.md#b-and-c-sampled-gain-and-coupling)
- [`aivudu-research/docs/dynamics.md#d-hysteresis`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/dynamics.md#d-hysteresis)
- [`aivudu-research/docs/dynamics.md#preservation-and-scope`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/dynamics.md#preservation-and-scope)
- [`aivudu-research/docs/dynamics.md#reproduce-and-inspect`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/dynamics.md#reproduce-and-inspect)

### Governor

- [`aivudu-archive/docs/governor-results/trials.jsonl`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/governor-results/trials.jsonl)
- [`aivudu-research/docs/governor.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/governor.md)
- [`aivudu-research/docs/governor.md#paired-results`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/governor.md#paired-results)
- [`aivudu-research/docs/governor.md#rebuild-and-run`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/governor.md#rebuild-and-run)
- [`aivudu-research/docs/governor.md#reproduction-and-cost`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/governor.md#reproduction-and-cost)
- [`aivudu-research/docs/governor.md#stock-demonstration`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/governor.md#stock-demonstration)

### Latch

- [`aivudu-archive/docs/latch-results/arithmetic.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/arithmetic.json)
- [`aivudu-archive/docs/latch-results/diagnostics.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/diagnostics.json)
- [`aivudu-archive/docs/latch-results/stock.json`](https://github.com/cvillecsteele/aivudu-archive/blob/main/docs/latch-results/stock.json)
- [`aivudu-research/docs/latch.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/latch.md)
- [`aivudu-research/docs/latch.md#frozen-results`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/latch.md#frozen-results)
- [`aivudu-research/docs/latch.md#synthesis-and-causal-checks`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/latch.md#synthesis-and-causal-checks)

### Reproduction

- [`aivudu-research/examples/compose_build.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/compose_build.py)
- [`aivudu-research/examples/compose_interlock.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/compose_interlock.py)
- [`aivudu-research/examples/dynamics_bc.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/dynamics_bc.py)
- [`aivudu-research/examples/dynamics_data.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/dynamics_data.py)
- [`aivudu-research/examples/dynamics_gain.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/dynamics_gain.py)
- [`aivudu-research/examples/dynamics_relay.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/dynamics_relay.py)
- [`aivudu-research/examples/dynamics_small.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/dynamics_small.py)
- [`aivudu-research/examples/dynamics_switch_score.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/dynamics_switch_score.py)
- [`aivudu-research/examples/governor_capture.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/governor_capture.py)
- [`aivudu-research/examples/governor_discover.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/governor_discover.py)
- [`aivudu-research/examples/governor_dynamics.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/governor_dynamics.py)
- [`aivudu-research/examples/latch_call.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/latch_call.py)
- [`aivudu-research/examples/resource_inventory.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/resource_inventory.py)
- [`aivudu-research/examples/resource_synthesis.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/resource_synthesis.py)
- [`aivudu-research/examples/resource_transfer.py`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/resource_transfer.py)
- [`aivudu-research/examples/run_resources.sh`](https://github.com/cvillecsteele/aivudu-research/blob/main/examples/run_resources.sh)

### Resources

- [`aivudu-research/docs/resources.md`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/resources.md)
- [`aivudu-research/docs/resources.md#c-cold-versus-warm-construction`](https://github.com/cvillecsteele/aivudu-research/blob/main/docs/resources.md#c-cold-versus-warm-construction)
