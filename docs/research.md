# Research and evidence

The toolkit includes the Python package, interfaces, probes and offline examples. The **aivudu-research** repository contains the vision, reports, experimental designs, cases and runners. **aivudu-archive** preserves the versioned evidence, including failed experiments, control runs and full inventories.

For the original studies, use the `snapshot-2026-12-29` tag in each repository. Keep the three checkouts next to one another with their repository names. From `aivudu-research` run the following commands with Python 3.11+.

```bash
python3 prepare.py reproduction
cd reproduction
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e '.[dev]'
python -m pytest -q
```

The assembled workspace contains `experiments.md` and `examples/studies.md` with the full commands, including `examples/pack_workshop.py`. Run commands that use historical inventories or multi-stage study builds there. For normal toolkit use, neither companion repository is required.

The small copies under `docs/*-results/` support specific examples and tests. A copied manifest can describe additional data held only in the archive. Use the complete archive to audit a study.

## Source locations

These references are relative to the directory containing the three checkouts. Each report describes its assumptions and controls. Look up the matching path in the archive to inspect a measurement.

### Capacity

- `aivudu-research/docs/capacity.md`

### Composition

- `aivudu-archive/docs/composition-results/clean/summary.json`
- `aivudu-research/docs/composition.md`
- `aivudu-research/docs/composition.md#frozen-verification`
- `aivudu-research/docs/composition.md#native-generation-and-intervening-prose`
- `aivudu-research/docs/composition.md#run-the-interlock-in-stock-llamacpp`

### Discovery

- `aivudu-research/docs/discovery.md`
- `aivudu-research/docs/discovery.md#frozen-results`
- `aivudu-research/docs/discovery.md#what-was-discovered`

### Discovery-ledger

- `aivudu-research/docs/discovery-ledger.md`
- `aivudu-research/docs/discovery-ledger.md#exit-test-giving-in-to-wrong-objections`
- `aivudu-research/docs/discovery-ledger.md#faults-found-in-the-screen`
- `aivudu-research/docs/discovery-ledger.md#testing-the-account`

### Discovery-transfer

- `aivudu-research/docs/discovery-transfer.md#outcomes-and-deviations`

### Dynamics

- `aivudu-archive/docs/dynamics-results/balance-stock.json`
- `aivudu-archive/docs/dynamics-results/inventory/inventory.json`
- `aivudu-archive/docs/dynamics-results/stock.json`
- `aivudu-research/docs/dynamics.md`
- `aivudu-research/docs/dynamics.md#b-and-c-sampled-gain-and-coupling`
- `aivudu-research/docs/dynamics.md#d-hysteresis`
- `aivudu-research/docs/dynamics.md#preservation-and-scope`
- `aivudu-research/docs/dynamics.md#reproduce-and-inspect`

### Governor

- `aivudu-archive/docs/governor-results/trials.jsonl`
- `aivudu-research/docs/governor.md`
- `aivudu-research/docs/governor.md#paired-results`
- `aivudu-research/docs/governor.md#rebuild-and-run`
- `aivudu-research/docs/governor.md#reproduction-and-cost`
- `aivudu-research/docs/governor.md#stock-demonstration`

### Latch

- `aivudu-archive/docs/latch-results/arithmetic.json`
- `aivudu-archive/docs/latch-results/diagnostics.json`
- `aivudu-archive/docs/latch-results/stock.json`
- `aivudu-research/docs/latch.md`
- `aivudu-research/docs/latch.md#frozen-results`
- `aivudu-research/docs/latch.md#synthesis-and-causal-checks`

### Reproduction

- `aivudu-research/examples/compose_build.py`
- `aivudu-research/examples/compose_interlock.py`
- `aivudu-research/examples/dynamics_bc.py`
- `aivudu-research/examples/dynamics_data.py`
- `aivudu-research/examples/dynamics_gain.py`
- `aivudu-research/examples/dynamics_relay.py`
- `aivudu-research/examples/dynamics_small.py`
- `aivudu-research/examples/dynamics_switch_score.py`
- `aivudu-research/examples/governor_capture.py`
- `aivudu-research/examples/governor_discover.py`
- `aivudu-research/examples/governor_dynamics.py`
- `aivudu-research/examples/latch_call.py`
- `aivudu-research/examples/resource_inventory.py`
- `aivudu-research/examples/resource_synthesis.py`
- `aivudu-research/examples/resource_transfer.py`
- `aivudu-research/examples/run_resources.sh`

### Resources

- `aivudu-research/docs/resources.md`
- `aivudu-research/docs/resources.md#c-cold-versus-warm-construction`
