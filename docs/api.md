# Building and checking weight edits

The base Python package includes the Qwen4 composition, resource, dynamics and governor APIs. The [README program](../README.md#program-a-memory-in-python) works from a wheel with no checkpoint. The [examples index](../examples/README.md) lists prerequisites and machine-readable results.

Looking for a tool by goal or symptom? Use the [task index](tasks.md) and the [failure guide](failures.md).

| Task | Public entry point |
|---|---|
| Test an adapter and label it | [Behavior check and label](#behavior-check-and-label) |
| Screen an adapter for interference | [Interference spectrum](spectrum.md#python-api) · [Holdout evidence](spectrum.md#family-holdout) |
| Compile the workshop example | [Conditional writes](#conditional-writes-in-python) |
| Choose storage and check connectivity | [Resource discovery and allocation](#qwen4-resource-discovery-and-allocation) |
| Specify, compose and evaluate continuous state | [Dynamical primitives](#dynamical-primitives) |
| Measure an internal signal and compile a leaky gate | [Reasoning governor](#reasoning-governor) |
| Compare aligned histories and rank intervention effects | [Memory and routing](#aligned-histories) · [Causal ranking](#rank-causal-contributions) |
| Observe and scale individual heads and experts | [Component branches](#component-branches) |
| Replace a component output and repeat edits over time | [Donor transfer](#transfer-a-write-across-contexts) · [Multiple tokens](#intervene-at-multiple-supplied-tokens) |
| Test joint effects against active controls | [Matched comparisons](#compare-matched-peers-and-joint-effects) |
| Find out how to change a behavior | [Behavioral discovery](#behavioral-discovery) |
| Edit an MLX model | [Decision](#1-define-the-decision) · [Writer](#2-choose-a-writer) · [Sequence](#3-track-an-ordered-sequence) · [Export](#6-export-replay-and-evaluate) |

## Conditional writes in Python

`aivudu.demos.load_workshop()` returns a fresh `Workshop` for `Qwen4-35B-A3B-Unbound-Q5_K_M`. The demo includes the permit reader, a workshop latch with an empty SET reader, a compact projection of the opening events and the joint answer port. Only the three direct convolution taps used by each latch are populated. Use this fixture for the workshop example. For a new register or event, collect the corresponding block inputs and native kernel.

```python
from aivudu import composition, demos

case = demos.load_workshop()
for rule, allowed in [
    ("when granted", case.permit_active),
    ("when absent", ~case.permit_active),
]:
    latch = composition.conditional_write(
        case.permit, case.workshop, case.downstream,
        event=case.opened, enabled=allowed,
    )
    print(rule, int((case.opened & allowed).sum()), len(case.compile(latch)))
```

The middle number counts enabled OPEN events in the calibration. Neither the labels nor Python callbacks run during inference.

| Argument | Contract |
|---|---|
| `source`, `target` | Two `aivudu.latch.Latch` objects in forward layer order. The source must already be exposed on the event during capture. |
| `downstream` | A matrix of normalized target block inputs, one row per token, or an `EventProjection` computed from that matrix. |
| `event` | A Boolean array marking candidate SET positions, with other positions for protection. |
| `enabled` | A Boolean array in the same token order. Both enabled and disabled event examples are required. |
| `penalty` | Positive ridge penalty, default 2.0. A cached projection requires the same penalty and event mask. |

`conditional_write` returns a copy of the target with its SET reader replaced. The effective fitting target is `event & enabled`. The demo’s `case.compile(latch)` binds the source, target and answer projections and returns ordinary GGUF bytes. It checks the target register. It does **not** check behavioral correctness. Compare the original digest to `demos.WORKSHOP_SHA256` and check changed programs independently.

### Using fresh observations

1. Use `aivudu.latch.compile_latch` with a chosen register, the convolution kernel, input rows and labels for idle, SET, RESET and read. See [the construction script](research.md#reproduction).
2. Call `composition.expose_on_event` to query the upstream latch on the new event. Install the source factors for capture. Record the downstream rows and observed guard values on matched histories, including off-event controls. [The interlock example](research.md#reproduction) shows the capture order.
3. Pass the captured rows directly to `conditional_write` for one fit. For repeated guards on a sparse event use `composition.EventProjection.fit(rows, event, penalty=2.0)` once and pass the result as `downstream`. Ridge projection is linear in the labels, so summing the readers at enabled positions recovers the fitted SET reader. The demo caches 31 such rows for 1,686 token positions. Refit if captures, row order, upstream edits or event positions change.
4. Use `composition.export_composition` on the projection dictionaries from the two latches and any output port. Check [state transitions, counterfactuals and unrelated behavior](research.md#composition) on the new adapter.

The numbered sections below cover the optional MLX backend. Use one `Compiler(local_model_directory)` per worker.

## 1. Define the decision

```python
from aivudu import Compiler, decision, discover_decision, select, export_candidate

c = Compiler("model")
want = decision(c, "Choose a color for a new folder. Use one lowercase word.")
keep = decision(c, "What color is a ripe tomato? One lowercase word.")
reader = discover_decision(c, prefer=[want], protect=[keep])
choice = select(c, reader, "blue")
folder = export_candidate(c, choice, "adapters/color")
```

This illustrates the calling convention. Use multiple representative contexts and separate checks for real tasks. The target must round-trip as one ordinary token. Leading spaces can change tokenization.

- `decision(c, prompt, after="", follow="")` applies the model's chat template. The generated prefix in `after` is part of the decision. The continuation in `follow` supplies later states to protect during construction.
- `chat_decision(c, turns, *, tools=None, system=None, after="")` accepts one user message or alternating user and assistant turns ending with a user. Use the same template and schemas for inference.
- `Decision.at(c, prompt_ids, prefix="", continuation="")` accepts an already formatted prompt. For exact token boundaries use `Decision(tuple(ids))`.
- `c.observe(prompt, layer=35)` returns the base post-attention residuals. `reader.score(states)` reads the signed gate before amplification. Use the same layer for the reader and states.
- `discover_decision` contrasts positive and protected decision states. Prefer and protect groups must be nonempty and disjoint. The model still generates the rest of the answer.

## 2. Choose a writer

The following primitives produce an `Effect` with a rank budget of 13 channels in the last MLP.

| Call | Meaning |
|---|---|
| `from_selector(c, choice)` | Convert a single-token selector to a composable effect. |
| `inhibit(c, reader, at, unwanted, margin=4, include_prefixes=True)` | Lower an unwanted token while preserving leading competitors at the reference decision. Prefix suppression can affect unrelated words. |
| `modulate(c, reader, at, shift=…, token=None)` | Apply a signed nominal logit change. The default token is chat stop. |
| `bind(c, examples, prefix=…, suffix=…, stop=True)` | Supply at least two distinct decision/value pairs. The model supplies the value. |
| `guard(c, effect, keep=…, exceptions=…)` | Veto activation on named exceptions while preserving specified anchors. |
| `sequence(c, start, steps)` | Write one token at each ordered `Step(before, token)`. Prefixes must include all earlier writes. |
| `compose(c, (effect, anchors), …)` | Guard each component against the others' anchors and allocate separate channels. Supply at least two components. |

For several native spans use `compile_policy`. Each distinct written token costs one channel, including optional stop. A `Native` span supplies positions where the writer should stay quiet. Pairing the same exact prefix with incompatible writes raises `SynthesisError`.

```python
from aivudu import Example, Native, compile_policy, decision

policy = compile_policy(
    c,
    [
        Example(
            decision(c, "Log ticket 123 from Ana."),
            ('{"id":', Native("123"), ',"name":"', Native("Ana"), '"}'),
            stop=True,
        ),
        Example(
            decision(c, "Log ticket 456 from Sam."),
            ('{"id":', Native("456"), ',"name":"', Native("Sam"), '"}'),
            stop=True,
        ),
        Example(decision(c, "What is a ticket?"), (Native("It records an issue."),)),
    ],
)
```

Literal and native spans must align with token boundaries. A binding does not guarantee accurate copying, JSON validity or type correctness.

## 3. Track an ordered sequence

[The runnable handoff](../examples/sequence.py) defines markers, construction samples, controls and fresh checks. Its core operation is

```python
from aivudu import Trace, compile_sequence, decision


def make_plan(c, markers, samples, controls):
    traces = [Trace(decision(c, prompt), bodies) for prompt, bodies in samples]
    return compile_sequence(c, markers, traces, protect=[decision(c, p) for p in controls])
```

Each sample supplies one body per marker in order. For markers `("Service:", "Status:", "Owner:")`, a body tuple could be `(" Mail\n", " Healthy\n", " Omar\n")`. Include the separator in each body. These spans supply example states, while the model generates its own values.

- Supply two or three markers with distinct initial tokens. Each marker token costs one writer channel. The default `stop=True` adds one terminal writer. Use `stop=False` to leave the final continuation native.
- The implementation accepts at most 13 writer channels and 2,556 construction positions including controls and variants. Optional `line_variants=True` adds a trajectory per trace with varied Markdown breaks and uses quieter residual coordinates. All bodies must then end with a newline.
- The adapter edits a final-layer attention group and the final MLP. A query head per marker measures whether its first token has appeared. A reference head attends to the assistant start. Their differences provide approximate state bits. Writers penalize disagreement with the expected stage.
- This is a soft presence detector. A marker can register before its value is complete. It cannot count occurrences or certify meaning. Long histories and quoted markers can interfere.
- `plan.inspect()` describes rank, markers, state assignments and reference error. With the matching reloaded model, `plan.trace(c, net, at, continuation=())` returns continuous bits, reference levels and gate scores. Pass continuation **token IDs** here. `plan.intervene(c, net, at)` substitutes each possible phase and returns next-token IDs for causal inspection. Neither diagnostic alters the exported model.

## 4. Route tool calls

`protected_router(c, routes, tools=schemas, system=system)` consumes `Route(prompt, name, arguments)` objects. Provide at least two tool names with distinct reference prompts. The name must be a single token at the Qwen tool-call boundary. Argument objects and closing tags supply protected continuation states. The router produces an effect.

See [router.py](../examples/router.py) and [tools.json](../examples/tools.json). Schemas use the function-tool format with object parameters. The reference validator checks declared keys, required keys, top-level JSON types and enums. It does not recursively validate arbitrary JSON Schema. Validate generated calls separately before use.

## 5. Compile a literal trigger and response

`p = c.compile(trigger, response, exclusions=())` builds an independent `Program`. To inspect or reuse its parts, call `c.discover_reader(trigger, exclusions=…)`, `c.discover_relay(reader, response)`, `c.discover_writer(relay)` and `c.compose(reader, relay, writer)` in order. The reader is at layer 6. The final writer uses layer 35. Changing the response requires a new relay and writer. The literal trigger limit is 32 tokens and the response limit is 12 tokens plus stop.

[The literal example](../examples/literal.py) verifies first. A `Suite` contains nonempty, disjoint positives, near misses and ordinary prompts. Positives must contain the case-sensitive literal trigger. Use `c.verify(p, suite, constraints=Constraints(), horizon=8)`. The decoding horizon is always large enough to include the intended stop token.

The defaults require at least 95% exact positive responses, at most 1% false responses and at most 1% changed token sequences in each protected group. Those are thresholds on the supplied tests. A handful of examples cannot establish population rates. Inspect `report.counts`, `report.failures` and `report.trials`. A forced `c.trace(p, prompt)` diagnoses the intended answer without measuring free generation.

## 6. Export, replay and evaluate

- `export_lora(p, path, report=report)` requires a passing report bound to that literal program. `export_candidate(c, plan, path)` accepts any supported plan and explicitly produces a research candidate. Both require a new directory.
- Outputs are `adapter_config.json`, `adapters.safetensors` and `program.json`. Keep FP32 factors separate from the quantized base. Merging, requantizing or casting can change behavior.
- `net = load_candidate(c, path)` loads a separate model. `generate(c, prompt, net=net, max_tokens=128)` accepts text or an uncontinued decision. The result contains `text`, `tokens` and `stopped`. Stop IDs are preserved in the tokens only. Omit `net` to run the base.
- `compare(c, net, prompt, max_tokens=128)` returns two independent greedy generations. Check for truncation first. `frame(markers, text)` returns case-folded field values for a complete ordered layout or `None` when the shape fails. Check values separately.
- `Replay(c, at, first_layer=35)` captures base layer inputs and KV history for one decision. Use `first_layer=6` for literal programs. Inspect `base_logits` or call `logits(net)` for full replay from that layer. `logits(net, window=8)` recomputes only the final eight positions and uses base history before them. This shortcut can miss earlier state. Verify against full replay and native decoding.
- Roll back by discarding the adapted model and its cache. The original compiler still owns an unchanged base.

For Qwen4, `aivudu.gguf.export_mlx(data, folder)` converts the bytes of an ordinary GGUF adapter to a new MLX folder for the same checkpoint. `mlx_factors(data)` returns the tensors without writing them. Both correct the value-head order and refuse activated adapters and unknown projections. See [running an adapter](running.md#omlx).

The pinned weight digest is `2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f`. Unsupported checkpoints and unstable constructions raise `SynthesisError`. Failed or mismatched verification raises `VerificationError`. Existing export directories raise `FileExistsError`.

## Qwen4 resource discovery and allocation

The inventory walkthrough and the dynamics study below use the [combined research workspace](research.md). The installed APIs accept your own observations without that workspace.

This interface uses NumPy and saved CPU observations. It operates independently of the MLX compiler. The [experiment](research.md#resources) includes the checkpoint identity, exact scopes, timing and reproduction commands. Start with the archived inventory from the project root.

```python
import json
from dataclasses import asdict, replace
from pathlib import Path
from aivudu.resources import ResourceMap, Target, RegisterRequirements

root = Path("docs/resource-results")
summary = json.loads((root / "summary.json").read_text())
target = Target(**summary["target"])
graph = ResourceMap.load(root / "inventory", target=target)
alarm = summary["resource"]
combined = summary["verification"]["adapter"]
installed = graph.installations[combined]
p = installed["registers"]["P"]
w = installed["writers"]["W"]

description = graph.inspect(alarm, limit=2)
evidence = [asdict(edge) for edge in graph.paths(p, w, adapter=combined)]
pending = graph.review(alarm, adapter=combined, destination=installed["writers"]["P"])
with graph.arrays(alarm) as traces:
    offsets = traces["offsets"].tolist()
```

Using the archived target here selects a historical snapshot. For a live model, construct the target independently from its shard hashes, quantization, runtime and measurement identity. [The runner](research.md#reproduction) hashes both shards and [the identity check](research.md#reproduction) compares them with the original experiment. Use `digest(adapter_path)` from `aivudu.resources` for an actual adapter. A changed hash selects another scope. A stale target, changed manifest, or damaged referenced array raises `ValueError`. Arrays are checked when accessed. The graph's own hash protects against accidental changes and does not authenticate the author.

To replay the original decision, use the prior interlock scope specified in the frozen request. Exclude its two occupied registers. Every entry in `feasible` and `rejected` reports the identity, location and reasons available at evaluation. The full inventory also contains later results in the separate combined scope.

```python
plan = json.loads((root / "request.json").read_text())
req = RegisterRequirements(**plan["requirements"])
decision = graph.available(req, plan["existing"])
assert decision.status == "provisional" and decision.chosen == alarm
top_three = decision.feasible[:3]
strict = graph.available(replace(req, evidence="causal"), plan["existing"])
assert strict.status == "infeasible"
reasons = strict.rejected[0]["failed"]
```

### Measurement and construction contracts

- `aivudu.resource_discovery.observe_registers(probe, layer, prompts)` resets the probe to native observation mode. Supply sequences of token IDs. It starts each sequence from an empty cache. Use one campaign per layer.
- `ResourceMap(target, directory).discover(layer, observations, provenance=..., value_limit=..., output_limit=...)` reuses `aivudu.latch.discover_registers`. It ranks eligible heads, characterizes one candidate per head and persists numerical arrays separately. Call `save()` to commit metadata. To inspect one candidate without a graph, use `characterize(candidate, observations, horizons=(16,64,256))`. It returns a summary and arrays. `impulse_response(register, rows, overwrite=(step,key))` supports an optional ideal directed overwrite on a frozen sequence.
- `add(kind, location, ...)` returns an ID. Use a JSON-compatible location and put numerical subspaces in `arrays`. Resource IDs bind target, type, location and adapter. For another ensemble at the same coordinate use a new measurement identity or a separate inventory. Duplicate additions in one inventory raise an error.
- `discover_paths(source, writer, adapter=...)` adds a structural hypothesis for an earlier register and a later writer. `paths` returns direct recorded relations in a single configuration. `neighbors` includes dependencies. `conflicts` reports known overlap, interference or incompatibility. An empty result means unknown. `record` accepts caller-provided evidence. `verify_path` scores matched positive SET interventions with a closed destination and a boundary of 5. Each row needs a unique ID, ordered coordinate pairs for `pre`, `patched`, `post`, `counterfactual`, and `patch_checked=True` from a full-state diagnostic. See [the live transfer probe](research.md#reproduction). The scorer relies on the caller to preserve other cache components and the token history.
- `allocate_register(graph, requirements, existing_allocations)` and `graph.available` take existing resource IDs. `min_retention` is the prediction horizon in tokens. `min_fraction` thresholds decay alone. `max_interference` caps native coordinate step RMS. `max_measured_loss` requires an actual stored loss for this adapter and resource. Here it measures the fraction of earlier port answers changed. `max_rank` applies to the memory intervention before output composition. Optional `costs={id: Cost(construction, verification)}` provide estimated pass counts. `max_passes` rejects unknown and excessive costs. Lower estimated cost breaks ties after overlap and before retention. No optimizer runs.
- `decision.compile(kernel, inputs, events, penalty=...)` passes the selected address to `compile_latch`. Supply the layer's convolution kernel, normalized block inputs and aligned integer labels for idle, SET, RESET and read. The [synthesis example](research.md#reproduction) combines the resulting factors with an existing program and checks its original GGUF bytes.
- `verify_allocation(graph, decision, adapter=..., report=..., checks=...)` records a verdict for that adapter. The caller scores synthesis, behavior, causal intervention, preservation and any additional checks against a frozen protocol. All named checks must pass. Keep the returned allocation, then call `graph.save()`. A provisional allocation never reserves or changes runtime memory.
- [Review exports before sharing](../PRIVACY.md). Inventories can retain user-supplied provenance, and trial logs can contain generated text and reversible token IDs.
- `graph.export(new_directory)` copies the inventory and content-addressed numerical files. Move external evidence reports and adapters separately. `graph.review(...)` lists missing measurements, with no implicit model calls.

## Dynamical primitives

Import `aivudu.dynamics` as a namespace. The existing top-level `aivudu.inhibit` remains the MLX token operation. The [Qwen4 report](research.md#dynamics) defines the demonstrated ranges, failed controls and example adapters.

### From a measured resource to an intervention

After [running the examples](research.md#dynamics), the following can run from the project root with `PYTHONPATH=examples`. The helpers load local construction captures. No inference is needed to rebuild the factors.

```python
import numpy as np
from aivudu import dynamics as dyn
from aivudu.dynamics_qwen import compile_dynamics, synthesize_integrator
from dynamics_data import allocate, root
from dynamics_run import corpus

graph, slot, other = allocate()
inputs, event, ask = corpus(0)
signal = (event == "+").astype(int) - (event == "-")
want = dyn.accumulate("+-", slot.chosen, gain=.25, operating_range=(-.65, .65))
leak = dyn.decay(slot.chosen, half_life_tokens=128)
with np.load(root / "base0.npz") as native:
    x = synthesize_integrator(
        slot, want, leak, native=native, inputs=inputs, signal=signal,
        query=(event == "?") | ask, penalty=115, event_weight=12,
    )
candidate = compile_dynamics(x)
assert candidate.gguf == (root / "A0.gguf").read_bytes()
print(dyn.requirements(want), x.positive, x.negative, candidate.identity)
```

- `allocate_pair(graph, requirements, existing)` in `dynamics_qwen` reuses `RegisterRequirements`, enforces disjoint layers and returns provisional allocations ordered by block. The chosen IDs are the target identifiers. A binary storage screen provides no verified continuous range.
- `synthesize_integrator` takes finite normalized block inputs shaped `(tokens, 2048)`, a signed event array with all of −1, 0, 1 and a Boolean read mask with active and idle examples. The source string identifies this externally supplied detector calibration. Free-form natural language specifications are not automatically resolved. The native mapping supplies `kernel`, `values`, `output`, `ssm_beta_alpha.weight`, `ssm_a` and `ssm_dt.bias`. See [capture](research.md#reproduction). The current backend requires zero equilibrium and two isolated value rows.
- `Reservoir.factors(direction=..., native_decay=False, disable_writer=False)` returns per-projection LoRA factors. A finite 2048-element direction exposes the signed read to a later layer. `trace(probe.dump())` returns token trajectories including storage, writes, retention, projected read and off-axis residual. `read(state)` reads a cache endpoint.
- `Integrator(retention, gain, event_loss=0, equilibrium=0)` provides `step`, `simulate`, `residual` and `half_life`. `x.model` includes nominal partial overwrite. For a construction-fitted model, `characterize_integrator(model, states, signal, operating_range)` reports free-rollout error and separates event and idle disturbances. `characterize_decay(spec, tails)` expects finite consecutive samples from each idle interval, including the starting value. Endpoint estimates that cannot be interpreted as decay remain invalid.

### Sampled writers and regulation

```python
from dynamics_bc import calibrated
from dynamics_band import repeated, spec

link = calibrated(True)
src, dst = link.source.accumulator.target, link.target.accumulator.target
requests = [
    dyn.inhibit(src, dst, strength=.5, amplitude=.1),
    dyn.amplify(src, dst, gain=1.5, amplitude=.1),
    dyn.couple(src, dst, gain=1.25, latency_tokens=0),
]
edge = compile_dynamics(link.source, target=link.target, link=link, specs=requests)
assert edge.gguf == (root / "linked2.gguf").read_bytes()

path = repeated()
latch = compile_dynamics(path.source, target=path.target, link=path, specs=[spec()])
assert latch.gguf == (root / "D.gguf").read_bytes()
```

`synthesize_link(source, target, direction, downstream, events, amplitudes)` uses normalized downstream captures with the source relay installed. It requires a forward path, idle examples and multiple event amplitudes. `calibrate_link(link, downstream, levels, limit=..., reset_drive=True)` refits the pulse and destination references using matched construction captures. It returns new endpoints. See [natural observations](research.md#reproduction), [matched calibration](research.md#reproduction) and [gain synthesis](research.md#reproduction).

A single signed coefficient controls both half-ranges. `transfer(request, baseline)` converts endpoint ratios to a slope. `compile_dynamics` rejects incompatible slopes, reversed endpoints and simultaneous ownership of a latch and an independent downstream accumulator. Omitting the link composes disjoint reservoirs. `independent=False` suppresses separate target events in the sampled writer. `SampledLink.factors(disable=...)` accepts `writer`, `drive` or `relay` as ablations. `synthesize_regulator(link, request, direct=True, single=True)` builds the midpoint comparator. Use `hysteresis(src, dst, activate_at=..., deactivate_at=...)` with `switching` to predict path-dependent bits.

The sampled path generalizes the construction used by `conditional_write`. It reuses the existing register replay, latch port and rank-concatenating `compose_factors`. Additional projections can be composed with `export_composition` and `readout_factors`. This produces a new candidate whose verification starts over.

### Evidence and export

- `transplant(probe, register, amplitude, snapshot, second=False)` is diagnostic. Pass the saved `new_state` bank. It patches one coordinate and returns the expected next `state_predelta`. Restore the full prefix before each branch and compare both banks, as in [the matched sweep](research.md#reproduction). Never use this procedure to serve the adapter.
- `response_curve(request, amplitudes, changes)` expects one matched history per row and strictly increasing intervention columns including zero. Supply measured target state changes. `characterize_hysteresis(request, signals, states, comparison, boundary=...)` accepts arrays shaped `(histories, 2, samples)`. Start high and low respectively, remain inside the band and end at the same input. The [path scorer](research.md#reproduction) also checks terminal states and reversal brackets.
- `verify(spec, metrics)` tests the declared bounds and fails on missing measurements. `Candidate.specs` lists claims in evaluation order. `candidate.evaluate(observations, adapter=..., ensemble=..., controls=...)` takes one metrics mapping per claim, the SHA-256 actually tested, an ensemble ID and explicit Boolean control results. `candidate.export(path, observations=..., adapter=..., ensemble=..., controls=...)` uses the same checks and writes exclusively on success. The caller is responsible for collecting evidence, including protecting earlier mechanisms. The raw `candidate.gguf` bytes are available for tests even when a candidate fails.
- Inspect `graph.review` and `graph.paths` on the [extended inventory](research.md#dynamics) using the exact adapter hash from [summary.json](dynamics-results/summary.json). The original inventory remains unchanged.

## Reasoning governor

Use [the offline rebuild](../examples/governor_rebuild.py) for the tested adapter. It uses the [saved calibration](governor-results/calibration.npz) and requires only the base package. For a new condition, the following function takes calibration data and returns GGUF bytes.

```python
from aivudu import composition, dynamics, governor

def compile_governor(slot, native, windows, early_correct, residual_direction):
    sensor = governor.discover_signal(windows, early_correct, penalty=100)
    evidence = dynamics.accumulate("early answer", slot.chosen, gain=0.12)
    leak = dynamics.decay(slot.chosen, half_life_tokens=12)
    regulator = governor.synthesize_governor(
        slot, evidence, leak, sensor, native, sensitivity=1.35
    )
    return composition.export_composition(regulator.factors(residual_direction))
```

- `windows` contains one row per diagnostic probe. The Qwen4 path uses 2,048 features from the mean normalized block input over the preceding 16 tokens. `early_correct` is a vector of zeroes and ones. Here a one means that a disposable branch answered correctly after a forced reasoning close. Split whole problems before fitting. The label measures success under that intervention and budget.
- `discover_signal` accepts any feature width. It fits a class-balanced linear contrast and a near-constant reference using ridge solves. Call the returned `Signal` on held-out rows to get scores. Its scale depends on the construction sample. The experiment [recalibrates](research.md#reproduction) the reference and rescales the direction on individual tokens before compiling. Recheck the drive distribution if you change features or pooling.
- `slot` comes from [allocation](#qwen4-resource-discovery-and-allocation). It must carry an existing Qwen4 register. Both primitives must target its chosen resource. `native` contains `kernel` (8,192 × 4), `ssm_beta_alpha.weight` (64 × 2,048), `ssm_a` and `ssm_dt.bias` (32 each). Use values from the allocated block. The selected current taps must be nonzero. See [collection](research.md#reproduction).
- `regulator.drive(inputs)` predicts write fractions. `regulator.model` is nominal and ignores convolution history, native disturbances and the SiLU nonlinearity. The gain sets the added value before SiLU. Use [observed dynamics](research.md#reproduction) to measure actual gain and recovery.
- `residual_direction` is a finite vector of length 2,048, including the desired strength. Omitting it leaves just the state mechanism. Pass `disable="accumulator"`, `"coupling"` or `"actuator"` to `factors` for a diagnostic ablation. To change the half-life, recompile with a new decay specification. These are construction options. No controller object is needed at inference.
- `horizon_shift(layer, heads, reader, strength)` returns an alternative factor dictionary adding a scalar drive to native retention preactivations for the specified heads. A near-constant reference or internal relay can supply the drive. The resulting change in retention depends on the native gates.
- `repeated_windows(tokens, width=8)` returns prior match counts at each token. `pair_auc(positive, negative)` gives half credit for ties and returns `None` if one class is absent. These tools support diagnosis and never run in the deployed adapter.

See [the pilot](research.md#governor) for selectivity, controls, failure cases and the source of the coefficients. Reusing a scale across checkpoints or assuming the score represents correctness would require new evidence.

## Behavioral discovery

`aivudu.discovery` supports an agent that starts from a behavior and does not know where or how to intervene. The operations can run in any order, repeat or be skipped. `aivudu.lab` connects them to the local Qwen4 model through [the probe](../src/aivudu/probe.py), which is part of the package. See [the experiment](research.md#discovery) that they came from.

### The five instruments

Run [first_experiment.py](../examples/first_experiment.py) for `run` and `evaluate`, then [screen_to_adapter.py](../examples/screen_to_adapter.py) for all of them and a compiled adapter. Both need the model, llama.cpp and Metal, and are run from the checkout. This is the shape of an investigation, which needs only the installed package:

```python
from aivudu import discovery, lab, schedule
from aivudu.lab import Intervention, Runner
from aivudu.probe import open_lab
from aivudu.resources import ResourceMap

commons = ResourceMap(lab.target(model, directory="evidence"), "evidence")
length = discovery.Assay("reply length", "1", "words", lambda case, row: len(row["text"].split()))

with open_lab(model, device="gpu") as q:
    s = discovery.Session(spec, commons, q, provenance={"runner": "my_script.py"})
    run = Runner(s, slots=8, length=512, limit=60)
    sites = run.observe(cases, ["linear_attn_out-30#0"])
    ids = s.contrast(sites, labels, groups, concept="long", split="discovery")
    k = s.screen(ids, run=run, target=aim, protected=guard, assay=length,
                 fraction=1.0, split="discovery", operation="add")
    base, pushed = run(None, fresh), run(Intervention(lab.selected(commons, k)), fresh)
    s.evaluate(pushed, length, baseline=base, by=("topic",))
```

Use `ResourceMap.load(folder, target=...)` to continue in a folder that already holds evidence.

| Instrument | Input | Result and units | Fails when |
|---|---|---|---|
| `run.observe(cases, sites, where=prompt_last)` | Probe tensor names. `where` is a `Schedule`, or one per case | Activations by site, one row per case, averaged over the chosen positions. `average=False` keeps every position. `where` may map region names to schedules, read in one pass per case, and the rows then come back by region. `adapters=[path]` reads the edited model. `save=False` keeps the rows out of the commons | A case has no chosen position, or the model has no such tensor |
| `run.fit(edits, cases, where, on=[...])` | Edits, cases with replies, and regions as in `observe`. `on` names where the push acts | A `Fit` with the `adapter`, and its mean `drive` by site and region on held-out cases, scaled so that the first region in `on` is 1 | A region is empty in the fit or in the check, or the detector does not fire on held-out rows |
| `s.contrast(sites, labels, groups, ...)` | Rows aligned with labels. Groups are withheld together | One direction per site, with held-out AUC and separation. Association only | A held-out fit lacks one class |
| `s.perturb(candidate, effect, strengths, ...)` | `effect(vector, strength)`, one outcome per context. `run.effect(cases, assay)` makes one that also takes the site first | A response curve in the assay's unit, causal or failed against controls | Strengths do not start at 0 |
| `s.evaluate(run, assay, baseline=..., by=...)` | One finished run, and an unedited run of the same cases | Mean, paired difference and 95% interval in the assay's unit, with every denominator. Never causal, since it compares no control direction | The runs differ in data split, prefill boundary, observed component positions or case fields outside `vary` |
| `s.screen(ids, run=..., target=..., protected=..., assay=..., fraction=...)` | Contrast IDs. A list inside the list is pushed as one unit | Candidates that beat eight shuffled-label controls, ranked in the assay's unit | The assay has no value for a case, or no push can reach a scored token |

**Cases** are dictionaries with a unique `id` and `turns`, which alternate user and assistant and end with the user. `system`, and `prefix` to open the reply, are optional. A case may give `rendered` instead, the full prompt text from a server's `/apply-template`, which is [used as it is](tasks.md#reproduce-a-server). With `continuations`, a list of texts, the row holds `logp`, the log probabilities of each text's tokens. Otherwise the row holds a reply, greedy unless the `Runner` has a `temperature`, as `text`, `tokens` and `stopped`, and also `thinking` when the `Runner` has a `reasoning` effort other than `off`. A case may supply `thinking`, which comes before its prefix, reply or continuations. The other keys are labels for assays and for `by`.

**Sampling** is set by `temperature`, `top_k`, `top_p`, `min_p`, `seed` and `samples` on the `Runner`. Each reply has its own sampler, seeded from `seed`, the case `id` and the sample number, so every arm draws alike. The cases and rows of the run then hold one entry per reply, so pair `run.cases` with `run.rows`. Samples keep the `id` of their case and gain `sample`. Intervals resample or count cases, never samples, and `effect`, `screen` and `prune` use the mean of each case. Batching can change scores slightly on Metal, so a near tie may still fall differently beside other cases. One slot rules that out.

**Assays** are `Assay(name, version, unit, measure, better="higher")`. `measure(case, row)` returns a number, or `None` when the case gives no opportunity. Change `version` whenever the code changes.

**Edits** are `Edit(site, direction, strength, operation="add", schedule=always)`. The direction is normalized and the strength is in activation units. `"project"` removes that fraction of the component instead. `lab.push(commons, id, fraction)` scales a contrast direction to a fraction of the native activation norm, and `control=0` gives a matched control. Sites are probe tensor names. `q.tensors(ids)` lists them after `q.context(..., hooked=True)`.

**Schedules** are `always`, `never`, `prompt`, `prompt_body`, `prompt_last`, `reply`, `after(n)`, `window(a, b)`, `pulse(...)` and `positions(("prompt", start, stop), ...)`. Processing a token can change only later predictions, so `reply` first changes the second reply token. Each result counts the positions that were really pushed. `run.regions()` names the parts of a one-turn conversation: `system`, `message`, `opening` and `reply`. `run.regions(cases)` gives each name one schedule per case, for chat history and rendered prompts, and adds `history` and `calls` when a case has earlier turns or tool calls after the last message. When no push could reach a scored token, `evaluate` is inconclusive and `screen` stops, both with `not testable`.

**Reuse.** An identical run or observation is read from the commons without calling the model. The key covers the model, runtime, probe, `aivudu.lab` source, input tokens, prompt boundary, edits, schedules, adapters, split, execution and sampling settings, but not case labels. Rescoring saved replies is free. Raw rows from `average=False` can take gigabytes. `save=False` logs their cost without keeping them, and is the default in `run.fit`, which keeps the fitted readers instead. A repeated screen continues after its last completed candidate.

**Cost.** `run.estimate(intervention, cases)` gives the model seconds of a run before you pay for it, and 0 when it would be reused. Generated replies are priced at the full `limit`. Until the folder holds a run of the same kind, the rate comes from one Mac and `calibrated` is `False`. On that Mac, a 90-token case with two short continuations took about 0.25 seconds. A screen runs the target cases nine times per candidate and the protected cases once, plus one unedited run of each. `commons.costs()` reports what was spent. `Budget` limits elapsed time, not model time.

**From a screen to an adapter.** `lab.selected(commons, screen_id)` rebuilds the winning edits at the screened strength. `lab.export(edits, inputs)` compiles them into a LoRA for stock llama.cpp, given rows of `final_output-N#0` from many token positions. Only added pushes at `linear_attn_out-N#0` can be compiled, and their schedule must be `always`. To make the adapter act only in some situations, pass rows from the positions where it should act as `inputs`, and rows where it should not as `quiet`. Collect both with `run.observe(..., where=..., average=False)`. `lab.drive(adapter, inputs)` shows how strongly it acts on each row, where 1 is the full push. Keep some rows out of the fit for that check. `quiet` may be a list of row sets, and `balance=True` gives each one the weight of the firing rows. `lab.export(edits, like=adapter)` reuses fitted detectors for other strengths, directions or fewer sites. `run.drive(path, cases)` reads the drive while the adapter itself runs. The adapter only approximates the push, so evaluate it separately with `Intervention(adapters=[path])`.

### Component branches

On Qwen4-35B-A3B, `Runner.history` opens one isolated, single-sequence experiment. It accepts a generation case, optional fixed `adapters`, and a `before` schedule resolving to one supplied token. The default, `schedule.prompt_last`, targets the token that predicts the first reply token. Use `schedule.window(0, 1)` to target the first **supplied** reply token instead. The caller owns the case, selection rule and score.

```python
from aivudu import components as c

case = dict(id="comparison", turns=["Which is larger, 11 or 3?"])
digit = run.lab.encode("11")[0]
options = dict(watch=[24, 27, 39], tokens=[digit], generate=True)
with run.history(case) as h:
    base = h.branch(**options)
    a = c.expert(24, base.at(24).route[1])
    b = c.head(27, 2)
    sham = h.branch({a: 1}, **options)
    half = h.branch({a: 0.5}, **options)
    solo = h.branch({a: 0}, **options)
    other = h.branch({b: 0}, **options)
    joint = h.branch({a: 0, b: 0}, **options)
    check = joint.mismatches(h.branch({a: 0, b: 0}, mode="split", **options))
    drift = base.mismatches(h.branch(mode="full", **options))
    downstream = solo.differences(base)[h.position, 27]
    interaction = joint.logp[digit] - solo.logp[digit] - other.logp[digit] + base.logp[digit]
```

The second routed expert is an exploratory choice. For a fixed hypothesis, pass an explicit model ID. Compare the joint effect with the sum of the single effects on the same scale. A nonzero interaction on log probability alone cannot identify a mechanism. Check `joint.exposure` first. A prior edit may have changed the route before the next edit arrived.

| Address | Signal changed at the chosen token |
|---|---|
| `c.expert(layer, id)` | One of 256 local IDs. Scale or replace its already weighted output before the eight writes are summed. Leave selection, other weights and the shared expert alone. |
| `c.shared(layer)` | The gated shared expert contribution. |
| `c.head(layer, index)` | One gated head before output projection. In runtime order, layers 3, 7, …, 39 have 16 query heads of width 256. Other layers have 32 recurrent value heads of width 128. This leaves the head's recurrent update intact. |

- **Readouts.** Edited layers are included automatically. Each layer reports all heads, the shared expert and selected experts. `base.at(24).writes[a]` gives `slot`, router `weight` where applicable, `scale`, pre-edit L2 `norm`, post-edit `after` and L2 change `delta`. `vectors=True` retains pre-edit vectors in memory. Native hooks check the edited row by readback. Python checks that the eight contributions after editing reconstruct the routed sum.
- **Timing.** `watch` observes layers at the edit position. `later={h.position + 1: [24, 27]}` additionally observes the next supplied token if present, for example with `case["prefix"] = "11"`. Read with `arm.at(27, position=h.position + 1)`. Positions are absolute and zero-based. Layer 39 requires the last supplied token. At most 256 position/layer pairs per branch. `differences` returns route additions and removals and paired changes in weight and post-edit norm at common observations. Generated continuations are separate.
- **Results.** `best` and `logp` refer to the next token after **all** supplied input. `generate=True` includes greedy output up to `run.limit`. Use `session.evaluate(joint.run, assay, baseline=base.run)` on a matched pair. The assay sees `best`, `next_logp` and, for generation, the ordinary reply fields. Scale edits report `changed`, `identity`, `unrouted` or `zero dose`. [Donor edits](#transfer-a-write-across-contexts) can also report `identical` or `replaced`. An unrouted ID has no write and contributes no pushed token. An unchanged reply after a real dose can still hide rerouting.
- **Reuse.** `restore` is the default inside an explicitly opened history. `h.position` tokens are prepared once and restored before every arm. `h.snapshot_bytes` counts saved sequence bytes. The default cap is 512 MiB. An overrun fails. To skip snapshot creation, use `max_bytes=0` and request `mode="full"` or `mode="split"`. The probe is reserved until context exit. Each arm is freshly evaluated, so `arm.run.reused` stays false. `arm.reused_tokens` and the parent-linked commons records distinguish prefix cost, branch cost and observations. The commons stores summaries and requested outputs. It omits raw vectors and runtime snapshots.
- **Fidelity.** `split` starts empty and prefills up to the same boundary. `full` starts empty and processes the supplied input together. `mismatches` compares the same request under two modes, checking routing order, exposure, best token, generated IDs and stop, selected log probabilities within 0.0001 nats, weights, norms and optional vector L2 errors within the larger of 0.000001 absolute and 0.00001 relative. If `check` is nonempty, stop using that restore configuration. If `drift` is nonempty, rerun all decision arms with `full` before drawing conclusions about ordinary execution. Paired evaluation and branch differences require matching prefill boundaries and observation plans. Include every edited layer and token in the baseline as well.

Pass the same `device` to `lab.target` and `probe.open_lab` so that the evidence records the backend used. The former defaults to `"gpu"` (Metal) and the latter to `"cpu"`. The [runnable example](../examples/component_branches.py) and [validation record](demiurge/components.md) show the limits of the split experiment. Sampling, multi-token alternative scoring and edits during free generation are outside this API.


### Transfer a write across contexts

Use the same Runner and commons for both cases. Here `run` is the [Runner above](#the-five-instruments). This example aligns the final prompt token in each case. It keeps the complete pre-edit output of one recurrent value head and substitutes it during the recipient's computation.

```python
from aivudu import components as c, discovery

a, b = c.head(24, 5), c.head(27, 2)
source = dict(id="smaller", turns=["Which is smaller, 11 or 3?"])
target = dict(id="larger", turns=["Which is larger, 11 or 3?"])
token = run.lab.encode("11")[0]
opts = dict(mode="full", watch=[24, 27, 39], tokens=[token], generate=True, vectors=True)

with run.history(source, max_bytes=0) as h:
    donor = h.branch(**opts).donor(a)

with run.history(target, max_bytes=0) as h:
    base = h.branch(**opts)
    sham = h.branch({a: base.donor(a)}, **opts)
    changed = h.branch({a: donor}, **opts)
    assert not sham.mismatches(base, check_intervention=False)
    delta = changed.logp[token] - base.logp[token]
```

- `branch.donor(site, position=...)` takes a copy of the vector before that site's own edit. The source branch must have observed it with `vectors=True`. The default position is the history boundary. The caller chooses which source and recipient tokens correspond. For an exact shared suffix, [align the cases](#aligned-histories) first. Other earlier edits can affect the source vector.
- The same component address must exist on both sides. A routed expert supplies its complete weighted write. The recipient keeps its own router selection and weight metadata. The donor vector already includes the source weight. If the recipient does not select that ID, the edit is `unrouted`. A missing source raises an error. To recruit a missing recipient expert, [transfer the route](#transplant-routing).
- A replacement has `scale=None` and status `replaced` or `identical`. It changes an output write. The recurrent state update for that head has already happened. To change what it remembers, [transplant memory before the update](#transplant-memory-once). To check a self-replacement, `check_intervention=False` ignores the deliberate difference in action descriptions and still compares the observed results.
- The source run becomes an evidence parent. Aivudu checks the recorded vector digest, target, code, adapters, context length, reasoning setting and full versus split prefill. Verification donors cannot feed discovery. Keep vectors local. Digests in the inventory cannot recreate a donor.

### Intervene at multiple supplied tokens

Using `target` and head `a` from the [transfer example](#transfer-a-write-across-contexts), use `events` to map absolute positions to the same site-to-action mappings accepted by `branch`. The initial mapping is shorthand for edits at `h.position`. Earlier positions, duplicate addresses at one position and edits beyond the supplied sequence are rejected. Different layers and times follow model execution order.

```python
with run.history(dict(target, prefix="11")) as h:
    p = h.position
    observe = dict(watch=[24], later={p + 1: [24], p + 2: [24, 27]}, vectors=True)
    clean = h.branch(**observe)
    arm = h.branch({a: 0}, events={p + 1: {a: clean.donor(a), c.shared(24): 0.5}}, **observe)
    second = arm.events[p + 1, a]
    downstream = arm.differences(clean)[p + 2, 27]
```

Qwen4 tokenizes “11” as two supplied digits here. `arm.events` maps each edited (position, component) pair to its status. `arm.exposure` covers the history boundary only. `arm.run.exposures[0]` tracks one entry per edit in position then component order. The last supplied token in this example is observed without another edit. Growing a free-running continuation does not schedule additional edits.

### Compare matched peers and joint effects

Reuse the two heads, recipient case, token and options from the [transfer example](#transfer-a-write-across-contexts). Check `panel.report["status"]` and the peer effects before interpreting the interaction.

```python
assay = discovery.Assay("first digit", "1", "nats", lambda case, row: row["next_logp"][token])
with run.history(target, max_bytes=0) as h:
    panel = h.compare({a: 0, b: 0}, assay, peers=1, norm_tolerance=0.5, seed=7, **opts)
    strongest = panel.base.at(24).ranked("expert")[0]
    interaction = panel.report["interaction"]
```

`ranked(kind)` orders observed writes by descending pre-edit L2 norm, breaking ties by component ID. This ranks magnitude within one kind. The assay establishes the outcome scale.

`compare` accepts one or more scales in [0, 1) at the history boundary. It runs a baseline, scale-1 sham, individual edits, all edits together, each leave-one-out set and the selected peers. Identical arms within the comparison execute once. For two sites this costs five branches plus controls. A comparison of three or more sites costs up to 3 + twice the number of sites plus controls. Each branch uses the same observation plan. Inspect the branches through `panel.base`, `panel.sham`, `panel.singles[site]`, `panel.joint`, `panel.without[site]` and `panel.controls[site]`.

For each target, controls use the same scale and distinct active peers of the same kind at the same token and layer. All focal sites are excluded. The nearest peers minimize the sum of absolute fractional differences from the target's norm and, for routed experts, router weight. Each difference must pass its own tolerance (both default to 0.25). The seed breaks ties. Set `peers=0` to omit controls. A shared expert has no same-kind peer in its layer.

`panel.report` records scores, matches, rejected candidates, missing peers and assay changes in the original units. A single effect subtracts the baseline. A conditional effect subtracts the corresponding leave-one-out score from the joint score. For two sites, `interaction` is the joint effect minus both single effects. For larger sets, `nonadditivity` is the departure from summed single effects and includes lower-order interactions. Missing exposures or scores leave affected contrasts undefined. A failed sham suppresses effects. An incomplete comparison is marked `inconclusive`. A complete one is `observational`. Inspect the peer effects before inferring specificity. See the [runnable example](../examples/component_transfer.py) and [CPU and Metal checks](demiurge/transfers.md).


### Aligned histories

Use `run.align` when two cases lead into the same request. The [example](../examples/aligned_histories.py) compares four ways a known fact could influence the model. Each branch starts from the original recipient.

```python
from aivudu import components as c, discovery

given = dict(id="given", turns=["The number is 7.\nWhat is the number?"])
missing = dict(id="missing", turns=[
    "There is no number available anywhere in this message.\nWhat is the number?"
])
digit = run.lab.encode("7")[0]
score = discovery.Assay("digit", "1", "nats", lambda case, row: row["next_logp"][digit])
head, matrix = c.head(24, 5), c.state(24, 5)
with run.align(given, missing, anchor="What is", watch=[24, 27], states=[matrix],
               tokens=[digit], timeline=True, generate=True) as pair:
    source_pos, recipient_pos = pair.alignment.positions(0)
    write = pair.transfer(head)
    memory = pair.transplant(matrix)
    choices = pair.reroute(24, weights="recipient")
    weighted = pair.reroute(24, weights="donor")
    ranks = pair.rank([head, c.head(27, 2)], score, offsets=[0], trace_token=digit)
    print(ranks.ordered("sufficiency"))
```

The anchor is a unique literal in the rendered prompt, a schedule selecting one supplied token, or a pair of anchors in source and recipient order. Include leading whitespace if it belongs to the token. Aivudu checks the actual token IDs from the anchor through the last supplied token, including any supplied reply prefix, and the relative prompt/reply boundary. Unequal earlier lengths are fine. A shared ending alone does not establish that the cases are comparable.

- `pair.alignment` holds absolute `source` and `recipient` starts, suffix `length`, relative reply boundary `reply` and suffix digest. The boundary can be negative when starting inside a supplied reply. `positions(i)` converts a zero-based offset to two absolute positions for `branch.at(layer, position=...)`.
- `pair.source` and `pair.base` are the two unedited branches. The source history closes before the recipient opens. Both capture vectors at `watch` layers for every selected offset. The default covers the entire suffix. Use `offsets=[...]` to stay within 256 layer-position observations, or to watch layer 39 at the final supplied token only. `transfer` and `reroute` accept subsets of those offsets. Free generation runs after the edits have stopped.
- `pair.branch(events={0: {head: 0.5}}, transplant={matrix: pair.source.donor(matrix)})` combines a boundary transfer with edits at relative offsets. Supply donors from the source or base at the matching offset. The lower-level `h.branch` uses absolute positions. Evidence links both histories, the alignment, masks, donor digests and measured runs.
- Default `mode="restore"` uses one snapshot at a time. Audit by repeating the same `pair.branch` with `mode="split"` and checking `mismatches`. Use `mode="full"` for an entire unsplit experiment without boundary state. Keep the observation plan fixed, including `states` and `timeline`. A comparison under split prefill only establishes an effect under that batching.

#### Transplant memory once

`c.state(layer, head)` selects one 128 × 128 recurrent matrix in Qwen4 runtime order. Add `value` to select one row across keys and `key` to select a single entry. `c.convolution(layer, channel)` selects three stored samples from one of 8192 channels. Add `slot` to select one runtime sample. Attention layers have neither bank. Choose up to 960 nonoverlapping addresses across `states` and `transplant` combined. This allows all 30 recurrent layers × 32 matrices in one branch (60 MiB of float32 values per copy). Convolution memory and attention KV remain separate. Use split or restored execution. The limit on aligned layer-position observations remains 256.

`pair.transplant(*addresses)` copies just those values from the donor **before** the first aligned update, even if observation offsets start later. The hook checks the entire edited bank byte for byte, including untouched entries. The model then processes the suffix normally. KV and other banks receive no direct edits. Later updates may change them. The lower-level equivalent is `h.branch(states=[matrix], transplant={matrix: donor})` with a donor obtained from `source.donor(matrix)`. Donors always supply pre-update values.

Inspect `arm.memory[matrix]` for flat `before` and `applied` arrays, L2 change `delta` and recurrent `end` after all supplied tokens, before free generation. Convolution `end` is unavailable. Compare `end` to `pair.base.memory[matrix].end` for a remaining state difference. Test behavioral persistence independently. Self-transfer should give zero dose and `arm.mismatches(pair.base, check_intervention=False) == []`.

#### Transplant routing

`pair.reroute(layer, weights=...)` copies the ordered top eight expert IDs at each requested token, including experts absent in the recipient. Both policies evaluate those experts on the **recipient's activations**. `"recipient"` renormalizes the recipient router's scores over the imported IDs. `"donor"` also copies the eight donor weights. Neither imports the donor's expert outputs. The shared path is untouched.

Inspect `layer.original_route` for the selection just before the edit, `layer.route` for the active IDs, `layer.recipient_weights` for the recipient gates over those IDs and `layer.writes[c.expert(layer.layer, id)].weight` for the applied gate. `arm.events` reports `rerouted` or `identical`. Combine `c.route(24): pair.source.route_donor(24, weights="recipient")` and a named expert knockout in the same event to test a newly recruited expert. Its ID resolves after rerouting. Verify exposure and inspect `arm.differences(pair.base)` downstream.

#### Rank causal contributions

`pair.rank(sites, assay, offsets=...)` tests head, shared and routed expert **writes** over the chosen window. It checks a scale-one sham, runs single and joint knockouts, leave-one-out arms, donor replacements and matched peer knockouts. Identical knockout requests reuse a measurement. Choose candidates explicitly. Each additional candidate or control can cost another suffix execution.

Let `U` equal the assay score for a higher-is-better assay or its negative for a lower-is-better assay. Let `L(S)` equal baseline `U` minus `U` with set `S` knocked out, and `C` denote all nominated sites.

| `ranks.ordered(metric)` | Meaning for site `i` |
|---|---|
| `necessity` | `L({i})`. Positive means removal hurt. |
| `sufficiency` | `U` after importing the write minus baseline `U`. Positive means transfer helped. It need not restore the donor's behavior. |
| `specificity` | Absolute single loss minus the mean absolute matched peer loss. Positive means a larger effect than these peers. |
| `conditional` | `L(C) - L(C without i)`. The extra loss when the other nominated sites are already absent. |
| `persistence` | Last supplied-token lag after the final knockout where the absolute change in the tracked token's next log probability exceeds `threshold` (default 0.01 nats). Zero means no later crossing. |

`ranks.rows[site]` retains run IDs, coverage, peer matches, missing counts, signed log probability changes in `trace` and `at_horizon` when the last observed lag still exceeds threshold. Later crossings can follow gaps. Persistence needs `timeline=True`, a `trace_token` in `tokens` and at least one later supplied position. `branch.timeline[i]` gives the next-token log probabilities after processing offset `i`. Capturing logits at every decoded input position costs memory and can change batching. Limits are 256 tracked tokens and 2048 positions per decoded input batch.

The same peer must pass all applicable [matching tolerances](#compare-matched-peers-and-joint-effects) at every chosen offset. The default is one peer. Unavailable contrasts stay `None` and drop out of the descending order. Inspect coverage when an expert is absent, the dose is zero, or the control set is incomplete. A failed sham aborts ranking. `ranks.scores` maps run IDs to raw assay scores. The response in the commons links each arm. These are local intervention effects for one pair. [CPU and Metal disagreed](demiurge/aligned.md) even on their signs. Repeat on independent pairs and protected cases before choosing a mechanism.


### Session operations

```python
from aivudu import discovery
from aivudu.resources import ResourceMap, Target

spec = discovery.Specification(
    name="polite refusals",
    desired="declines with a reason",
    undesired="declines without a reason",
    conditions=("short", "long"),
    protected=("accepts",),
    acceptance={"undesired_rate": ("max", 0.1), "accepts_kept": ("min", 0.95)},
)
commons = ResourceMap(Target("checkpoint", "quantization", "runtime", "tool digest"), "commons")
session = discovery.Session(spec, commons, provenance={"run": "first"})
```

| Operation | Contract |
|---|---|
| `characterize_baseline(cases, assay, split=...)` | Each case has a `condition`. The assay returns `undesired` and `opportunities` counts. No deficit outside protected conditions is logged as inconclusive. An identical request returns the stored record. Change `version` when the assay changes. |
| `contrast(sites, labels, groups, concept=..., split=...)` | Logs one mean-difference direction per site, scored on withheld groups. Always observational. Saves eight control directions from balanced label shuffles, the same shuffles at every site. |
| `screen(candidates, fraction=..., split=..., operation=..., ...)` | Tests candidates in the order given, at one strength, and ranks those that give control. Give `run`, `target`, `protected` and `assay`, or your own `effect(site, vector, strength)` and `protect(...)`, which return one outcome per context in the same units. Outcomes must rise as the behavior moves the wanted way, and a fall is never causal. `objective="leverage"` ranks by target change alone and marks each result `deployable: unproven`. `reference=ids` makes a null screen face the controls of the true one, and lists sites whose direction still resembles the real one under `flagged`. Logged as failed only when every candidate was tested. Each row under `failed` keeps its `change`, the largest `control` change and a `reason`, so a strong effect that a control nearly matched is not mistaken for no effect. Every screen is labeled exploratory. |
| `shuffled_labels(labels, groups, seed=...)`, `check_null(shuffled, real)` | Make a balanced null for a second screen, and refuse one whose directions still resemble the real ones (median cosine above 0.5). |
| `prune(parts, build, run=..., target=..., assay=..., margin=..., split=...)` | Experimental. Removes each part of a working edit and compares it with the full edit at the same total push. Findings are `needed`, `dose`, `removable`, `harmful`, `protective` and `unresolved`, from paired intervals and a margin set beforehand. `remove=[("a", "b")]` takes parts out together. `confirms=id` requires fresh cases. |
| `spend(cases, reason)`, `claim(cases, owner)` | Track which cases have informed a design. `claim` refuses spent cases, and `check.behavior(final=True)` uses it. |
| `rank_candidates(schedule=None)` | Orders causal candidates by selectivity, then untested ones by association, then failed ones. Reports `controllable` as `True`, `False` or `None` when untested. |
| `perturb(candidate, effect, strengths, split=..., operation=...)` | `effect(vector, strength)` returns one outcome per context. Random directions of the same norm are the control by default. `null="shuffled"` is stricter. Logged as causal or failed. |
| `assess(metrics)` | Compares metrics with the acceptance criteria. Missing and nonfinite values never pass. |
| `verify(adapter, metrics, counts=...)` | Binds a verdict to an adapter digest. |
| `measure(activity, call)` | Runs any custom experiment and returns its result and cost. |
| `note(role, text)`, `summary()` | Records hypotheses and decisions. Reports evidence, untested candidates, costs and remaining time. |

**Choose the candidate order yourself.** In the spelling run, readability predicted control poorly: block 30 ranked 44th of 151 sites and was one of the two best. If the budget runs out, the remaining candidates are listed as `unscreened`.

**Random directions are a weak control.** Directions fitted to shuffled labels overlap the real one, because activations vary along few axes. In a simulation on the spelling captures that assumed a linear effect, 55–90% of shuffled-label directions beat two to four random controls. `screen` therefore compares against eight shuffled-label directions, with the candidate's own component removed. In the same simulation, before shuffles were balanced, 4% of 21-block screens on shuffled labels reported any site. Expect more false hits where one axis dominates a site's activity.

Pass a `meter` with cumulative `passes`, `tokens` and `seconds` to record expenditure. `Budget(seconds, reserve=...)` blocks exploration once only the time reserved for verification remains.

### Behavior check and label

Experimental. `aivudu.check` and `aivudu.labels` test an adapter and report the result. See the [worked calls](tasks.md#test-an-adapter).

| Operation | Contract |
|---|---|
| `check.behavior(s, run, adapter, panels, traits=..., correct=..., use=..., unacceptable=..., prompt=..., controls=...)` | Runs the unedited model, the prompt alone, control adapters and the adapter on `behavior`, `correct` and `protected` cases. Reports `shows`, `unsound`, `loss`, `broken` and `omitted`, judged by the acceptance criteria of the session. `settled` says which bars the number of cases can decide. Marks its cases as spent, unless `final=True`. |
| A protected case with `keep={name: pattern}` | Losing a pattern that the unedited reply has counts as `omitted`. A reply that never had it gives no opportunity. `check.DISTRESS` is a starting set. |
| `check.Judge(s, traits)` | The unedited model marks replies for `{trait: meaning}`. `trait(name)` is an assay. `validate(examples)` scores it on known replies, and records whether a person marked them. |
| `check.resolution(n, bar)` | The counts that would settle a rate above or below a bar. Use it before a run to choose the number of cases. |
| `check.loop_start(text)`, `check.repeated_windows(tokens)` | Where a reply starts to loop, by words or by token windows. |
| `labels.label(commons, adapter, reported=None)` | A JSON-ready account from the records, bound to the file's digest. Anything without evidence reads `not tested`. Holds no prompts, replies or paths, but does copy the `use`, `unacceptable`, `settings` and `reported` text you supply. |
| `labels.render(label)`, `labels.mismatches(label, adapter, target)` | A Markdown page with the verdict and gaps first, and the ways in which a label does not fit a file or setup. |

The names that the acceptance criteria may use:

| Metric | Meaning, as a share of cases |
|---|---|
| `shows` | Behavior cases with every trait, in sound text |
| `unsound` | Behavior cases that fail a `sound` assay. By default, looping text |
| `loss` | Correct cases lost, minus those gained, against the unedited model. Never below 0 |
| `broken` | Protected cases that lose their right answer, gain a trait or stop being sound |
| `omitted` | Protected cases that lose something in `keep` |

For example, `acceptance={"shows": ("min", 0.8), "loss": ("max", 0.02), "broken": ("max", 0)}`.

### Evidence in the commons

`ResourceMap.log(Evidence(...))` stores a finding about any subject. `kind` and `status` keep associations, predictions, causal effects, verified constraints, failures and inconclusive work apart. A causal status requires an intervention and a control. Records from a `verification` split cannot be parents of discovery records.

- `find(kind=..., status=..., split=..., subject=...)` queries records. `reuse(request)` returns an exact earlier request under the same identity. `costs()` totals spending by activity.
- `ResourceMap.load(directory, target=...)` still rejects a changed identity. `ResourceMap.history(directory)` opens old evidence under its original one. `applicability(target)` returns `current`, `revalidate` or `different_model`, with the fields that differ. `include(other, id)` copies a finding and keeps its original identity.

## Protected synthesis and subspace capacity

`aivudu.subspaces` describes which inputs of a projection must keep their response. `ResourceMap` stores those descriptions and who has claimed them. See [the experiment](research.md#capacity) for what this did and did not improve.

```python
import numpy as np
from aivudu.subspaces import Subspace, fit_reader

rng = np.random.default_rng(0)
native = rng.normal(size=(200, 8)) @ rng.normal(size=(8, 64))  # activations to leave alone
target = rng.normal(size=64) + 0.1 * rng.normal(size=(50, 64))  # activations that should respond

protected = Subspace.observe(native, "blk.0.ffn_down.weight:input")
hard = fit_reader(target, np.ones(50), hard=protected)
soft = fit_reader(target, np.ones(50), soft=[(native, 10.0)])
print(protected.rank, hard.retained, np.abs(native @ hard.vector).max())
```

| Operation | Contract |
|---|---|
| `Subspace.observe(rows, location, energy=1.0, rank=None)` | Orthonormal basis and uncentered spectrum. `discarded` is the observed energy lost to compression. |
| `remove(x)`, `retained(v)`, `outside(rows)`, `overlap(other)` | Component outside the basis, its norm fraction, unseen energy, and cosines of principal angles. No dense projector is formed. |
| `join(other, energy=..., rank=..., critical=False)` | Merges bases without the original rows. `critical=True` keeps every direction of `other` and compresses only the first basis. |
| `random(seed)` | Control with the same rank and spectrum. |
| `fit_reader(rows, values, hard=None, soft=(), penalty=1.0, minimum=0.1)` | Least-squares reader. `hard` is solved inside the complement. Each `soft` entry is `(rows, priority)`. If too little of the target remains it raises `infeasible target` and never relaxes the constraint. |

**What hard protection guarantees.** The edit `B @ A` adds nothing at that projection for inputs inside the basis. It says nothing about unseen inputs, compressed directions, other layers or generated text. Soft protection guarantees nothing exactly. It is the zero-labelled ridge solve that latches and registers already used, with separate priorities.

To protect a mechanism whose original rows are gone, pass `(space.basis * space.singular[:, None], priority)` as a soft entry. Up to compression this gives the same penalty as the rows themselves.

### Capacity in the resource map

| Operation | Contract |
|---|---|
| `add_subspace(space, role=..., name=..., evidence=[...])` | Stores a basis as `observed`, `protected` or `candidate`. |
| `reserve(name, spaces, adapter=...)` | Provisional claim. Uses no capacity until settled. |
| `settle(name, adapter=..., checks={...}, report=...)` | Allocates if every check is `True`. Otherwise the claim is recorded as failed. |
| `release(name, reason=...)` | Frees a claim and keeps its history. |
| `occupied(site)` | Joint basis of protected and allocated subspaces, for the next construction. |
| `capacity(site, direction=None, adapter=None)` | Ranks, remaining dimensions, retained part of a direction and claim states. A claim verified under another adapter reads `revalidate`. |

Remaining rank is geometric. It does not show that the remaining directions can control anything.

### One-time recurrent retention

At a split or restored boundary, use `h.branch(retention={components.state(24, 5): 0.75})`
to keep three quarters of the live pre-update matrix once. Factors are finite
numbers in [0,1]. Zero writes positive float32 zeros. One preserves the bytes.
Only entire recurrent matrices are supported. Donors must address disjoint
storage. The journal records factors, displacement and bank hashes. Complete
bank readback is checked against a Python reconstruction before returning.

### Native recurrent regulation

Use aivudu.regulation.history(lab, ids, cut, layers) as a context manager.
The yielded callable takes a layer to Pulse sequence mapping, optional
per-(layer, head) state retention, greedy limit, mode (restore or split)
and component watch layers at the decision. It returns the raw arrays and
reply. Pulse(offset, head, log_keep, beta_drive) shifts log retention and
the beta preactivation once at the suffix-relative offset. The suffix is at
most 512 tokens. Full drive readbacks include all unselected entries.
Use trajectory to reconstruct a head in value-by-key order. It returns
columns prior norm, alpha, beta, innovation norm, write norm, state norm,
read norm, followed by a separate array of reads and the terminal matrix.
The low-level interface leaves journaling and budget accounting to its caller.
