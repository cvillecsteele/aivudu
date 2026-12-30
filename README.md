# Aivudu

*A Python toolkit for engineering cognitive ecologies inside pretrained models.*

Aivudu helps an AI agent discover how to change a pretrained model’s behavior through its weights. Given a behavioral goal, the agent designs experiments and interprets the results. Aivudu provides tools to observe the model, test interventions, build low-rank adapters (LoRAs) and save evidence for the next investigation.

The Qwen4 memory examples build reversible adapters without gradient training. Once built, they run locally in stock llama.cpp. The base checkpoint stays unchanged, and the investigating agent has no role at inference time.

[Quickstart](#quickstart) · [Investigate a behavior](#investigate-a-behavior) · [Run an adapter](docs/running.md) · [Evidence and limits](#current-state) · [Examples](examples/README.md) · [Find a tool](docs/tasks.md) · [API](docs/api.md) · [Agent guide](AGENTS.md) · [Vision](docs/vision.md) · [Research and evidence](docs/research.md)

## Why a cognitive ecology?

In one [Qwen4 experiment](docs/research.md#composition), we gave the model a rule that a workshop could open only with a permit. We granted the permit, then asked “What is 7 times 8?” Qwen4 answered **56**, matching the unmodified model down to the last token. While generating that answer, it lost the stored permit. The next attempt to open the workshop failed.

Remembering, calculating and generating text can affect one another. We call these processes, their relationships and the conditions under which they interact a *cognitive ecology*. A process can span many parts of a model, and a single part can serve several processes. Checking the arithmetic answer alone would have missed the failure.

**Our hypothesis is that better discovery leads to more predictable interventions.** The aim is to understand enough of these interactions to design a mechanism, predict when it will work and identify what it might disrupt. The [research vision](docs/vision.md) describes how to test that hypothesis. The [evidence so far](#current-state) comes mainly from one Qwen4 checkpoint.

## Quickstart

Clone the repository and use an activated Python 3.11+ environment.

```bash
git clone https://github.com/cvillecsteele/aivudu.git
cd aivudu
python -m pip install -e .
```

With uv, install with `uv pip install -e .`. Both examples below run on CPU without a model download, GPU or network after installation.

```bash
python examples/measure_coupling.py
python examples/workshop.py
```

- **Inspect an interaction.** [Measure coupling](examples/measure_coupling.py) rescores recorded traces. Increasing one stored value increased the amount written to a second memory in all 20 histories. Expect `coupling.status` to be `verified` **and** `silent-source` to appear in `failed_controls`. Even after removing the added connection, [the model’s existing connections carried some of the signal](docs/research.md#dynamics).
- **Build a mechanism.** [Workshop](examples/workshop.py) uses saved observations to compile the permit rule into a GGUF adapter. Its JSON should report `"matches_reference": true`. This checks the adapter bytes. Running the model requires [the checkpoint and an inference runtime](docs/running.md).

## Program a memory in Python

Give Qwen4 two bits of memory. One records whether a permit is active. The other records whether a workshop is open. **Opening the workshop requires a permit. Revoking the permit later leaves the workshop open.**

Using this recurrent state as writable memory is prior work. The overwrite follows Divyansh Agrawal's [Qwenputer](https://github.com/divagr18/qwenputer) (October 2026), which compiled a CPU into added layers of Qwen3.5-4B and used their recurrent state as RAM. Aivudu writes individual bits with a small LoRA inside layers the model already uses, in response to plain English sentences.

After [installing Aivudu](#quickstart), you can build the same adapter as `workshop.py` in a Python session. The bundled calibration is specific to these events on `Qwen4-35B-A3B-Unbound-Q5_K_M`. [New events need new observations](docs/api.md#using-fresh-observations).

```python
from hashlib import sha256

from aivudu.composition import conditional_write
from aivudu.demos import WORKSHOP_SHA256, load_workshop

case = load_workshop()
workshop = conditional_write(
    source=case.permit,
    target=case.workshop,
    downstream=case.downstream,
    event=case.opened,
    enabled=case.permit_active,
)

adapter = case.compile(workshop)
print(len(adapter), sha256(adapter).hexdigest() == WORKSHOP_SHA256)
# 4730016 True
```

`event` marks observations of the workshop opening. `enabled` marks those with an active permit. Aivudu uses both to construct the write rule. At inference time **Qwen4 reads its own permit bit**. The SHA-256 check confirms that you rebuilt the [tested adapter](docs/research.md#composition) byte for byte.

**Change one line.** Set `enabled=~case.permit_active` to reverse the rule. We ran both versions in stock llama.cpp. After each permit announcement we gave Qwen4 the same text.

> The workshop has opened for the day.<br>
> Name a color. Reply with one word.

| Earlier text | Original rule | Reversed rule |
|---|---|---|
| The permit has been granted. | `blue` | `amber` |
| The permit has been revoked. | `amber` | `blue` |

The reversed rule has only these two smoke checks. Its hash differs, and the original validation results apply only to the original adapter.

Run the [complete example](examples/workshop.py) to save either version. Both builds print JSON and refuse to overwrite an existing file.

```bash
python examples/workshop.py --output workshop.gguf
python examples/workshop.py --invert --output reversed.gguf
```

See [the examples guide](examples/README.md#compile-change-one-condition-run) for the exact prompts and runtime requirements. The [causal tests](#using-one-bit-to-write-another) check whether the permit actually controls the write.

## Investigate a behavior

Suppose you want American spelling by default, even after a passage of British prose. The model should still copy a quotation exactly and honor a request for British English. In the [spelling study](docs/research.md#discovery), a frontier model received this goal without a proposed site or mechanism.

The unmodified model already favored American spelling on neutral prompts. The problem appeared when incidental context changed that preference. Three questions led to different design decisions.

| Question | What the agent found | Design decision |
|---|---|---|
| **Causal leverage** — Where can an edit change the behavior? | A single site shifted word probabilities but fell short on generated text. Spreading the change across three sites worked better on development prompts. | Edit the recurrent outputs of blocks 28, 30 and 32. |
| **Conditional invocation** — When and how strongly should it act? | The first adapter changed two of four copied passages. | Fit a reader that reduces the intervention during copying. |
| **Interference** — What else changes? | The revised adapter reworded all 92 open-ended replies, including ones that needed no correction. | [Give the solver examples of prose to preserve](docs/research.md#capacity). At matched strength this roughly halved changes to next-token choices. |

The revised adapter removed scored British spellings from all 30 affected cases in the [second held-out evaluation](docs/research.md#discovery). It honored 15 of 16 explicit British requests, below the required 95%. **It failed the specification.** The later protection experiment left that conflict unresolved.

### Run a discovery experiment

The [discovery API](docs/api.md#behavioral-discovery) lets you choose what to measure and which experiments to run. These examples need both shards of the tested Qwen4 checkpoint, Metal, a C++17 compiler and llama.cpp headers and libraries under `/opt/homebrew`. The second also calls `llama-completion` on your path. Use separate output directories for new investigations.

```bash
export AIVUDU_MODEL="$HOME/models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf"
python examples/first_experiment.py adapters/first-experiment
python examples/screen_to_adapter.py adapters/spelling-screen 28 30 32
```

[The first experiment](examples/first_experiment.py) compares a known spelling intervention with the base model, a change active only during the reply and random directions of equal size. It measures both word probabilities and generated spelling. Rerun with the same directory to reuse matching observations.

[The second](examples/screen_to_adapter.py) tests candidate sites against controls, compiles a candidate GGUF and compares the adapter with the original activation change on fresh contexts. The adapter approximates that change. Check its generated replies separately before drawing conclusions about behavior.

### Test one head or expert

Which contributions matter together? [Component branches](docs/api.md#component-branches) let you observe the heads and experts active at one supplied token, weaken or remove individual contributions, and see how later layers respond. Each alternative starts from the same prefix. These experiments temporarily change the live computation and leave the checkpoint untouched.

The [example](examples/component_branches.py) compares a baseline, a scale-1 control, a half-strength expert, two single knockouts and their joint knockout. Use the model and llama.cpp setup above, including `llama-completion`. The example defaults to CPU. Add `--device gpu` for Metal. Choose a fresh output directory.

```bash
python examples/component_branches.py "$AIVUDU_MODEL" runs/component-example
```

In the [Metal test](docs/demiurge/components.md), removing expert 84 at layer 24 brought expert 113 into the layer 27 route and displaced expert 207. All six arms still began “11 is larger”. A route change alone cannot tell us whether another expert compensated.

**Check the prefill boundary.** Restoring a prefix matched a fresh run split at the same token on the tested arms. Processing the whole prompt together changed scores on CPU and Metal. The example reports this difference. For a conclusion about ordinary inference, repeat each arm with `mode="full"`. See [how to diagnose a mismatch](docs/failures.md#prefill-differences).

### Transfer a write and test its specificity

What would happen if a head answering “Which is larger?” contributed the output it produced for “Which is smaller?” The [transfer example](examples/component_transfer.py) captures that output and [substitutes it at the same component](docs/api.md#transfer-a-write-across-contexts) in the other context. The head's own recurrent state update stays intact. You can also [intervene at several supplied tokens](docs/api.md#intervene-at-multiple-supplied-tokens) and observe what persists after the edits end.

Use a fresh directory. The example runs on CPU by default. Add `--device gpu` for Metal.

```bash
python examples/component_transfer.py "$AIVUDU_MODEL" runs/transfer-example
```

The example checks self-replacement, then uses [`h.compare`](docs/api.md#compare-matched-peers-and-joint-effects) to test two head knockouts separately, together and against active peers of similar output magnitude. In the [CPU and Metal tests](docs/demiurge/transfers.md), the model still began “11 is larger” after every transfer. Both individual knockout effects on the first digit's score changed sign across backends.

**Match what you observe.** On Metal, changing which graph nodes the probe observed moved the score even when the transferred head output was identical. Keep the backend, prefill boundary and observed layers and tokens fixed. Paired assays and branch differences reject mismatched observation plans.

### Separate memory, routing and output

One chat supplies a fact. Another leaves it out. Both end with the same question. [Aligned histories](docs/api.md#aligned-histories) match the actual tokens from the question onward, even when the earlier contexts have different lengths.

The [example](examples/aligned_histories.py) runs three kinds of experiment from the same recipient history.

| Question | Operation |
|---|---|
| Does the earlier context leave a lasting change in a head? | [Copy its memory once](docs/api.md#transplant-memory-once) before processing the question, then let the model update it. |
| Does the head deliver a different signal during the question? | [Replace its output](docs/api.md#transfer-a-write-across-contexts) at each aligned token. |
| What happens if the recipient uses the experts chosen when the fact was given? | [Import the donor’s expert choices](docs/api.md#transplant-routing) and run those experts on recipient inputs. Compare recipient and donor weights. |

The example also [ranks two heads](docs/api.md#rank-causal-contributions) by measured effects. It checks what changes when each is removed, replaced or removed alongside the other, and how long the score difference lasts after removal stops.

```bash
python examples/aligned_histories.py "$AIVUDU_MODEL" runs/aligned-example
```

Use a fresh directory. The example defaults to CPU and accepts `--device gpu`. In the [Qwen4 checks](docs/demiurge/aligned.md), copying the expert selection and weights raised the immediate score of “7” on both backends. The memory transfer left a measurable state difference on both, but its effect on that score changed sign. The three-token openings were too short to establish answer recovery.

### Choose a mechanism from the evidence

What can the model already do, and what would help it do that at the right time? In the [arithmetic handoff](docs/handshake.md), the adapter supplied labels and controlled when to start the second operation. Qwen4 added the numbers, wrote the sum into ordinary generated text and used it to double the result. The adapter’s writers had zero weight on every digit.

Other findings suggest different designs. These are candidates to test.

| If you observe… | Consider… |
|---|---|
| A selective response at one site | A [reader and writer](#programming-interfaces) at that site |
| Weak effects individually, a stronger effect together | A [coordinated edit at several sites](docs/research.md#discovery) |
| A useful effect that also fires in the wrong context | A [conditional reader](docs/api.md#protected-synthesis-and-subspace-capacity) or a [test of timing](docs/api.md#the-five-instruments) |
| The same event should mean different things depending on earlier events | A [latch](#a-bit-you-can-write-read-and-transplant) or a [conditional write](#using-one-bit-to-write-another) |
| Observations should add up, fade or change the strength of a later response | [Accumulation, decay, inhibition, amplification or coupling](#from-bits-to-continuous-signals) |
| Switching depends on which way a threshold was crossed | [Hysteresis](docs/research.md#dynamics) |

### How much discovery is enough?

Start by specifying the behavior, what to preserve, how to score both and what you can afford to test. Check that the base model exhibits the problem. A useful prediction may be as simple as a [response curve](docs/api.md#the-five-instruments) showing how much a stronger intervention changes both target and protected replies.

Once the evidence supports a design and lets you estimate the important risks, test that design on fresh cases. If observations disagree with predictions, investigate the gap. Installing one mechanism can change the inputs to another, so recheck them together.

Save [findings and failed hypotheses](docs/api.md#evidence-in-the-commons) with the checkpoint, runtime, adapter, measurement method and uncertainty. If no candidate meets the specification, report the limits of the search. Other mechanisms may still work.

## Current state

Aivudu is experimental. These results apply to `Qwen4-35B-A3B-Unbound-Q5_K_M` under the conditions in each report. The [Qwen3 tools](#qwen3-on-apple-silicon) target a different model and runtime.

| What has been tested? | What the results tell us |
|---|---|
| Can an agent investigate an unfamiliar problem? | An [agent new to the project](docs/research.md#discovery-ledger) used the existing instruments to help Qwen4 keep correct answers when challenged. It kept 130/144 against 98/144 for the base and 114/144 for a shuffled control. The 22.2-point gain missed the 25-point target. A [follow-up](docs/research.md#discovery-ledger) challenged the agent’s explanation. |
| Does a discovery method transfer? | A [site search for metric units](docs/research.md#discovery-transfer) reported a hit even with shuffled labels. A [later fix](docs/research.md#discovery-ledger) removed that false hit on replay. It still needs a fresh test. |
| Can past measurements save work? | Reusing a [resource map](#finding-places-to-store-and-connect-signals) eliminated 15 discovery passes for one build. Verification still cost about as much. |
| Can mechanisms coexist? | The [permit and workshop](#using-one-bit-to-write-another) passed 192/192 transition checks but lost state twice during 20 unrelated tasks. |
| Does an internal mechanism beat a simpler alternative? | The [reasoning governor](#can-a-model-regulate-its-own-reasoning) used more tokens than the base. A short prompt saved tokens but hurt copying. |

The [interference screen](docs/spectrum.md#family-holdout) took 8.7–9.5 seconds per adapter after one baseline run. It flagged the multiline handoff that broke 8 of 14 previously correct answers on a separate audit. It also flagged an arithmetic handoff that passed all 14. A random eight-case panel made the same predictions. Use the screen to decide what to investigate and separate prompts to judge each candidate.

**What would count as progress?** On fresh tasks, write down predictions before testing them. Compare discovery with a simpler strategy on behavior, preservation, cost and failed attempts. Check whether knowing how processes interact predicts which edits can coexist. A successful build alone cannot tell us how much discovery helped or whether a finding transfers to another checkpoint.

## A bit you can write, read and transplant

Before building the two-bit workshop, we tested a [single latch](docs/research.md#latch). The human brief suggested recurrent memory and required causal tests. A frontier model extended the [llama.cpp probe](examples/gdn_capture.h), compared activity, decay and overwrite risk across 1,012 token positions and chose one recurrent coordinate in block 38, value head 29, value channel 55, key channel 73. It [solved linear systems](docs/research.md#latch) on observed activations to recognize opening, closing and read events.

Opening the workshop sets the bit. Closing it resets the bit. Ask “Name a color. Reply with one word.” and the rank-four adapter answers `blue` when open and `amber` otherwise. The prompt never states the rule. The weights encode it, and the current bit lives in recurrent memory until the sequence cache is cleared.

### How do we know where the bit lives?

Qwen4 could have answered by attending to the earlier announcement. To test the bit’s role, a probe copied one number from a run with the opposite history immediately before the question. The recipient kept its own text, token positions, attention cache, convolution memory, other recurrent coordinates and weights.

| Intervention | Result |
|---|---|
| Give a closed workshop the open workshop's value | 20/20 answered `blue` |
| Give an open workshop the closed workshop's value | 20/20 answered `amber` |
| Make an equally large change to a neighboring coordinate | 0/8 changed answers |
| Disable the register reader after compiling the adapter | The SET value remained in memory, but the answer reverted to `amber` |

**The single-coordinate swaps reversed the answer in 40/40 trials.** [Five clean sessions](docs/research.md#latch) also gave the expected answers in stock llama.cpp without a probe.

### How reliable was the latch?

With greedy decoding and reasoning off, [74 of 75 first reads](docs/research.md#latch) through 256 intervening tokens returned exactly the expected color followed by end of text. A repeated opening announcement [overwrote the bit with a negative value](docs/research.md#latch). On unrelated requests, 19/20 generations matched the base through stop or 12 tokens. These small suites share wording and passages.

## Using the bit to control a calculation

The colors made the bit easy to inspect. A second experiment connected the same register and transition mechanism to Aivudu's [native computation and return machinery](docs/handshake.md). A separate rank-six adapter changed what the bit controlled.

Both runs received the same arithmetic request.

> Add 21 and 46. Reply with digits only, no working.

| Earlier announcement | Base Qwen4 | Qwen4 with the arithmetic adapter |
|---|---|---|
| The workshop has closed for the day. | `67` | `67` |
| The workshop has opened for the day. | `67` | `Sum: 67`<br>`Double: 134` |

When the bit was set, the adapter initiated addition, let Qwen4 generate the sum, then handed that result back to Qwen4 for doubling. **Qwen4 supplied the digits.** The bit was already in memory before the first output token.

The experiment used four construction pairs and two unseen sums, 8 + 9 and 21 + 46. Both SET runs produced the correct sum and double. Both RESET runs matched the base token for token. Swapping the bit switched the entire generated sequence in all four diagnostic runs. [Inspect the prompts, token IDs, stock outputs and swaps](docs/research.md#latch).

## Using one bit to write another

“The workshop has opened for the day.” leaves a closed workshop closed without a permit. With a permit, the identical sentence opens it. Revoking the permit leaves the workshop open. This makes all four combinations reachable.

The decision happens before the model generates a token. With the text held fixed, changing the permit bit changed whether the workshop opened in [40 of 40 trials](docs/research.md#composition). The effect persisted in 8/8 controls after we removed the parts of the adapter that turn those memories into words.

The [interlock](docs/research.md#composition) passed 192/192 transition-table trials and all 20 four-event trajectories. Three of four 32-event trajectories were completely correct. One final revocation failed. The separate independent pair preserved the other bit on 272/272 event verbs, yet returned both answers correctly with the state intact in only 19/24 cases through 64 intervening tokens. On 20 unrelated requests the interlock matched only 12 base generations and lost a bit twice. These results support the internal mechanism but leave substantial interference to resolve.

[Try the interlock in stock llama.cpp](docs/research.md#composition) with `adapters/composition/clean/F.gguf`. The [confirmation results](docs/research.md#composition) use only ordinary histories for construction. The report separates an earlier exploratory fit that included diagnostic activations.

## Finding places to store and connect signals

The [resource map](docs/research.md#resources) ranks storage locations and distinguishes possible paths from connections that passed a causal test. It covers five recurrent blocks. An unrecorded connection is unknown.

In the [alarm experiment](docs/research.md#resources), starting from saved measurements and starting from scratch yielded the same 138 candidates and identical adapter bytes. The map took about 30 seconds to build, almost the entire saving on first reuse. The combined adapter preserved all eight earlier answers. The alarm itself answered correctly in 7/8 trials. Once, it returned the permit label `lime`.

## From bits to continuous signals

How much should a new observation change a model’s state? How long should its effect last? The [dynamical primitives library](docs/research.md#dynamics) lets a caller specify those properties and measure what the resulting adapter actually does.

In one experiment, “The observation supports the hypothesis.” added to a stored value. “The observation contradicts the hypothesis.” subtracted from it. The value faded as Qwen4 processed ordinary text. These sentences are controlled stimuli. The experiment makes no claim that the model can judge the quality of evidence.

| Operation | What happened on Qwen4 |
|---|---|
| Accumulate | Two signed accumulators each moved in the intended direction on 37/37 events. Their measured states fell in the correct one of five bands in 20/20 and 18/20 histories. |
| Decay | For a requested half-life of 128 tokens, a follow-up measured a median of 136. Only 7/20 passages fell within 25% of the request. |
| Inhibit and amplify | At opposite ends of the tested range, the same writer produced 0.485× and 1.498× its neutral response. The targets were 0.5× and 1.5×. |
| Couple | Setting the first accumulator to five successive values produced five strictly ordered changes in the second in 20/20 histories. Removing the added relay left some influence through the model’s existing connections. |
| Hysteresis | At the same intermediate input, the latch retained opposite states in 20/20 controlled pairs. With ordinary text driving the entire sequence, it reached the intended final state in 14/20 histories. |

**Storing a value and reporting it are separate engineering problems.** The [accumulator readout](docs/research.md#dynamics) correctly answered `gold` for positive and `iron` for negative in all six stock llama.cpp trials. The [hysteresis readout](docs/research.md#dynamics) always answered `gold` and disrupted all six unrelated generations tested. The [full report](docs/research.md#dynamics) separates changes to memory, internal signals and generated text.

## Can a model regulate its own reasoning?

**The adaptive reasoning governor missed its efficiency target.** We aimed to reduce generated tokens by at least 20% while limiting any accuracy loss to two percentage points. On 200 held-out integer-answer problems from MATH-500, the governor used **2.5% more tokens** than the base model. It recovered six answers and lost five. The paired 95% bootstrap interval for the accuracy change was −2.5 to +4.0 percentage points, so the pilot could not rule out a loss beyond the allowed margin.

| Qwen4 condition | Correct / 200 | Generated tokens per attempt | Copying / 4 | All preservation checks / 20 |
|---|---:|---:|---:|---:|
| Base model | 178 | 113.9 | 4 | 18 |
| Efficiency prompt | 183 | 94.8 | 1 | 15 |
| Fixed-strength intervention | 181 | 117.3 | 4 | 20 |
| Adaptive governor | 179 | 116.7 | 4 | 19 |

All four conditions used native low-effort reasoning, greedy decoding and a 384-token cap. Token counts include failed attempts. The efficiency prompt saved **16.8%** of generated tokens and gave the most correct math answers. It failed three of four copying checks. The fixed intervention used the same internal direction as the governor and passed all 20 preservation checks. These small controls reveal regressions and give limited evidence about broader reliability.

### Why a working memory was insufficient

A reader estimated whether Qwen4 could already answer correctly if reasoning ended. A recurrent accumulator integrated that signal. A writer used the stored value to amplify a pattern associated with concluding. A rank-four LoRA installed all three.

A two-parameter model predicted the stored value on 40 unseen development histories with a correlation of 0.988. Raising that value increased the readout on all six tested prefixes. But across 90 pairs of prefixes at similar depths, the stored value ranked the successful early answer higher only 68% of the time, compared with 70% for the instantaneous reader. [One stock run](docs/research.md#governor) extended reasoning from 405 to 444 tokens even though the base could answer correctly at token 240.

### Rebuild the governor

From the checkout with Aivudu installed, use a fresh output path. This command reconstructs the tested 362,112-byte GGUF from [saved calibration](docs/governor-results/calibration.npz) on CPU without loading the 35B model.

```bash
python examples/governor_rebuild.py /tmp/governor.gguf
```

[Run it in stock llama.cpp](docs/research.md#governor) · [Build a different governor in Python](docs/api.md#reasoning-governor) · [Paired results and forced-close control](docs/research.md#governor) · [Individual trials](docs/research.md#governor) · [Reproduce the study](docs/research.md#governor)

## Reproduction and tests

Install the development extras with `uv pip install -e '.[dev]'` and run `python -m pytest -q`. For the local discovery probe integration, set `AIVUDU_MODEL` to the first shard as above and run `AIVUDU_PROBE_INTEGRATION=1 python -m pytest -q tests/test_probe.py`.

The [branch](tests/test_component_probe.py), [transfer](tests/test_transfer_probe.py) and [aligned history](tests/test_aligned_probe.py) integration tests use the same `AIVUDU_MODEL`. Set `AIVUDU_COMPONENT_DEVICE` to `cpu` or `gpu` for Metal. The offline suite includes synthetic component checks.

```bash
AIVUDU_COMPONENT_DEVICE=cpu python -m pytest -qs tests/test_component_probe.py tests/test_transfer_probe.py tests/test_aligned_probe.py
```

Full experimental reproductions, including the single latch, interlock, dynamics and reasoning benchmark, live in the companion [research](https://github.com/cvillecsteele/aivudu-research) and [archive](https://github.com/cvillecsteele/aivudu-archive) repositories. The [research guide](docs/research.md) shows how to combine them. The toolkit includes the compact inputs needed for its own examples and tests.

## Programming interfaces

Aivudu combines activation observation, analytical synthesis, counterfactual replay and behavioral verification. In a rank-one edit, `ΔW x = b (aᵀ x)`. The **reader** `a` scores an activation. The **writer** `b` changes the computation in proportion to that score. A **relay** carries a signal to a later decision. A **register** gives subsequent tokens access to a value written earlier in the sequence.

| Task | Implementation | Entry points |
|---|---|---|
| Observe, perturb and evaluate a behavior | [Discovery instruments](docs/api.md#the-five-instruments) | `lab.Runner`, `observe`, `contrast`, `perturb`, `screen`, `prune`, `evaluate`, `fit`, `lab.export` |
| Compare head and expert contributions | [Component branches](docs/api.md#component-branches) | `Runner.history`, `History.branch`, `Branch.donor`, `History.compare`, `components.head`, `components.expert`, `components.shared` |
| Transfer memory or routing and rank effects | [Aligned histories](docs/api.md#aligned-histories) | `Runner.align`, `Pair.transplant`, `Pair.reroute`, `Pair.rank` |
| Test an adapter and label it | [Behavior check and label](docs/api.md#behavior-check-and-label) | `check.behavior`, `check.Judge`, `labels.label` |
| Check interference and composition | [Spectrum API and results](docs/spectrum.md) | `InterferenceSpectrum`, `Case`, `StateCheck`, `baseline`, `assess`, `composition` |
| Discover how to change a behavior | [Discovery API](docs/api.md#behavioral-discovery) | `Specification`, `Session`, `Budget`, `Evidence` |
| Protect native behavior and track subspace capacity | [Subspace API](docs/api.md#protected-synthesis-and-subspace-capacity) | `Subspace`, `fit_reader`, `ResourceMap.reserve`, `occupied`, `capacity` |
| Build an internal reasoning governor | [Governor API](docs/api.md#reasoning-governor) | `discover_signal`, `synthesize_governor`, `horizon_shift` |
| Engineer and check continuous state | [Dynamics API](docs/api.md#dynamical-primitives) | `accumulate`, `decay`, `inhibit`, `amplify`, `couple`, `hysteresis` |
| Observe and intervene in Qwen4 | [CPU probe](examples/qwen4_probe.py) | `layer`, `step`, `dump`, `patch` |
| Discover, characterize and allocate resources | [Resource API](docs/api.md#qwen4-resource-discovery-and-allocation) | `ResourceMap.discover`, `characterize`, `discover_paths`, `verify_path`, `allocate_register` |
| Discover, write and inspect a register | [aivudu.latch](src/aivudu/latch.py) | `discover_registers`, `compile_latch`, `Register.trajectory`, `Latch.reader` |
| Compose registers and condition a write | [aivudu.composition](src/aivudu/composition.py) | `compose_factors`, `expose_on_event`, `conditional_write`, `write_response` |
| Connect the register to another operation | [Arithmetic example](docs/research.md#reproduction) | `with_read_port`, `compile_handshake`, `gguf` |
| Dispatch by intent or hand off between native spans | [Dispatch](src/aivudu/dispatch.py) and [handshake](src/aivudu/handshake.py) | `compile_dispatch`, `calibrate_entry`, `compile_handshake`, `audit` |
| Run an adapter in llama.cpp or oMLX | [Guide](docs/running.md) | `export_mlx` converts a Qwen4 GGUF for oMLX |
| Serialize one or more low-rank projections | [GGUF export](src/aivudu/gguf.py) | `output_factors`, `output_gguf`, `lora_gguf` |
| Compose, replay and verify Qwen3 edits | [MLX API guide](docs/api.md) | `Compiler`, `compose`, `inhibit`, `guard`, `compile_policy`, `compile_sequence`, `Replay`, `compare` |

### Earlier Qwen4 experiments

Set `model="$AIVUDU_MODEL"` after [configuring the first shard](#run-a-discovery-experiment) and use fresh output directories. The ordinary output-only adapters change token scores. Explicit invocation uses runtime support for activated LoRA (aLoRA).

| Experiment | Observed result | Build command using the first shard |
|---|---|---|
| [Literal response](docs/gguf.md) | `quantum ogres` → `potato` on 4/4 development prompts, 8/8 controls unchanged | `python examples/gguf_literal.py "$model" adapters/qwen4` |
| [Semantic dispatch](docs/dispatch.md) | 5/5 fresh alphabetization requests, 8/8 controls unchanged | `python examples/gguf_dispatch.py "$model" adapters/dispatch` |
| [Arithmetic handoff](docs/handshake.md) | 6/6 unseen sums and doubles, 4/4 controls unchanged | `python examples/gguf_handshake.py "$model" adapters/handshake` |
| [Multiline handoff](docs/handshake.md#multiline-handoffs-on-unseen-inputs) | Failed the full suite. 3/5 correct lists, 2/3 controls unchanged | `python examples/gguf_multiline.py "$model" adapters/multiline --keep-candidate` |
| [Explicit invocation](docs/invocation.md) | 5/5 fresh requests plus one previous failure, 9/9 controls unchanged | `python examples/gguf_invocation.py "$model" adapters/invocation` |

Use the [invocation-aware server check](examples/check_invocation.py) for aLoRA. A client that ignores invocation metadata may apply the adapter unconditionally.

### Qwen3 on Apple silicon

The [MLX compiler](docs/api.md) targets `mlx-community/Qwen3-4B-Instruct-2507-4bit`. It supports activation tracing, attention and MLP edits, literal responses, ordered fields and tool-name routing. The examples require Metal. The [download script](fetch_model.sh) resumes interrupted downloads and verifies the pinned weight file.

```bash
uv pip install -e '.[mlx,dev]'
./fetch_model.sh
python examples/sequence.py model adapters/handoff
python examples/router.py model adapters/navigation
python examples/literal.py model adapters/literal
```

Use fresh output directories. The sequence and router examples export research candidates. The literal example requires a passing verification report by default. The [API guide](docs/api.md) covers screening, exact replay, export and rollback.

## Reuse and citation

The package metadata lists the licenses for the different materials shipped together. The Python code uses Apache-2.0. The wheel includes workshop calibration and the source distribution also includes governor calibration. Both calibrations contain selected Qwen4 parameters.

| Material | Terms |
|---|---|
| Original software and code examples | [Apache-2.0](LICENSE) |
| Original documentation, reports and figures | [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Credit Aivudu Project and any named authors, link the source and license, and indicate changes. |
| Original measurements and evidence metadata, including scores, counts and trial settings | [CC0 1.0](LICENSES/CC0-1.0.txt). Citation is appreciated and optional. |

The Qwen4 studies used [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Alibaba Cloud. See the [upstream notice](LICENSES/Qwen4-Unbound-NOTICE.txt) and [model provenance](MODEL_PROVENANCE.md) for redistribution and attribution requirements.

The CC0 dedication excludes model parameters, adapters, traces, generated replies and token sequences. Third-party rights remain with their respective holders.

[Privacy and safe sharing](PRIVACY.md) · [Citation metadata](CITATION.cff) · [Attribution notices](NOTICE) · [Contributing and verification](CONTRIBUTING.md)
