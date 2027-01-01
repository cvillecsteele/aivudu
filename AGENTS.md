# Working with Aivudu

Aivudu is a [Python toolkit](src/aivudu) for engineering cognitive ecologies inside pretrained models. You are the investigator and engineer. Given a behavioral goal, design experiments, interpret the evidence and decide whether an intervention meets the goal. Aivudu supplies instruments you can combine as the investigation requires.

The [vision](docs/vision.md) proposes that understanding how processes interact makes interventions more predictable. Treat this as a hypothesis. See the [README](README.md#investigate-a-behavior) for a worked investigation, the [examples index](examples/README.md) for runnable tasks and the [API guide](docs/api.md) for contracts and validation.

## First run

From the checkout, use the existing Python environment if available. For a fresh environment with Python 3.11+ and uv, run `uv venv`, `source .venv/bin/activate` and `uv pip install -e '.[dev]'`. With pip, use `python -m pip install -e '.[dev]'` in an activated environment.

```bash
python -c 'import aivudu; print(aivudu.__file__); help(aivudu.composition.conditional_write)'
python examples/measure_coupling.py
python examples/workshop.py
python -m pytest -q tests/test_quickstart.py
```

Both scripts print one JSON object to stdout and run offline on CPU after installation. The coupling example rescores saved traces. Expect a verified response and a failed `silent-source` control. A zero exit code means the measurement ran. The [workshop program](README.md#program-a-memory-in-python) should report `"matches_reference": true`, which verifies the adapter bytes. Neither script runs Qwen4.

## GPU use

Before significant use of the GPU, you must supply an estimate of the wall-clock time it will require, based on previous runs, and obtain the user's approval.

## Investigate an unfamiliar behavior

Start with what the model already does. Specify the desired change, when it should occur, what must survive, how to score both and the available budget. Check the unmodified model on representative cases. Read sample replies to catch blind spots in the scorer. If the problem does not appear, report the conditions tested.

Look for existing capabilities you can recruit. In the [arithmetic handoff](docs/handshake.md), Qwen4 did the arithmetic. The adapter controlled when to start the next operation. A process may span several sites, and one site may serve several processes.

Let the evidence guide [mechanism choice](README.md#choose-a-mechanism-from-the-evidence). For example, if the same event should have different effects depending on earlier events, test a conditional write. Keep three questions separate.

| Question | How to investigate |
|---|---|
| **Causal leverage** — What can change the behavior? | Use activation contrasts to propose sites. Perturb them at several strengths against matched controls. A readable signal alone establishes association. |
| **Conditional invocation** — When should the mechanism act? | Vary context, history and timing. If a strong intervention fires during copying, test a selective reader or a different time window. |
| **Interference** — What else changes? | Test protected behaviors and previously installed mechanisms alone and together. Inspect state as well as replies. [An unchanged arithmetic answer hid a lost permit](docs/research.md#composition). |

Aim for enough understanding to predict the effect and estimate the important risks. A response curve may suffice. Record predictions before testing them on fresh cases. Investigate discrepancies between predicted and observed outcomes, including whether the edit changed its own inputs. Stop exploring when another measurement is unlikely to change the design or decision.

## Find an instrument by task

The [task index](docs/tasks.md) lists instruments by goal and symptom. When something goes wrong, use the [failure guide](docs/failures.md) to choose a separating test before a fix.

| Goal or symptom | Start with |
|---|---|
| Open the model from any folder | `aivudu.probe.open_lab`, `lab.target(model, directory=...)` |
| Change tone or style | `run.observe`, `s.contrast`, `lab.export` |
| Keep an edit out of code, copies or messages | `run.fit` |
| Study the model with reasoning on | `Runner(s, reasoning="low")` |
| Match a llama.cpp server's prompts and sampling | `rendered`, `Runner(s, temperature=...)`, [guide](docs/tasks.md#reproduce-a-server) |
| The first words do not change | `run.regions()["opening"]` |
| Replies loop | `check.loop_start` at several strengths and with the prompt alone |
| Find which parts of an edit matter | `s.prune` |
| Compare with a prompt or another adapter | `s.evaluate(..., vary=("system",))` |
| Test and hand over an adapter | `check.behavior`, `labels.label` |

## Use the discovery instruments

- Check [earlier investigations](docs/research.md#discovery-ledger) and the research archive before repeating work. Use [`ResourceMap`](docs/api.md#evidence-in-the-commons) to find and reuse matching observations. Check `applicability(target)` before relying on older evidence. Revalidate relationships after changing the model or installing another mechanism.
- For a [live Qwen4 experiment](README.md#run-a-discovery-experiment), [`first_experiment.py`](examples/first_experiment.py) measures both word preferences and generated replies. [`screen_to_adapter.py`](examples/screen_to_adapter.py) tests sites and compares an activation change with its compiled approximation.
- Use [`discovery.Session` and `lab.Runner`](docs/api.md#the-five-instruments) for observation, contrast, perturbation, screening and evaluation. Supply your own cases and `Assay`. Change its version when scoring changes. Use [`Budget`](docs/api.md#session-operations) to reserve time for verification.
- When extending the toolkit, keep task-specific prompts, scoring and design choices in the experiment. Put reusable measurement and synthesis operations in [src/aivudu](src/aivudu) with tests. Let the investigator choose which operations to combine and in what order.

## Build and run a mechanism

Where feasible, synthesize a reversible LoRA on the frozen checkpoint and verify it in the intended inference runtime without a probe or external controller.

- **Build a conditional memory** with `aivudu.demos.load_workshop` and `aivudu.composition.conditional_write`. Use `--invert` to change the guard and `--output PATH` to save a new adapter. The bundled calibration is specific to the workshop events and Qwen4 checkpoint.
- **Run an adapter** in llama.cpp or oMLX with the [guide](docs/running.md). It says which file fits which runtime. Convert Qwen4 GGUFs with `aivudu.gguf.export_mlx`. Never rename tensors by hand, because the formats order value heads differently.
- **Design a new Qwen4 mechanism** using [resource allocation](docs/api.md#qwen4-resource-discovery-and-allocation), [latches](src/aivudu/latch.py), [composition](src/aivudu/composition.py) and [continuous dynamics](docs/api.md#dynamical-primitives). New events require new observations. The experiment runners use local files and llama.cpp.
- **Rebuild the experimental reasoning governor** with `python examples/governor_rebuild.py /tmp/governor.gguf` using a fresh output path. Read the [pilot results and limits](docs/research.md#governor) before treating a state change as a useful reasoning improvement.
- **Edit Qwen3 on Apple silicon** with the optional MLX dependencies and [Compiler](docs/api.md#1-define-the-decision). Top-level `aivudu.inhibit` targets token scores. `aivudu.dynamics.inhibit` specifies a recurrent gain change.
- **Screen for interference** with [`InterferenceSpectrum`](docs/spectrum.md). Run `python examples/spectrum_report.py` to rescore the family holdout offline. Use `examples/check_spectrum.py` with local GGUFs and keep separate prompts for verification.

## Verify and preserve findings

- Keep discovery, development and verification cases separate. Fix acceptance criteria before opening the held-out set. If you revise the design after seeing those results, use fresh cases for the next verdict.
- Verify the exact adapter against the base on target and protected cases. Distinguish simulation, replay, measured state, token scores and generated behavior. For claims of practical benefit, compare with a simpler alternative such as prompting. For claims about discovery, compare predictions, cost and failed attempts with a simpler search.
- Save findings, failed hypotheses and inconclusive results with the checkpoint and adapter hashes, runtime, cases, measurement method, controls, counts, uncertainty and cost. [`Session.verify`](docs/api.md#session-operations) binds a verdict to an adapter digest. If no candidate qualifies, report what you explored, the remaining uncertainty and the budget spent. Leave untested possibilities open.

## Local tests and outputs

Run `python -m pytest -q` with the development extras installed. The probe integration requires local Qwen4, llama.cpp and Metal. Enable it with `AIVUDU_PROBE_INTEGRATION=1`. `AIVUDU_CPU_INTEGRATION=1` compares the probe with `llama-server` on a tiny random model, and needs only llama.cpp. Use fresh output paths under `adapters/` for new builds. Reuse evidence directories only to continue the same investigation.

The [research guide](docs/research.md) explains where to find full reproductions, regeneration of the bundled calibration and the archive checks. Keep this checkout independently installable and testable. Check that new examples run with only their declared inputs.

Follow the [privacy checklist](PRIVACY.md#before-sharing) before sharing evidence or staging changes. Keep raw runs in ignored directories. Review generated text, token IDs, paths and metadata before including them in a report or patch.
