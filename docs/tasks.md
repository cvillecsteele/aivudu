# Find the right instrument

Start from what you want to do or what went wrong. Each entry gives a first call and its main limit. `run` is a `lab.Runner`, `s` is a `discovery.Session` and `commons` is a `ResourceMap`, as in [the five instruments](api.md#the-five-instruments).

| I want to… | Start with |
|---|---|
| Open the model from my own script | [`probe.open_lab`](#open-the-model) |
| Change the tone or style of replies | [`run.observe`, `s.contrast`, `lab.export`](#change-the-tone-of-replies) |
| Keep an edit out of code, copies and messages | [`run.fit`](#keep-an-edit-out-of-some-text) |
| Study the model with reasoning on | [`Runner(..., reasoning="low")`](#turn-reasoning-on) |
| Give the model exactly what a llama.cpp server gives it | [`rendered`, `Runner(..., temperature=)`](#reproduce-a-server) |
| Remember something from earlier in the conversation | [`composition.conditional_write`](#remember-an-earlier-event) |
| Observe a head or expert and test single and joint knockouts | [`run.history` and `h.branch`](api.md#component-branches) |
| Substitute a head or expert write from another context | [`branch.donor`](api.md#transfer-a-write-across-contexts) |
| Edit several supplied tokens and observe what persists | [`h.branch(events=...)`](api.md#intervene-at-multiple-supplied-tokens) |
| Test cooperation or redundancy against active peers | [`h.compare`](api.md#compare-matched-peers-and-joint-effects) |
| Compare matched contexts from the same request | [`run.align`](api.md#aligned-histories) |
| Test whether a head's memory changes later behavior | [`pair.transplant`](api.md#transplant-memory-once) |
| Recruit experts absent in the recipient | [`pair.reroute`](api.md#transplant-routing) |
| Rank head or expert effects against controls | [`pair.rank`](api.md#rank-causal-contributions) |
| Find which parts of an edit matter | [`s.prune`](#find-which-parts-matter) |
| Compare two adapters, or an adapter with a prompt | [`s.evaluate`](#compare-two-arms-fairly) |
| Test an adapter before anyone uses it | [`check.behavior`](#test-an-adapter) |
| Hand an adapter to someone else | [`labels.label`](#hand-an-adapter-over) |
| Run a finished adapter | [Running guide](running.md) |

| Something is wrong | Look at |
|---|---|
| A restored branch differs from the original run | [Prefill differences](failures.md#prefill-differences) |
| The first words of the reply do not change | [Reach the first word](#reach-the-first-word) |
| Replies loop or run away | [Runaway](failures.md#runaway) |
| Protected text changes | [Leakage](failures.md#leakage) |
| Something important disappeared from a reply | [Omission](failures.md#omission) |
| The behavior is rare even with a prompt | [Weak specification](failures.md#weak-specification) |
| Right answers became wrong | [Lost accuracy](failures.md#lost-accuracy) |

## Open the model

```python
from aivudu import lab
from aivudu.probe import missing, open_lab

print(missing(model))  # What this machine lacks. An empty list means it can start.
target = lab.target(model, directory="evidence")
with open_lab(model, device="gpu") as q:
    ...
```

**Limit:** needs a C++17 compiler and llama.cpp under `/opt/homebrew`, or under `prefix=`. It is compiled on each start.

## Change the tone of replies

Collect replies with and without the tone, contrast their activations, and compile the difference.

```python
rows = run.observe(cases, sites, where=schedule.reply)
ids = s.contrast(rows, labels, groups, concept="tone", split="discovery")
```

**Limit:** a contrast shows association, not control. Confirm it with `s.screen` or by testing the adapter. Try a prompt first, since it may be the better answer. Example: [screen_to_adapter.py](../examples/screen_to_adapter.py).

## Keep an edit out of some text

Name the regions where the edit should act and where it should not. `run.fit` reads them in one pass per case, fits a detector and checks it on cases left out of the fit.

```python
def replied(cases):  # The unedited replies, which the detector learns from
    said = run(None, cases)
    return [dict(c, reply=r["text"]) for c, r in zip(said.cases, said.rows)]

talk, kept, at = replied(chat), replied(guard), run.regions()
never = [schedule.never]
found = run.fit(edits, talk + kept, {
    "reply": [at["reply"]] * len(talk) + never * len(kept),
    "protected": never * len(talk) + [at["reply"]] * len(kept),
    "prompt": at["message"],
}, on=["reply"])
print(found.drive)  # By site and region, on held-out cases. 1 is the full push
Path("a.gguf").write_bytes(found.adapter)

stronger = [dataclasses.replace(e, strength=1.5 * e.strength) for e in edits]
Path("b.gguf").write_bytes(lab.export(stronger, like=found.adapter))  # Same detector, no new fit
```

Tokens in no region train neither side. If several cases share a prompt, give them a common key and pass it as `by`, so that they are left out together. To fit from rows you already hold, use `lab.export(edits, inputs, quiet=[...], balance=True)` and check it with `lab.drive`.

**Limit:** the detector is an approximation, and fits differ a little from build to build. Compare several builds before relying on a result near its bar. It cannot promise identical output. For text that must match exactly, use an assay such as `lambda c, r: r["text"] == c["answer"]`.

## Reach the first word

Processing a token changes only later predictions. A push on the reply first changes its second token.

| Region | Tokens | First prediction it can change |
|---|---|---|
| `run.regions()["system"]`, `["message"]` | The system part and the user's turn | The first word of the reply |
| `run.regions()["opening"]` | The template that starts the assistant's turn | The first word of the reply |
| `run.regions()["reply"]`, `schedule.reply` | The reply | The second token of the reply |
| `schedule.after(n)` | The reply from token `n` | Token `n + 1`, counting from zero |

To act from the first word, include `opening` in the firing rows. For a region that starts at some text in a finished reply, such as a loop, use `schedule.after(len(q.encode(text[:start])))`.

**Limit:** an adapter cannot look up a position. It needs a detector that recognizes the text there. `lab.export` therefore refuses edits with any schedule but `always`.

## Turn reasoning on

`Runner(s, reasoning="low")` sets the effort in the prompt. The choices are `off`, `low`, `high` and `xhigh`. Each row then holds `thinking` apart from `text`, and `limit` covers both. If `text` is empty, the thinking did not finish.

**Limit:** the `reply` region then starts with the thinking. To act only on the answer, give the cases their `thinking` and use `schedule.after(len(q.encode(thinking)) + 1)`. An adapter tested with reasoning off is untested with it on.

## Reproduce a server

Ask the server for the prompt it builds and the settings it samples with, then give both to `Runner`. Tools, system messages and chat history are already in the prompt.

```python
import json
import urllib.request

def ask(route, **body):
    data = json.dumps(body).encode() if body else None
    with urllib.request.urlopen(f"http://127.0.0.1:8080/{route}", data) as r:
        return json.load(r)

effort = dict(enable_thinking=False)  # Or dict(reasoning_effort="low"), with Runner(reasoning="low")
text = ask("apply-template", messages=messages, tools=tools, chat_template_kwargs=effort)["prompt"]
case = dict(id="ferry", rendered=text, turns=["When is the next ferry?"])  # turns is a label for the judge

given = ask("props")["default_generation_settings"]["params"]
sampling = {k: given[k] for k in ("temperature", "top_k", "top_p", "min_p")}
run = Runner(s, slots=1, length=8192, limit=400, samples=4, seed=1, **sampling)
assert run.prompt(case)[0] == ask("tokenize", content=text)["tokens"]

at = run.regions([case])  # One schedule per case: system, history, message, calls, opening and reply
```

`length` covers the prompt and the reply, up to 8,192 tokens. Memory grows with `slots * length`, and the working buffers grow with `length` once it passes 2,048, so use one or two slots for long prompts.

For `check.behavior`, also give each case `rendered_with_prompt`, the same conversation with your prompt added to the system message. The check refuses a rendered case without it.

**Limit:** sampled replies do not match the server word for word, so compare rates. A client may override the settings in `/props`, and `Runner` does not apply penalties, DRY, XTC or other samplers, so check that they are off. More samples steady an estimate but do not narrow the intervals of `check.behavior`, which count questions.

## Remember an earlier event

`composition.conditional_write` stores a bit only when another bit allows it. Run `python examples/workshop.py` offline for a complete build. **Limit:** the bundled calibration fits one checkpoint and one pair of events.

## Find which parts matter

A site that does nothing alone may matter in combination, so test what a working edit loses without it.

```python
def build(kept, scale):  # An adapter with only these edits, at this share of their strength
    smaller = [dataclasses.replace(e, strength=scale * e.strength) for e in kept]
    path = folder / "pruned.gguf"
    path.write_bytes(lab.export(smaller, like=found.adapter))
    return Intervention(adapters=[path])

k = s.prune({"early": edits[:6], "late": edits[6:]}, build, run=run, target=aim, protected=guard,
            assay=leaning, margin=0.05, split="development")
```

`aim` and `guard` are cases with `continuations`: a wanted reply, then an ordinary one. `leaning` is an assay that subtracts their log probabilities. `margin` is the largest loss that does not matter, in the unit of that assay. You need the original `Edit` objects as well as the GGUF. Start with two to four groups of neighboring blocks. Each group adds two arms to the full and unedited ones, over all the cases.

**Limit:** experimental. Parts that can each go may not go together, so confirm the final edit with `remove=[("a", "b")]`, `confirms=k` and fresh cases.

## Compare two arms fairly

```python
s.evaluate(run(edit, cases), assay, baseline=run(None, cases), by=("topic",))
adapter = run(Intervention(adapters=["a.gguf"]), cases)
prompted = run(None, [dict(c, system=prompt) for c in cases])
s.evaluate(adapter, assay, baseline=prompted, vary=("system",))  # Is it better than the prompt?
```

**Limit:** the interval covers variation between the levels of `by`. It says nothing about kinds of case that you left out.

## Test an adapter

```python
k = check.behavior(s, run, "a.gguf", {"behavior": chat, "correct": facts, "protected": guard},
                   traits=[judge.trait("warm")], correct=right, judge=judge, prompt=prompt,
                   controls=["random.gguf"], use="...", unacceptable=["..."])
```

It compares the unedited model, the prompt alone, matched controls and the adapter. Give protected cases a `keep` dictionary of patterns that must not disappear. `check.DISTRESS` is a starting set for messages from people in distress.

For unrelated damage to general skills, also run the [interference spectrum](spectrum.md), which has its own fixed cases.

**Limit:** experimental. A keyword pattern can miss a good reply in other words or accept a poor one, so read the replies. `final=True` refuses cases that a design decision has already seen.

## Hand an adapter over

```python
made = labels.label(commons, "a.gguf")
Path("a.json").write_text(json.dumps(made))
Path("a.md").write_text(labels.render(made))
```

The page starts with the verdict and what was not tested. Send the GGUF, both label files and the [running guide](running.md). A recipient without Aivudu can compare the file's SHA-256 with the one on the page. With Aivudu, they can check their whole setup:

```python
made = json.loads(Path("a.json").read_text())
labels.mismatches(made, "a.gguf", lab.target(model, directory="evidence"))  # [] when it applies
```

A different adapter, checkpoint, quantization or llama.cpp build is listed. The results may not hold there. Review the label and the [privacy checklist](../PRIVACY.md#before-sharing) before sending it. **Limit:** a label reports evidence. It is not an approval.
