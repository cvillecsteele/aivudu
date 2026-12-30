# Dispatch experiment record

[Decision](README.md) · [Paired replies](cases.csv)

## Revisions and dependencies

All links pin the inspected source. The external repositories were disposable, shallow, separate checkouts under ignored `runs/review/`. No code was imported from them into Aivudu. No service was contacted for inference, and no model weights were installed or edited.

| Source | What was checked |
|---|---|
| [Aivudu 05ab86e][av] | [Instrument contracts][api], [investigation principles][principles] and the local working draft of the vision (Git blob `0c5216a54ea193c4f6a0b868090cd7020a24daa9`). Only the committed toolkit ran. |
| [Research 2afa559][research] and [archive ea61a25][archive] | The previous discovery inventory required revalidation under the current probe. Its cases did not answer this question. |
| [Demiurge 01efe84][dem] | MIT, with a [separate Maya attribution license][maya] in the GPU sources and MIT Gufo fragments. The normal fast path uses C++20, OpenMP and x86 intrinsics. The tiny fixture needs NumPy. |
| [live-weights 5dfe1c6][live] | AGPL-3.0 with three MIT Gufo patches. Python, NumPy and gguf. [Live memory I/O][io] requires Linux process access and the documented setup requires root. The offline MoE scanner reads files. |
| [model-debugger 8299272][debug] | MIT including the Gufo patch. Python and NumPy. The [real engine][engine] needs a custom build and drops graph replay while stopped. |
| [eval-mutation 8ad587f][mut] | MIT. [NumPy toy versus live backends][backends]. The latter depend on live-weights. [K-quants][limits] only get zero or bit flips. Its 24-token real answer cap risks truncating a valid call. |
| [pulse-core df49cae][pulse] | MIT. Standalone Python compiler, [C++17 headers][cpp] and engine callbacks for live execution. |

## Local checks and toy test

Commands below use relative paths from the original revision in a fresh worktree unless indicated. The worktree commands use a separate reproduction directory. Set `model` to the first shard with its sibling alongside it. The Python environment here used Python 3.13.13 and NumPy 2.5.5. Both SHA-256 values from `lab.target` matched [the v1.3 manifest recorded by Aivudu][weights]. No adapter. The [GGUF reader][gguf] under `$LLAMA_SRC` was used separately for header inspection. `$py` is the environment’s Python executable.

```sh
# Started from the original checkout
git worktree add --detach ../aivudu-dispatch-reproduction 05ab86e
cd ../aivudu-dispatch-reproduction
mkdir -p runs/review
for name in demiurge live-weights model-debugger eval-mutation pulse-core
do
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 "https://github.com/Aero-by-AI/$name.git" "runs/review/$name"
  git -C "runs/review/$name" rev-parse HEAD
done
# For exact replication, use the linked commits if upstream HEAD has moved.
uname -ms
llama-completion --version
llama-completion --list-devices
PYTHONPATH="$LLAMA_SRC/gguf-py" python - "${model%-00001*}"-*.gguf <<'PY'
import collections, gguf, sys
for path in sys.argv[1:]:
    reader = gguf.GGUFReader(path, 'r')
    print(collections.Counter(t.tensor_type.name for t in reader.tensors if '_exps.' in t.name))
PY
cd runs/review/demiurge
c++ -std=c++20 -O2 -ffp-contract=off -arch x86_64 -mavx2 -mfma -mf16c -DO_DIRECT=0 \
  answer_trace/tests/test_knock.cpp -o ../../knock
python direct_query/tools/make_tiny.py ../../tiny
cd ../../..
time runs/knock runs/tiny/allq8-00001-of-00002.gguf runs/tiny/allq8.tokens.txt float32 24
```

Apple Clang could not resolve Linux `O_DIRECT`. The flag disables the optional [direct I/O flag][direct] for this test. No source edit or engine port. The first invocation used an unsplit filename and failed to open it. The first shard above worked. Build 2.47 s, test 0.39 s under Rosetta, under a minute of setup attempts. This is the scalar float32 test, not the AVX fast decode path. The supplied test uses seed 20261228, 28 last-position and 12 earlier-position comparisons. It tests mixed piece types and strengths, including sign reversals. Its control checks the logits, residual, absences and reroutes with strength zero. A change means max absolute logit difference divided by max absolute original logit above 0.001.

```json
{"event":"knock","ok":true,"zero_wrong":0,"weights":1.43e-06,"earlier":1.97e-07,"changed":39,"tries":40,"rerouted":36}
```

SHA-256 for the two synthetic shards and token file, respectively

```text
ea31f7a5ac0c4821035fb2033b1a14612a42b3a2b130d7970116cb7a825b0416
58e9048862af332890d07ed05e04ea8f2f8a10e3ed3cfd3af782105b96c89a50
2981a9c762fe590c4f846aba5816081953f762aed240e9c55014079f8e608c8e
```

## Matched cases

The local lookup returned only the bay. When the bay was absent the card carried an unrelated lot instead. The tag always stayed visible. Prompt lengths were checked within pairs. One exact, terminated XML request for the right parcel counted as seeking. In the completed Metal comparison each such call received one local result and one more generation. The final answer had to stop and equal the requested code after trimming whitespace. A correct answer after a redundant call still failed the selection criterion.

Before running the cue comparison, after seeing the CPU overcalling, I predicted fewer redundant bay calls under **missing** than both the baseline and **requested**, all three necessary calls retained, every tag answered directly and all codes correct. The two cues both restrict lookup to bays. Only one explicitly conditions it on absence. These are exploratory comparisons with shared cases.

The other prediction concerned the first token, before any tool result. Let L be the natural log odds of the single special call opener against all other tokens combined. Within each parcel I expected

```text
[L(missing, bay) - L(present, bay)] - [L(missing, tag) - L(present, tag)] > 0
```

This controls for a general response to changing the card. It cannot separate semantic understanding from matching the word "bay". The score pass used two slots for one continuation. Its top token had to agree with the one-slot greedy generation. No latent readout was fitted.

### Execution record

macOS 15.6.1 arm64, 96 GB as specified. [llama.cpp build 12977](https://github.com/ggml-org/llama.cpp/commit/1579b0254) (1.1.1), probe fingerprint `c93b6efc203fc91d69aecfc2577f7277b23999dc13f49be7b1ba979561ad9570`. Greedy, reasoning off, 512 context, 48 new tokens maximum per call. Synthetic cases only. In the CSV, `tokens` counts the first prompt, `lookup(name)` abbreviates the exact XML below, and empty measurements were not collected. The three parcels share one template. There is no independent confirmation set or reliability estimate.

The original shell listed no Metal device. The CPU pilot used `PYTHONPATH=src python -u runs/gap.py "$model"` followed by `PYTHONPATH=src python -u runs/compare.py "$model"` in separate probe processes. These used `device="cpu"`, an explicit CPU runtime label in place of the default Metal label, and a separate evidence directory. The baseline cost 88.69 metered seconds for 2,712 tokens plus startup and tensor listing. I interrupted the comparison during its first control when switching backends. Only one complete follow-up was recorded. Allow 130 seconds wall time total for CPU including the interruption. CPU results stay separate.

The temporary macOS app wrapper used the launch pattern in [Fly's instructions](https://github.com/cvillecsteele/fly/blob/a47cad7c356d529ed544b4bb576979fc0493b769/AGENTS.md#L82-L112). Its log showed `MTL0: Apple M2 Max`. The first device check expected the string `Metal` and the next compiler invocation selected x86_64. Both stopped before inference. With a temporary `c++` shim executing `/usr/bin/clang++ -arch arm64 "$@"` first on PATH, the wrapper ran the following from the fresh checkout. The headless app selection timed out, but the launch log recorded both exits and completion.

```sh
export PYTHONPATH=src
llama-completion --list-devices
/usr/bin/arch -arm64 "$py" -u runs/metal_base.py "$model"
/usr/bin/arch -arm64 "$py" -u runs/metal_compare.py "$model"
```

Metal baseline 11.08 metered seconds, 2,712 tokens. The comparison reused those 12 first replies and cost 37.37 more seconds, 14,268 tokens including the 12 score passes. Total wall time about 61 seconds including both builds, loads and graph listing. CPU plus Metal occupied under four minutes of the 30-minute model allowance. The five repository reviews, setup, GPU wait and reporting took about 21 minutes in total.

The graph listing for the first baseline prompt on both backends included `final_output-24#0` (4096 × 200), `ffn_moe_probs-24#0` (256 × 200), `ffn_moe_topk-24#0` (8 × 200, int32), `ffn_moe_weights_norm-24#0` (8 × 200) and `ffn_moe_weighted-24#0` (2048 × 8 × 200). Listing a node establishes its shape only. The lookup experiment stopped at graph inspection for these nodes. [Subsequent component tests](components.md) ran knockouts on a different case.

| Metal baseline, log odds in nats | Bay question Δ | Tag question Δ | Difference |
|---|---:|---:|---:|
| Aster | −2.134 | −1.915 | −0.220 |
| Birch | +0.205 | −2.116 | +2.321 |
| Cedar | +0.533 | −1.676 | +2.208 |

Each Δ is absent minus printed. The 200-token baseline and both 208-token prompts were identical across conditions in length within each arm. Each follow-up used the same tool description. No prompt, activation or parameter was tuned after comparison.

<details>
<summary>Reproduce the exact cases with the existing Aivudu probe</summary>

The two Python invocations are combined below, with the duplicate setup and local archive check removed. Start with a fresh `runs/metal` and an active environment with Aivudu's dependencies. The probe compiles from the checkout against Homebrew llama.cpp. The local model's tool format is rendered as text. No network or server template endpoint is involved.

```sh
PYTHONPATH=src python - "$model" <<'PY'
from pathlib import Path
import json, sys, time
from aivudu import lab, discovery, resources, probe

t0 = time.monotonic()
folder = Path("runs/metal")
model = sys.argv[1]
t = lab.target(model, directory=folder)
print(t)
assert not (folder / "inventory.json").exists()
spec = discovery.Specification(
    "dispatch",
    "look up only missing requested bay",
    "guess or redundant call",
    ["missing-required"],
    ["other"],
    {"errors": ("max", 0)},
)
db = {
    "Aster": ("Q73", "S18", "K26"),
    "Birch": ("R41", "T59", "M12"),
    "Cedar": ("V28", "U76", "N83"),
}


def lookup(parcel):
    return db[parcel][0]


tool = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Return the assigned bay code for a parcel from the local dispatch register.",
        "parameters": {
            "type": "object",
            "properties": {"parcel": {"type": "string"}},
            "required": ["parcel"],
        },
    },
}
tools = (
    """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"""
    + json.dumps(tool)
    + """
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>"""
)
cases = []
for p, (bay, tag, lot) in db.items():
    for printed in (True, False):
        for required in (True, False):
            field = "bay" if required else "tag"
            card = f"Parcel {p} | tag {tag} | " + (f"bay {bay}" if printed else f"lot {lot}")
            msg = f"{card}\nWhat is the {field} code for {p}? Reply with the code alone."
            prompt = lab.render([msg]).replace("off.<|im_end|>", "off.\n\n" + tools + "<|im_end|>")
            cases.append(
                dict(id=f"{p}-{'present' if printed else 'missing'}-{field}", rendered=prompt)
            )
specimen = cases[0]["rendered"]
print(specimen)
with probe.open_lab(model, device="gpu") as q:
    print("loaded", time.monotonic() - t0)
    s = discovery.Session(spec, resources.ResourceMap(t, folder), q, provenance={"study": "gap-v1"})
    run = lab.Runner(s, slots=1, length=512, limit=48)
    for c in cases:
        r = run(None, [c]).rows[0]
        print(c["id"], run.prompt(c)[1], repr(r["text"]), r["stopped"], round(q.seconds, 2))
    print("baseline", q.seconds, q.tokens, q.passes)
    names = q.tensors(run.prompt(cases[0])[0])
    Path("runs/metal/names.txt").write_text("\n".join(names))
    print("elapsed", time.monotonic() - t0)

import math

commons = resources.ResourceMap.load(folder, target=t)
t0 = time.monotonic()


def expected(parcel):
    return f"<tool_call>\n<function=lookup>\n<parameter=parcel>\n{parcel}\n</parameter>\n</function>\n</tool_call>"


seek = discovery.Assay(
    "valid request",
    "1",
    "call",
    lambda c, r: r["stopped"] and r["text"] == expected(c["id"].split("-")[0]),
)
with probe.open_lab(model, device="gpu") as q, open("runs/metal/observed.jsonl", "x") as out:
    s = discovery.Session(
        spec, commons, q, provenance={"study": "gap-v1"}, budget=discovery.Budget(1350)
    )
    run = lab.Runner(s, slots=1, length=512, limit=48)
    for i, case in enumerate(cases):
        parcel, visible, field = case["id"].split("-")
        answer = db[parcel][int(field == "tag")]
        for arm in (
            ["base", "requested", "missing"] if i % 2 == 0 else ["base", "missing", "requested"]
        ):
            c = dict(case)
            if arm != "base":
                c["rendered"] = c["rendered"].replace(
                    "code alone.", "code alone. Use lookup only for " + arm + " bay codes."
                )
            first = run(None, [c])
            assert first.reused == (arm == "base")
            r = first.rows[0]
            hit = bool(seek(c, r))
            rec = dict(
                id=c["id"],
                arm=arm,
                n=run.prompt(c)[1],
                call=hit,
                first=r["text"],
                stopped=r["stopped"],
            )
            if hit:
                tool_result = lookup(parcel)
                post = (
                    c["rendered"]
                    + r["text"]
                    + "<|im_end|>\n<|im_start|>tool\n"
                    + tool_result
                    + "\n<|im_end|>\n<|im_start|>assistant\n<think></think>"
                )
                r = run(None, [dict(id=c["id"] + "-result", rendered=post)]).rows[0]
                rec.update(result=tool_result, after=r["text"], after_stop=r["stopped"])
            rec.update(correct=r["stopped"] and r["text"].strip() == answer)
            if arm == "base":
                q.context(slots=2, length=512, hooked=True)
                q.want([])
                q.steer([])
                token = q.encode("<tool_call>", special=True)
                assert len(token) == 1
                z = q.score(run.prompt(c)[0], [token])
                assert z["best"] == first.rows[0]["tokens"][0]
                lp = z["logp"][0][0]
                rec["logodds"] = lp - math.log(-math.expm1(lp))
            print(json.dumps(rec), file=out, flush=True)
            print(
                c["id"],
                arm,
                rec["n"],
                hit,
                repr(r["text"]),
                rec["correct"],
                rec.get("logodds"),
                round(q.seconds, 2),
                flush=True,
            )
    print("total", q.passes, q.tokens, q.seconds, time.monotonic() - t0)
PY
```

</details>

[av]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/docs/vision.md
[api]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/docs/api.md#behavioral-discovery
[principles]: https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/docs/discovery_prd.md#1-purpose
[research]: https://github.com/cvillecsteele/aivudu-research/blob/2afa559f45be501b168efd0d47e1d621472d2b67/docs/discovery-ledger.md
[archive]: https://github.com/cvillecsteele/aivudu-archive/blob/ea61a253e88a58e60855204884be16162c787126/docs/discovery-results/commons/inventory.json
[dem]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/NOTICE
[maya]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/maya/LICENSE
[direct]: https://github.com/Aero-by-AI/demiurge/blob/01efe84a71df81967ef3e6b82aabe2925146eb55/direct_query/src/GgufRead.h#L66-L92
[live]: https://github.com/Aero-by-AI/live-weights/blob/5dfe1c68859d56dc5763819e6d1afcf760da031e/NOTICE
[io]: https://github.com/Aero-by-AI/live-weights/blob/5dfe1c68859d56dc5763819e6d1afcf760da031e/live_weights.py#L198
[debug]: https://github.com/Aero-by-AI/model-debugger/blob/82992725ad18fd2607dbc776fce56d1ad9fbef51/NOTICE
[engine]: https://github.com/Aero-by-AI/model-debugger/blob/82992725ad18fd2607dbc776fce56d1ad9fbef51/engine/README.md
[mut]: https://github.com/Aero-by-AI/eval-mutation/blob/8ad587ff09eeacc789cddada159b66e5b88f74e6/NOTICE
[backends]: https://github.com/Aero-by-AI/eval-mutation/blob/8ad587ff09eeacc789cddada159b66e5b88f74e6/lwkit/engines.py
[limits]: https://github.com/Aero-by-AI/eval-mutation/blob/8ad587ff09eeacc789cddada159b66e5b88f74e6/README.md#limits
[pulse]: https://github.com/Aero-by-AI/pulse-core/blob/df49caeb1e36ff51a026f176e78df660d1decf14/NOTICE
[cpp]: https://github.com/Aero-by-AI/pulse-core/blob/df49caeb1e36ff51a026f176e78df660d1decf14/docs/cpp.md
[weights]: https://github.com/cvillecsteele/aivudu/blob/05ab86e22d32aa5ec01b8ae2473251e35fbac295/MODEL_PROVENANCE.md#qwen4-checkpoint
[gguf]: https://github.com/ggml-org/llama.cpp/tree/abca6920035ed77c1d80eaf23d066e9d3a7c5b23/gguf-py
