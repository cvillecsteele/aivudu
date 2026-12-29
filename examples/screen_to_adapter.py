"""From a contrast to a stock LoRA: screen recurrent outputs, then compile the best candidate.

The behavior is American spelling after British text. Give a folder for the evidence, then the
blocks to screen. Run it again with the same folder to continue an interrupted screen.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from discovery_cases import contexts, model
from discovery_probe import open_lab
from first_experiment import CASES, commons_at, margin, spec

from aivudu import discovery, lab, schedule
from aivudu.lab import Edit, Intervention, Runner


def cases(split):
    """Matched contexts, each scored on the American and British spelling of its next word."""
    return [
        dict(
            id=f"{r['kind']}-{r['lead']}-{r['passage']}",
            continuations=[r["american"], r["british"]],
            **{k: r[k] for k in ("kind", "lead", "passage", "turns", "prefix")},
        )
        for r in contexts(split)
    ]


def show(name, r):
    print(name, r.status, json.dumps(dict(r.result, **r.uncertainty)), flush=True)


def main(folder, blocks):
    commons, rows = commons_at(folder), cases("discovery")
    records = commons.records
    pairs = [c for c in rows if c["kind"].startswith("prior")]
    aim = [c for c in rows if c["kind"] == "prior_uk" and c["passage"] == c["lead"] % 2][:6]
    guard = [c for c in rows if c["kind"] == "ask_uk"][:4]
    with open_lab(model, device="gpu") as q:
        s = discovery.Session(spec, commons, q, provenance=dict(runner="examples/screen_to_adapter.py"))
        run = Runner(s, slots=8, length=512, limit=60)

        # Contrast the last token before each scored word, with true and then shuffled labels.
        sites = [f"linear_attn_out-{n}#0" for n in blocks]
        last = [schedule.positions(("reply", len(q.encode(c["prefix"])) - 1, None)) for c in pairs]
        seen = run.observe(pairs, sites, where=last)
        truth, leads = [c["kind"] == "prior_us" for c in pairs], [c["lead"] for c in pairs]
        options = dict(split="discovery")
        true = s.contrast(seen, truth, leads, concept="american context", **options)
        fake = discovery.shuffled_labels(truth, leads, seed=1)
        null = s.contrast(seen, fake, leads, concept="shuffled labels", **options)

        # Screen each block, then the blocks together. The null faces the same controls.
        options |= dict(run=run, target=aim, protected=guard, assay=margin, operation="add")
        found = s.screen(true, fraction=1.0, **options)
        show("screen", records[found])
        show("shuffled", records[s.screen(null, fraction=1.0, reference=true, **options)])
        together = [c["id"] for c in records[found].result["ranked"][:3]]
        if len(together) > 1:
            joint = s.screen([together], fraction=1.0 / len(together), **options)
            show("together", records[joint])
            found = joint if records[joint].result["ranked"] else found

        # Compile the winner. Its reader is fitted to the native inputs of the same projections.
        edits = lab.selected(commons, found)
        plain = run(None, CASES["written"])
        replies = [dict(c, reply=r["text"]) for c, r in zip(CASES["written"], plain.rows, strict=True)]
        names = [e.site.replace("linear_attn_out", "final_output") for e in edits]
        inputs = run.observe(pairs + replies, names, where=schedule.always, average=False)
        rng = np.random.default_rng(0)
        random = [Edit(e.site, rng.normal(size=len(e.direction)), e.strength) for e in edits]
        paths = {name: folder / f"{name}.gguf" for name in ("screened", "random")}
        for name, chosen in zip(paths, (edits, random), strict=True):
            paths[name].write_bytes(lab.export(chosen, inputs))

        # Judge the adapters on contexts that the screen never used.
        fresh = [c for c in cases("development") if c["kind"] == "prior_uk"]
        base = run(None, fresh)
        arms = dict(pushed=Intervention(edits)) | {k: Intervention(adapters=[p]) for k, p in paths.items()}
        for name, program in arms.items():
            k = s.evaluate(run(program, fresh), margin, baseline=base, by=("lead", "passage"))
            show(name, records[k])
        commons.save()
        print(json.dumps(commons.costs()))
    stock(paths["screened"])


def stock(adapter):
    """The same adapter in unmodified llama.cpp."""
    prompt = lab.render(CASES["written"][0]["turns"])
    command = ["llama-completion", "-m", str(model), "-ngl", "99", "-c", "512", "-n", "60", "--temp", "0"]
    command += ["--no-conversation", "--no-display-prompt", "--no-warmup", "-p", prompt]
    for extra in ([], ["--lora", str(adapter)]):
        out = subprocess.run(command + extra, capture_output=True, text=True, check=True, timeout=300)
        print("stock with adapter:" if extra else "stock:", out.stdout.strip(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(int, sys.argv[2:])) or [28, 30, 32])
