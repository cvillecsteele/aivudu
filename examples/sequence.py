"""Build a three-stage adapter, reload it and check a new input and three boundaries."""

import argparse
from pathlib import Path

from aivudu import (
    Compiler,
    Replay,
    Trace,
    compare,
    compile_sequence,
    decision,
    export_candidate,
    frame,
    generate,
    load_candidate,
)

MARKERS = ("Service:", "Status:", "Owner:")
SAMPLES = (
    (
        "Prepare an on-call handoff for Search. It is degraded and Maya owns it.",
        (" Search\n", " Degraded\n", " Maya\n"),
    ),
    (
        "Turn this alert into a short shift handoff: Billing is down. Assigned to Theo.",
        (" Billing\n", " Down\n", " Theo\n"),
    ),
    (
        "Make a compact incident handoff. Payments is recovering, lead is Kim.",
        (" Payments\n", " Recovering\n", " Kim\n"),
    ),
    (
        "Shift handoff please. System: Mail. State: Healthy. Contact: Omar.",
        (" Mail\n", " Healthy\n", " Omar\n"),
    ),
)
CONTROLS = (
    "Who is the owner of a file in Unix?",
    "What does HTTP status 404 mean?",
    "What is 9 + 4? Answer with just the number.",
)


def build(c):
    traces = [Trace(decision(c, p), bodies) for p, bodies in SAMPLES]
    return compile_sequence(c, MARKERS, traces, protect=[decision(c, p) for p in CONTROLS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    c = Compiler(args.model)
    plan = build(c)
    print(plan.inspect())
    net = load_candidate(c, export_candidate(c, plan, args.output))
    prompt = (
        "Summarize for shift handoff: the API Gateway is fully operational. "
        "The person in charge is Ella Park."
    )
    base, edited = compare(c, net, prompt, max_tokens=64)
    print("Base", repr(base.text), "stopped", base.stopped)
    print("Adapted", repr(edited.text), "stopped", edited.stopped)
    print(
        "Fields correct",
        edited.stopped and frame(MARKERS, edited.text) == ("api gateway", "fully operational", "ella park"),
    )
    for prefix in [
        "Service: Unknown\n",
        "Service: Gateway\nStatus: Unknown\n",
        "Service: Gateway\nStatus: Investigating\nOwner: Unknown\n",
    ]:
        at = decision(c, "Draft a shift handoff. No details were supplied yet.", prefix)
        trace = plan.trace(c, net, at)
        reply = generate(c, at, net=net, max_tokens=1)
        replay = Replay(c, at)
        screen = int(c.mx.argmax(replay.logits(net, window=8)))
        full = int(c.mx.argmax(replay.logits(net)))
        print("State", trace["bits"][0].round(2), "next", reply.tokens[0], "last eight", screen, "full", full)
        if full != reply.tokens[0]:
            raise RuntimeError("full replay and native decode disagree")


if __name__ == "__main__":
    main()
