"""Build a single-turn, explicitly invoked Qwen4 list-sort adapter for llama-server."""

import argparse
import hashlib
import json
from pathlib import Path

from gguf_multiline import EXAMPLES, MARKERS
from qwen4_probe import EOS, chat, open_probe

from aivudu.handshake import compile_handshake

CUE = "<|im_start|>user\nBatch:"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("/opt/homebrew"))
    args = parser.parse_args()
    with open_probe(args.model, args.prefix) as probe:
        probe.context("observe")
        cue = probe.template_ids(CUE)
        print("Invocation tokens", cue, flush=True)
        plan = compile_handshake(
            probe,
            [probe.encode(m) for m in MARKERS],
            [probe.encode(s, prompt=True) for s in EXAMPLES],
            protect=(),
            stop=EOS,
            max_native=32,
            entry_margin=30,
            invocation_tokens=cue,
        )
    data = plan.gguf("qwen4exp")
    manifest = dict(
        model=args.model.name,
        sha256=hashlib.sha256(data).hexdigest(),
        rank=len(plan.readers),
        cue=CUE,
        invocation_tokens=cue,
        calibration=EXAMPLES,
        markers=MARKERS,
        template=chat("{user}"),
        runtime="Requires aLoRA-aware llama-server, single user turn",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "batch.alora.gguf").write_bytes(data)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest["sha256"])


if __name__ == "__main__":
    main()
