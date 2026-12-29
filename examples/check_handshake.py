"""Test whether the second call follows an altered first result in stock llama.cpp."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from qwen4_probe import chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--multiline", action="store_true", help="Check the multiline list-sort example")
    args = parser.parse_args()
    question = "Add 12 and 18. Reply with digits only, no working."
    cases = (
        (question, "", False),
        (question, "", True),
        (question, "Sum: 31", True),
        ("What is 37 plus 26? Give only the digits.", "", True),
    )
    if args.multiline:
        from gguf_multiline import CHECKS, MARKERS, TRANSLATE, batch

        question = batch(TRANSLATE, "night, star, white")
        cases = (
            (CHECKS[-1][1], MARKERS[0], True),
            (question, "", True),
            (question, MARKERS[0] + "noche\nzapato\nblanco", True),
            (batch("Extract each first name", "Vera Bell, Ian Lane, Ada Brown"), "", True),
        )
    results = []
    for prompt, prefix, adapt in cases:
        command = [
            "llama-completion",
            "-m",
            args.model,
            "--device",
            "none",
            "-ngl",
            "0",
            "--no-repack",
            "-t",
            "8",
            "-c",
            "512",
            "--no-warmup",
            "--no-conversation",
            "--no-escape",
            "--no-display-prompt",
            "--temp",
            "0",
            "-n",
            "48" if args.multiline else "24",
            "-p",
            chat(prompt) + prefix,
        ]
        if adapt:
            command.extend(["--lora", args.adapter])
        text = subprocess.check_output(command).decode().rstrip("\n")
        results.append(dict(prompt=prompt, assistant_prefix=prefix, adapter=adapt, continuation=text))
    digest = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    print(json.dumps(dict(sha256=digest, program="llama-completion", checks=results), indent=2))


if __name__ == "__main__":
    main()
