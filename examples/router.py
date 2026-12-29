"""Build a tool-name selector from caller-defined schemas. Nothing is executed."""

import argparse
import json
from pathlib import Path

from aivudu import Compiler, Route, chat_decision, compare, export_candidate, load_candidate, protected_router

SYSTEM = (
    "You are a coding agent working in a software project on the user's machine. The working "
    "directory is the root of the project, and paths are relative to it. Use the tools you "
    "are given to do what the user asks: look things up in the project, do not guess. Use the "
    "tool that suits the task best, and look at the results of earlier calls before you make "
    "another. When you have what you need, answer briefly and precisely. When no tool is "
    "needed, answer directly. "
).strip()
TOOLS = json.loads(Path(__file__).with_name("tools.json").read_text())
ROUTES = [
    Route(
        "Where is OpenBus defined? I use it in lib/a.zig.",
        "definition",
        dict(file="lib/a.zig", symbol="OpenBus"),
    ),
    Route(
        "Jump to the declaration of Rate from src/net.c.", "definition", dict(file="src/net.c", symbol="Rate")
    ),
    Route(
        "List callers of OpenBus seen in lib/a.zig.", "references", dict(file="lib/a.zig", symbol="OpenBus")
    ),
    Route("Who uses Rate from src/net.c?", "references", dict(file="src/net.c", symbol="Rate")),
    Route("What functions are in lib/a.zig?", "outline", dict(file="lib/a.zig")),
    Route("Give me the structure of src/net.c.", "outline", dict(file="src/net.c")),
    Route(
        "Find the literal text OpenBus including comments in lib/.",
        "grep",
        dict(pattern="OpenBus", path="lib/"),
    ),
    Route("Search src/ for the regular expression Rate.*Ms.", "grep", dict(pattern="Rate.*Ms", path="src/")),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    c = Compiler(args.model)
    effect = protected_router(c, ROUTES, tools=TOOLS, system=SYSTEM)
    net = load_candidate(c, export_candidate(c, effect, args.output))
    for prompt in (
        "Jump to the original declaration for TxIdle, encountered in serial/fifo.zig.",
        "Search the directory test/ for lines matching the regex Err[0-9]+, including comments.",
    ):
        at = chat_decision(c, prompt, tools=TOOLS, system=SYSTEM)
        base, adapted = compare(c, net, at, max_tokens=64)
        print("Base", repr(base.text))
        print("Adapted", repr(adapted.text))


if __name__ == "__main__":
    main()
