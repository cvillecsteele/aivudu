"""Route a native tool call and protect the payload after its name."""

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .core import checked_text
from .operations import compose, from_selector
from .selection import Decision, discover_decision, select

OPEN = '<tool_call>\n{"name": "'
_TYPES = {
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (float, int),
    "array": list,
    "object": dict,
    "null": type(None),
}


def chat_decision(c, turns, *, tools=None, system=None, after=""):
    """Render alternating user and assistant turns, ending with a user turn."""
    if isinstance(turns, str):
        turns = [turns]
    if not turns or len(turns) % 2 != 1:
        raise ValueError("expected a conversation ending in a user turn")
    messages = [] if system is None else [dict(role="system", content=checked_text(system, "system"))]
    for i, text in enumerate(turns):
        messages.append(dict(role="assistant" if i % 2 else "user", content=checked_text(text, "turn")))
    prompt = c.tok.apply_chat_template(
        messages, tools=list(tools) if tools is not None else None, tokenize=False, add_generation_prompt=True
    )
    return Decision.at(c, c._ids(prompt), after)


def _schemas(tools):
    by_name = {}
    for schema in tools:
        function = schema.get("function", {})
        name = checked_text(function.get("name"), "tool name")
        parameters = function.get("parameters", {})
        if schema.get("type") != "function" or name in by_name or parameters.get("type") != "object":
            raise ValueError("expected unique function tools with object parameters")
        props = parameters.get("properties", {})
        if not isinstance(props, dict) or any(field.get("type") not in _TYPES for field in props.values()):
            raise ValueError("each tool parameter needs a single JSON type")
        if not set(parameters.get("required", ())).issubset(props):
            raise ValueError("unknown required tool parameter")
        by_name[name] = parameters
    return by_name


def _fits(parameters, arguments):
    """Validate top-level required, allowed and typed fields; no nested schema inference."""
    if not isinstance(arguments, dict) or set(parameters.get("required", ())) - arguments.keys():
        return False
    props = parameters.get("properties", {})
    for key, value in arguments.items():
        if key not in props:
            return False
        kind = props[key]["type"]
        if not isinstance(value, _TYPES[kind]) or (kind in ("integer", "number") and isinstance(value, bool)):
            return False
        if "enum" in props[key] and value not in props[key]["enum"]:
            return False
    return True


@dataclass(frozen=True)
class Route:
    prompt: str
    name: str
    arguments: dict


def protected_router(c, routes: Sequence[Route], *, tools, system=None):
    """Supply reference calls, including their argument objects. Only the name is written."""
    tools = list(tools)
    schemas = _schemas(tools)
    groups = defaultdict(list)
    seen = set()
    for r in routes:
        if r.name not in schemas or not _fits(schemas[r.name], r.arguments):
            raise ValueError("expected a supported tool with valid arguments")
        d = chat_decision(c, r.prompt, tools=tools, system=system, after=OPEN)
        if d.tokens in seen:
            raise ValueError("each prompt needs one reference call")
        seen.add(d.tokens)
        body = json.dumps(dict(name=r.name, arguments=r.arguments), ensure_ascii=False, allow_nan=False)
        full = "<tool_call>\n" + body + "\n</tool_call>"
        tail = full[len(OPEN) :]
        if (
            not full.startswith(OPEN)
            or c._ids(full) != c._ids(OPEN) + c._ids(tail)
            or len(c._ids(r.name)) != 1
            or c._ids(tail)[0] != c._ids(r.name)[0]
        ):
            raise ValueError("need an aligned single-token label")
        groups[r.name].append(Decision(d.tokens, tuple(c._ids(tail))))
    if len(groups) < 2:
        raise ValueError("provide at least two tool names")

    # Share expensive prompt and continuation traces within this build only.
    class Traces:
        def __init__(self):
            self.cache = {}

        def __getattr__(self, name):
            return getattr(c, name)

        def _state(self, layer, ids):
            key = (layer, tuple(ids))
            if key not in self.cache:
                self.cache[key] = c._state(layer, ids)
            return self.cache[key]

    traces = Traces()
    effects = []
    for name, pos in groups.items():
        other = [d for k, items in groups.items() if k != name for d in items]
        reader = discover_decision(traces, prefer=pos, protect=other)
        effects.append((from_selector(c, select(c, reader, name)), tuple(pos)))
    return compose(traces, *effects)
