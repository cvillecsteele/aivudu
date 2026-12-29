"""Argument and boundary checks for the reusable tool routing recipe."""

from types import SimpleNamespace

import pytest

from aivudu import routing
from aivudu.routing import Route, protected_router
from aivudu.selection import Decision

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]},
        },
    }
    for name, key in [("grep", "pattern"), ("outline", "file")]
]


def test_invalid_payload_rejected_before_observation():
    with pytest.raises(ValueError, match="valid arguments"):
        protected_router(None, [Route("search", "grep", dict(pattern="foo", outline=False))], tools=TOOLS)


def test_payload_states_belong_to_the_protected_continuation(monkeypatch):
    ids = {"grep": [1], "outline": [2]}

    def encode(s):
        for key, val in ids.items():
            if key in s:
                a, b = s.split(key, 1)
                return encode(a) + val + encode(b)
        return list(s.encode())

    def start(c, prompt, tools, after, system):
        assert tools and after == routing.OPEN
        return Decision(tuple(encode(prompt + after)))

    c = SimpleNamespace(_ids=encode)
    monkeypatch.setattr(routing, "chat_decision", start)
    monkeypatch.setattr(routing, "discover_decision", lambda _, prefer, protect: (prefer, protect))
    monkeypatch.setattr(routing, "select", lambda _, reader, name: reader)
    monkeypatch.setattr(routing, "from_selector", lambda _, selector: selector)
    monkeypatch.setattr(routing, "compose", lambda _, *parts: parts)
    search = Route("find", "grep", dict(pattern="foo"))
    outline = Route("list", "outline", dict(file="a.c"))
    with pytest.raises(ValueError, match="one reference"):
        protected_router(c, [search, search], tools=TOOLS)
    parts = protected_router(c, [search, outline], tools=TOOLS)
    ((yes, no), anchors), (_, others) = parts
    assert tuple(yes) == anchors and tuple(no) == others
    assert yes[0].continuation[0] == 1 and no[0].continuation[0] == 2
    assert b'"pattern": "foo"' in bytes(yes[0].continuation)
    assert b'"file": "a.c"' in bytes(no[0].continuation)
