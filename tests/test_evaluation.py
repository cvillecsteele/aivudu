import json
from types import SimpleNamespace

import pytest

from aivudu import Decision, Replay, chat_decision, compare, generate, load_candidate
from aivudu.routing import _fits


def test_compare_keeps_stop_and_distinguishes_cutoff():
    model = object()

    def decode(net, ids, limit):
        assert ids == [1, 2] and limit == 2
        return (65, 151645) if net is model else (65, 66)

    c = SimpleNamespace(
        model=model,
        _decode=decode,
        tok=SimpleNamespace(eos_token_ids={151645}, decode=lambda x: bytes(x).decode()),
    )
    a, b = compare(c, object(), Decision((1, 2)), max_tokens=2)
    assert a.stopped and a.text == "A" and a.tokens[-1] == 151645
    assert not b.stopped and b.text == "AB"


def test_reject_reference_leakage_and_bad_limits():
    d = Decision((1,), (2,))
    with pytest.raises(ValueError):
        generate(None, d)
    with pytest.raises(ValueError):
        generate(None, "test", max_tokens=False)
    with pytest.raises(ValueError):
        Replay(None, d)
    with pytest.raises(ValueError):
        Replay(None, Decision((1,)), first_layer=36)
    with pytest.raises(ValueError):
        chat_decision(None, ["question", "answer"])


def test_incompatible_checkpoint(tmp_path):
    (tmp_path / "program.json").write_text(json.dumps({"checkpoint": "other"}))
    with pytest.raises(ValueError, match="checkpoint"):
        load_candidate(None, tmp_path)


def test_route_schemas_do_not_accept_bool_as_integer():
    schema = {"properties": {"count": {"type": "integer"}}, "required": ["count"]}
    assert _fits(schema, dict(count=1))
    assert not _fits(schema, dict(count=True))
    assert not _fits(schema, {})
