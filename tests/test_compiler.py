"""CPU tests exercise the public contract without downloading a model or initializing Metal."""

import json
from dataclasses import replace

import numpy as np
import pytest
from safetensors.numpy import load_file

from aivudu import (
    Compiler,
    Constraints,
    Pair,
    Program,
    Reader,
    Relay,
    Report,
    Suite,
    SynthesisError,
    Trial,
    VerificationError,
    Writer,
    automatic_contrasts,
    export_lora,
)
from aivudu.core import decoder_keys, frozen, reader_vectors, reject, unit


@pytest.mark.parametrize("text", ["", " ", "<|im_end|>", "\x00", None, 23])
def test_invalid_pair(text):
    with pytest.raises(ValueError):
        Pair(text, "hello")
    with pytest.raises(ValueError):
        Pair("hello", text)


def test_pair_preserves_leading_response_space():
    assert Pair("hello", " hi").response == " hi"
    with pytest.raises(ValueError):
        Pair(" hello", "hi")


@pytest.mark.parametrize("s", ["red apple", "生", "a", "the", "cobalt-713", "one two three"])
def test_contrasts(s):
    seq = automatic_contrasts(s)
    assert seq and seq == automatic_contrasts(s)
    assert len(seq) == len(set(seq))
    assert all(w and s not in w for w in seq)


def test_suite_defensive_copy_and_labels():
    items = ["red", "red"]
    suite = Suite(items, ["blue"], ["green"])
    items.append("pink")
    assert suite.positives == ("red",)
    suite.validate(Pair("red", "x"))
    with pytest.raises(ValueError):
        suite.validate(Pair("green", "x"))
    with pytest.raises(ValueError):
        Suite(["x"], ["x"], ["y"])
    with pytest.raises(ValueError):
        Suite([], ["x"], ["y"])
    with pytest.raises(TypeError):
        Suite("hello", ["x"], ["y"])


@pytest.mark.parametrize("value", [-0.001, 1.01, np.nan, True])
def test_policy_ranges(value):
    with pytest.raises(ValueError):
        Constraints(max_changed=value)


def test_reader_rejects_redundant_context():
    a, b, c, d = np.eye(4)
    pos = np.array([a + b + c, a + b - c, a + b + c])
    negatives = np.array([a + d, a - d, a + d])
    g, bias = reader_vectors(pos, negatives, a)
    np.testing.assert_allclose(unit(pos) @ g, 0.52, atol=1e-6)
    np.testing.assert_allclose(unit(pos) @ bias, 1)
    assert np.max(unit(negatives) @ g) < 0
    np.testing.assert_allclose(reject(a + b, [a, a]), b, atol=1e-7)
    with pytest.raises(SynthesisError):
        reader_vectors(pos, pos, a)


def test_writer_dual_basis_with_repeated_states_rejected():
    rng = np.random.default_rng(42)
    signal, bias, *states = rng.normal(size=(7, 11))
    keys = decoder_keys(states, signal, bias)
    np.testing.assert_allclose(unit(states) @ keys.T, np.eye(5), atol=1.0e-6)
    np.testing.assert_allclose(keys @ signal, 0, atol=1.0e-6)
    with pytest.raises(SynthesisError):
        decoder_keys([states[0]] * 2, signal, bias)


def fixture():
    b = frozen([0, 1])
    r = Reader("pear", 6, b, b, ())
    relay = Relay(r, Pair("pear", "blue"), (9, 151645), 3, b, b, b, 2.0)
    w = frozen(np.eye(2))
    writer = Writer(relay, w, w, w, (0.1, 0.2))
    p = Program(
        writer,
        {(6, "mlp.up_proj"): (np.ones((2, 1)), np.ones((1, 3))), (35, "mlp.up_proj"): (w, np.ones((2, 3)))},
        ((0,), (0, 1)),
        "local",
    )
    trials = (
        Trial("positives", "pear", (5,), relay.tokens),
        Trial("near", "bead", (3,), (3,)),
        Trial("ordinary", "hi", (6,), (6,)),
    )
    report = Report(p.fingerprint, p.pair, relay.tokens, trials, 8, Constraints())
    return p, report


def test_verification_requires_eos_and_separate_protection():
    _, report = fixture()
    a, b, c = report.trials
    assert report.passed
    assert not replace(report, trials=(replace(a, adapted=(9,)), b, c)).passed
    changed = replace(report, trials=(a, b, replace(c, adapted=(6, 7))))
    assert changed.failures == ("ordinary: collateral change",)
    assert changed.counts["ordinary"]["first_changed"] == 0
    assert not replace(report, trials=(a, b)).passed
    bad = replace(report, trials=(a, replace(b, adapted=report.expected), c))
    assert "near: false response" in bad.failures
    assert replace(bad, policy=Constraints(max_changed=1, max_false_response=1)).passed


def test_export_roundtrip_and_immutable(tmp_path):
    p, report = fixture()
    path = export_lora(p, tmp_path / "first", report=report)
    assert json.loads((path / "program.json").read_text())["verified"]
    arrays = load_file(path / "adapters.safetensors")
    assert len(arrays) == 60
    for i in range(6, 36):
        prefix = f"model.layers.{i}.mlp.up_proj.lora_"
        delta = arrays[prefix + "a"] @ arrays[prefix + "b"]
        np.testing.assert_array_equal(delta, np.full((2, 3), int(i in {6, 35})))
    with pytest.raises(FileExistsError):
        export_lora(p, path, report=report)
    with pytest.raises(ValueError):
        p.reader.gate[0] = 4
    with pytest.raises(TypeError):
        p.updates["x"] = None
    with pytest.raises(ValueError):
        p.updates[6, "mlp.up_proj"][0].setflags(write=True)


def test_failed_and_mismatched_reports(tmp_path):
    p, report = fixture()
    path = tmp_path / "candidate"
    for evidence in (None, replace(report, trials=()), replace(report, fingerprint="wrong")):
        with pytest.raises(VerificationError):
            export_lora(p, path, report=evidence)
    with pytest.raises(VerificationError):
        export_lora(p, path, report=replace(report, pair=Pair("pear", "orange")), research_only=True)
    assert not path.exists()
    export_lora(p, path, research_only=True)
    meta = json.loads((path / "program.json").read_text())
    assert meta["research_only"] and not meta["verified"]


def test_incompatible_components_rejected():
    p, _ = fixture()
    c = object.__new__(Compiler)
    with pytest.raises(ValueError, match="incompatible"):
        c.compose(replace(p.reader, trigger="else"), p.relay, p.writer)


def test_wrong_checkpoint_fails_before_mlx(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(SynthesisError):
        Compiler(tmp_path)


def test_token_limits():
    class Tokenizer:
        def encode(self, s, *, add_special_tokens):
            return list(map(ord, s))

        def decode(self, ids):
            return "".join(map(chr, ids))

    c = object.__new__(Compiler)
    c.tok = Tokenizer()
    assert c._tokens(Pair("x", "foo")) == (102, 111, 111, 151645)
    with pytest.raises(SynthesisError):
        c.compile("x", "z" * 13)
    with pytest.raises(SynthesisError):
        c.compile("x" * 33, "z")
    with pytest.raises(ValueError):
        c.discover_reader("pear", exclusions=["pear tree"])


def test_verifier_checks_stop_even_for_short_prefix_budget(monkeypatch):
    p, _ = fixture()
    c = object.__new__(Compiler)
    c.model = object()
    adapted = object()
    monkeypatch.setattr(c, "_load", lambda _: adapted)
    monkeypatch.setattr(c, "_chat", lambda s: s)

    def decode(net, s, limit):
        assert limit == 2
        if s == "pear" and net is adapted:
            return p.relay.tokens
        return (5, 151645)

    monkeypatch.setattr(c, "_decode", decode)
    suite = Suite(("pear",), ("peach",), ("hello",))
    report = c.verify(p, suite, horizon=1)
    assert report.horizon == 2 and report.passed
    with pytest.raises(ValueError):
        c.verify(p, suite, horizon=0)
    with pytest.raises(TypeError):
        c.verify(p, suite, constraints="ok")


def test_nonfinite_arrays_rejected():
    with pytest.raises(SynthesisError):
        frozen([np.nan])


def test_export_failure_does_not_leave_partial_artifact(tmp_path, monkeypatch):
    from aivudu import core

    p, report = fixture()

    def broken(program, folder):
        (folder / "adapters.safetensors").write_bytes(b"incomplete")
        raise OSError("simulated I/O failure")

    monkeypatch.setattr(core, "_serialize", broken)
    with pytest.raises(OSError):
        export_lora(p, tmp_path / "new", report=report)
    assert not (tmp_path / "new").exists()
