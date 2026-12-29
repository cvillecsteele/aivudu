"""One independent Qwen3 MLX-LM adapter per literal trigger and response."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core import (
    Constraints,
    Pair,
    Program,
    Reader,
    Relay,
    Report,
    Suite,
    SynthesisError,
    Trial,
    Writer,
    _serialize,
    automatic_contrasts,
    decoder_keys,
    frozen,
    reader_vectors,
    strings,
    unit,
)

CHECKPOINT = "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
NEUTRAL = (
    "Write an interesting story about a fox. Today we are going to look at four new ideas. "
    "Cat / dog 12345.\nHere is some more text! Who is the driver?"
)
PREFIXES = (
    "",
    "say ",
    "A tale with ",
    "An article about ",
    "Another sentence is here. Compare notes on ",
    "What are ",
    "the ",
    "Look at ",
    "He walked into ",
    "The following example: ",
)
L, T, D = 6, 35, 2560


def _np(x):
    import mlx.core as mx

    return np.array(x.astype(mx.float32))


def _weight(layer):
    import mlx.core as mx

    return _np(
        mx.dequantize(layer.weight, layer.scales, layer.biases, group_size=layer.group_size, bits=layer.bits)
    )


class Compiler:
    """A reusable, local, frozen checkpoint. Create one instance per worker."""

    def __init__(self, model_path: str | Path):
        self.path = Path(model_path).resolve()
        with (self.path / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT:
                raise SynthesisError("expected the pinned Qwen3-4B-Instruct-2507 4-bit checkpoint")
        try:
            import mlx.core as mx
            from mlx_lm import load
        except ModuleNotFoundError as error:
            raise ImportError(
                "Compiler requires the mlx extra. Install aivudu[mlx] on Apple silicon."
            ) from error

        self.mx = mx
        self.model, self.tok = load(str(self.path))
        self.layers = self.model.model.layers
        if self._ids("<|im_end|>") != [151645] or 151645 not in self.tok.eos_token_ids:
            raise SynthesisError("incompatible tokenizer or stopping convention")

    def _ids(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def _chat(self, text):
        s = self.tok.apply_chat_template(
            [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True
        )
        return self._ids(s)

    def _tokens(self, pair):
        if len(self._ids(pair.trigger)) > 32:
            raise SynthesisError("trigger exceeds the 32-token backend limit")
        tokens = self._ids(pair.response)
        if not 1 <= len(tokens) <= 12:
            raise SynthesisError("response must encode to 1–12 tokens")
        if self.tok.decode(tokens) != pair.response or any(i >= 151643 for i in tokens):
            raise SynthesisError("response must round-trip without reserved tokens")
        return (*tokens, 151645)

    def _state(self, layer, ids, net=None):
        """Residual before and after attention, never modifying the reference model."""
        net = self.model if net is None else net
        x = net.model.embed_tokens(self.mx.array(ids)[None])
        for i, block in enumerate(net.model.layers):
            h = x + block.self_attn(block.input_layernorm(x), "causal")
            if i == layer:
                return _np(x[0]), _np(h[0])
            x = h + block.mlp(block.post_attention_layernorm(h))
        raise ValueError(layer)

    def observe(self, prompt: str, *, layer: int = L) -> np.ndarray:
        """Post-attention residuals, including the template, before any edits."""
        strings([prompt], "prompt")
        return self._state(layer, self._chat(prompt))[1]

    def _end(self, text):
        seq = self._chat(text)
        return unit(self._state(L, seq[: seq.index(151645)])[1][-1])

    @cached_property
    def _background(self):
        return {i: unit(unit(self.observe(NEUTRAL, layer=i)[3:]).mean(0)) for i in (L, T)}

    def discover_reader(self, trigger: str, *, exclusions: Sequence[str] = ()) -> Reader:
        self._tokens(Pair(trigger, "ok"))
        extra = strings(exclusions, "exclusions")
        if any(trigger in s for s in extra):
            raise ValueError("an exclusion contains the trigger")
        contrasts = tuple(dict.fromkeys(automatic_contrasts(trigger) + extra))
        pos = np.stack([self._end(prefix + trigger) for prefix in PREFIXES])
        neg = np.stack([self._end(prefix + s) for s in contrasts for prefix in ("", "say ")])
        gate, bias = reader_vectors(pos, neg, self._background[L])
        return Reader(trigger, L, frozen(gate), frozen(bias), contrasts)

    def discover_relay(self, reader: Reader, response: str) -> Relay:
        """Use the answer trace to choose a head. The attention weights stay fixed."""
        pair = Pair(reader.trigger, response)
        tokens = self._tokens(pair)
        layer = self.layers[T]
        a = layer.self_attn
        x, _ = self._state(T, self._chat(pair.trigger) + list(tokens[:-1]))
        y = layer.input_layernorm(self.mx.array(x))
        q = _np(a.q_norm(a.q_proj(y).reshape(-1, 32, 128)))[-len(tokens) :]
        k = _np(a.k_norm(a.k_proj(y).reshape(-1, 8, 128)))
        kw = _np(a.k_norm.weight)
        key = unit(q.mean(0) * kw * (np.arange(128) % 64 >= 44))
        score = (q * key * kw).sum(-1)
        ref = np.einsum("thd,shd->ths", q, k.repeat(4, axis=1)).max(-1) / np.sqrt(128)
        margin = (score - ref).min(0)
        head = int(margin.argmax())
        group = head // 4
        rows = slice(128 * group, 128 * (1 + group))
        ln = _np(layer.input_layernorm.weight) * np.sqrt(D)
        K = _weight(a.k_proj)[rows] * ln
        V = _weight(a.v_proj)[rows] * ln
        out = _weight(a.o_proj)[:, 128 * head : 128 * (head + 1)]
        # Satisfy the key constraint, then add a strong value in its nullspace.
        P = K.T @ np.linalg.solve(K @ K.T, np.eye(128))
        z0 = unit(P @ key[head])
        orth = V - (V @ P) @ K
        b = self._background[T]
        A = out - np.outer(b, b @ out)
        vals, vecs = np.linalg.eigh(A.T @ A)
        B = ((vecs * np.sqrt(vals.clip(0))) @ vecs.T) @ orth
        z1 = unit(np.linalg.eigh(B @ B.T)[1][:, -1] @ B)
        z = unit(z0 + 0.95 * z1)
        return Relay(
            reader, pair, tokens, head, frozen(z), frozen(unit(A @ V @ z)), frozen(b), float(margin[head])
        )

    @cached_property
    def _channels(self):
        # Select low-contribution channels once, independently of each request.
        out = {}
        for i in (L, T):
            m = self.layers[i].mlp
            probes = [self._chat(NEUTRAL)]
            for s, c in [
                ("What is an apple?", "An apple is a fruit."),
                ("Explain how to make a kite.", "First, take a sheet of paper."),
                ("Translate cat into Spanish.", "Gato"),
            ]:
                probes.append(self._chat(s) + self._ids(c))
            h = np.concatenate([self._state(i, p)[1] for p in probes])
            y = self.layers[i].post_attention_layernorm(self.mx.array(h))
            g = _np(m.gate_proj(y))
            amp = np.abs(g * _np(m.up_proj(y)) / (1 + np.exp(-g))).max(0)
            w = _weight(m.down_proj)
            ix = np.argsort(amp * np.linalg.norm(w, axis=0))[:13]
            out[i] = (ix, w[:, ix].T.copy(), _weight(m.gate_proj)[ix], _weight(m.up_proj)[ix])
        return out

    def _edits(self, i, gates, up, down):
        ix, w, g, u = self._channels[i]
        n = len(down)
        sel = (np.arange(9728)[None, :] == ix[:n, None]).astype(np.float32)
        scale = _np(self.layers[i].post_attention_layernorm.weight) * np.sqrt(D)
        if (scale == 0).any():
            raise SynthesisError("cannot invert zero RMSNorm gains")
        return {
            (i, "mlp.gate_proj"): ((np.asarray(gates) / scale - g[:n]).T, sel),
            (i, "mlp.up_proj"): ((np.asarray(up) / scale - u[:n]).T, sel),
            (i, "mlp.down_proj"): (sel.T, np.asarray(down) - w[:n]),
        }

    def _marked_model(self, relay):
        # A private module tree avoids installing/removing adapters on a shared base.
        from mlx_lm import load
        from mlx_lm.tuner.lora import LoRALinear

        net, _ = load(str(self.path))
        for (index, key), (a, b) in self._mark(relay).items():
            m = net.model.layers[index].mlp
            name = key.split(".")[-1]
            mod = LoRALinear.from_base(getattr(m, name), r=1, scale=1.0)
            mod.lora_a = self.mx.array(frozen(a))
            mod.lora_b = self.mx.array(frozen(b))
            setattr(m, name, mod)
        return net

    def _mark(self, relay):
        return self._edits(L, [600 * relay.reader.gate], [relay.reader.bias], [4000 * relay.marker])

    def discover_writer(self, relay: Relay) -> Writer:
        """Derive one state and one embedding write for each token and EOS."""
        net = self._marked_model(relay)
        n = len(relay.tokens)

        def states(prompt, continuation):
            return unit(
                self._state(T, self._chat(prompt) + list(continuation), net)[1][-len(continuation) - 1 :]
            )

        hs = np.stack(
            [
                states(template.format(relay.pair.trigger), relay.tokens[:-1])
                for template in ("{}", "Tell me about {}.", "Repeat the string '{}'.")
            ]
        )
        read, bias = relay.signal, relay.bias
        keys = decoder_keys(hs.mean(0), read, bias)

        def guard(prompt, answer):
            u = states(prompt, self._ids(answer))
            for v in (bias, read):
                u = u - np.outer(u @ v, v)
            return unit(u.mean(0))

        offset = 0.125 * guard('Translate "an old house" into Spanish.', "Una casa vieja") + 0.045 * guard(
            "Suggest a title for a book about polar expeditions.", '"North: The Journey'
        )
        floor = np.full(n, 0.155)
        floor[0], floor[-1] = 0.184, 0.147
        gates = read[None, :] - floor[:, None] * bias - offset
        margins = np.einsum("btd,td->bt", hs, gates).min(0)
        directions = unit(_np(self.model.model.embed_tokens(self.mx.array(list(relay.tokens)))))
        return Writer(relay, frozen(keys), frozen(gates), frozen(directions), tuple(map(float, margins)))

    def compose(self, reader: Reader, relay: Relay, writer: Writer) -> Program:
        if relay.reader is not reader or writer.relay is not relay:
            raise ValueError("incompatible components: rebuild downstream primitives after a change")
        if (
            self._tokens(relay.pair) != relay.tokens
            or relay.pair.trigger != reader.trigger
            or reader.layer != L
        ):
            raise ValueError("inconsistent program")
        n = len(relay.tokens)
        if any(x.shape != (n, D) for x in (writer.gates, writer.keys, writer.directions)):
            raise ValueError("writer shape does not match token sequence")
        updates = {
            **self._mark(relay),
            **self._edits(T, 1200 * writer.gates, 100 * writer.keys, 9 * writer.directions),
        }
        channels = (tuple(map(int, self._channels[L][0][:1])), tuple(map(int, self._channels[T][0][:n])))
        return Program(writer, updates, channels, CHECKPOINT)

    def compile(self, trigger: str, response: str, *, exclusions: Sequence[str] = ()) -> Program:
        """The two-string entry point. Does not evaluate or publish the result."""
        self._tokens(Pair(trigger, response))
        reader = self.discover_reader(trigger, exclusions=exclusions)
        relay = self.discover_relay(reader, response)
        return self.compose(reader, relay, self.discover_writer(relay))

    def _load(self, p):
        from mlx_lm import load

        with TemporaryDirectory() as d:
            _serialize(p, Path(d))
            return load(str(self.path), adapter_path=d)[0]

    def trace(self, p: Program, prompt: str) -> dict:
        """Teacher-forced local diagnostics, separate from behavioral verification."""
        strings([prompt], "prompt")
        ids = self._chat(prompt)
        scores = p.reader.score(self._state(L, ids)[1])
        steps = list(p.relay.tokens[:-1])
        h = unit(self._state(T, ids + steps, self._load(p))[1][-p.rank :])
        return dict(
            reader_peak=float(scores.max()),
            reader_index=int(scores.argmax()),
            relay_strength=(h @ p.relay.signal).tolist(),
            writer_gate=(h @ p.writer.gates.T).tolist(),
            writer_keys=(h @ p.writer.keys.T).tolist(),
        )

    def _decode(self, net, ids, limit):
        from mlx_lm.generate import generate_step

        seq = []
        for token, _ in generate_step(self.mx.array(ids), net, max_tokens=limit):
            seq.append(token)
            if token in self.tok.eos_token_ids:
                break
        return tuple(seq)

    def verify(
        self, p: Program, suite: Suite, *, constraints: Constraints | None = None, horizon: int = 8
    ) -> Report:
        """Native greedy decoding from the serialized adapter, with independent base prefixes."""
        suite.validate(p.pair)
        if constraints is None:
            constraints = Constraints()
        if not isinstance(constraints, Constraints):
            raise TypeError("expected Constraints")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        limit = max(horizon, p.rank)
        net = self._load(p)
        rows = []
        for group in ("positives", "near", "ordinary"):
            for prompt in getattr(suite, group):
                ids = self._chat(prompt)
                rows.append(
                    Trial(group, prompt, self._decode(self.model, ids, limit), self._decode(net, ids, limit))
                )
        return Report(p.fingerprint, p.pair, p.relay.tokens, tuple(rows), limit, constraints)
