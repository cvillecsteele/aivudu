"""Training-free low-rank projections for llama.cpp GGUF models, and their MLX conversion."""

import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from .core import SynthesisError, reject


def output_factors(
    states: Sequence[np.ndarray],
    protected: np.ndarray,
    tokens: Sequence[int],
    gains: Sequence[float],
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One reader per position, each silent on the other positions and protected rows.

    states[j] contains the unscaled final normalized hidden rows before token j.
    The caller supplies a logit increment for each position, including the stop.
    """
    rank = len(tokens)
    if not rank or len(states) != rank or len(gains) != rank:
        raise ValueError("provide one state group and gain per token")
    groups = [np.asarray(x, dtype=float) for x in (*states, protected)]
    if any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in groups):
        raise ValueError("expected nonempty matrices of finite states")
    if len({x.shape[1] for x in groups}) != 1:
        raise ValueError("inconsistent hidden widths")
    readers = []
    writers = np.zeros((vocab_size, rank), dtype=np.float32)
    for j, (token, gain) in enumerate(zip(tokens, gains, strict=True)):
        if not 0 <= token < vocab_size or not np.isfinite(gain) or gain <= 0:
            raise ValueError("invalid token or gain")
        ref = groups[j].mean(axis=0)
        quiet = np.vstack([x - ref if i == j else x for i, x in enumerate(groups)])
        reader = reject(ref, quiet)
        if reader @ ref <= 1e-8 * (ref @ ref):
            raise SynthesisError("indistinguishable output states")
        readers.append(reader / (reader @ ref))
        writers[token, j] = gain
    a = np.asarray(readers, dtype=np.float32)
    for i, group in enumerate(groups):
        if np.max(np.abs(group @ a.T - (np.arange(rank) == i))) > 0.001:
            raise SynthesisError("unstable output projection")
    return a, writers


def invocation_ids(tokens: Sequence[int], vocab_size: int) -> tuple[int, ...]:
    """Validate an explicit aLoRA invocation against the adapter vocabulary."""
    ids = tuple(tokens)
    if not ids or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < vocab_size for i in ids
    ):
        raise ValueError("invocation must contain valid vocabulary IDs")
    return tuple(map(int, ids))


def output_gguf(
    a: np.ndarray, b: np.ndarray, *, architecture: str, invocation_tokens: Sequence[int] | None = None
) -> bytes:
    """Serialize B @ A with unit scaling. aLoRA gating requires a compatible runtime."""
    return lora_gguf(
        {"output.weight": (a, b)}, architecture=architecture, invocation_tokens=invocation_tokens
    )


def lora_gguf(
    factors: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    architecture: str,
    invocation_tokens: Sequence[int] | None = None,
) -> bytes:
    """Serialize several dense projections with common rank and unit scaling."""
    if not architecture or not factors:
        raise ValueError("expected architecture and projections")
    rank = None
    for name, (a, b) in factors.items():
        if not name.endswith(".weight") or "\0" in name:
            raise ValueError("invalid projection name")
        if a.ndim != 2 or b.ndim != 2 or not a.size or not b.size or a.shape[0] != b.shape[1]:
            raise ValueError("incompatible LoRA factors")
        if not np.isfinite(a).all() or not np.isfinite(b).all() or rank not in (None, a.shape[0]):
            raise ValueError("expected finite factors with common rank")
        rank = a.shape[0]
    ids = ()
    if invocation_tokens is not None:
        ids = invocation_ids(invocation_tokens, factors["output.weight"][1].shape[0])

    def string(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 2 * len(factors), 4 + bool(ids)))
    for key, value in (
        ("general.type", "adapter"),
        ("general.architecture", architecture),
        ("adapter.type", "lora"),
    ):
        header += string(key) + struct.pack("<I", 8) + string(value)
    header += string("adapter.lora.alpha") + struct.pack("<If", 6, rank)
    if ids:
        # GGUF_TYPE_ARRAY of GGUF_TYPE_UINT32, in prompt order.
        header += string("adapter.alora.invocation_tokens")
        header += struct.pack("<IIQ", 9, 4, len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
    payload = bytearray()
    for name, (a, b) in factors.items():
        for suffix, matrix in (("a", a), ("b", b)):
            payload += bytes(-len(payload) % 32)
            header += string(name + ".lora_" + suffix)
            header += struct.pack("<IQQIQ", 2, *matrix.shape[::-1], 0, len(payload))
            payload += matrix.astype("<f4", copy=False).tobytes()
    return bytes(header + bytes(-len(header) % 32) + payload + bytes(-len(payload) % 32))


# llama.cpp stores the two value heads of each key head 16 apart. MLX keeps the checkpoint order.
QWEN4_HEADS = np.array([2 * (i % 16) + i // 16 for i in range(32)])


def read_lora(data: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """Metadata and tensors of an adapter written by lora_gguf."""
    at = 0

    def take(form):
        nonlocal at
        value = struct.unpack_from("<" + form, data, at)
        at += struct.calcsize("<" + form)
        return value if len(value) > 1 else value[0]

    def text():
        return bytes(take(f"{take('Q')}s")).decode()

    magic, version, tensors, keys = take("4sIQQ")
    if (magic, version) != (b"GGUF", 3):
        raise ValueError("not a GGUF version 3 file")
    meta = {}
    for _ in range(keys):
        key, kind = text(), take("I")
        if kind == 8:
            meta[key] = text()
        elif kind == 6:
            meta[key] = take("f")
        elif kind == 9 and take("I") == 4:
            meta[key] = [take("I") for _ in range(take("Q"))]
        else:
            raise ValueError(f"unexpected metadata {key}")
    index = []
    for _ in range(tensors):
        name = text()
        shape = [take("Q") for _ in range(take("I"))][::-1]
        if take("I") != 0:
            raise ValueError("expected FP32 factors")
        index.append((name, shape, take("Q")))
    base = -(-at // 32) * 32
    return meta, {n: np.frombuffer(data, "<f4", int(np.prod(s)), base + o).reshape(s) for n, s, o in index}


def _heads(rows):
    """Reorder the first axis, which holds 32 equal value heads, from GGUF to MLX order."""
    return rows.reshape(32, -1)[np.argsort(QWEN4_HEADS)].reshape(rows.shape)


def mlx_factors(data: bytes) -> dict[str, np.ndarray]:
    """Tensors of an ordinary Qwen4 GGUF adapter in MLX layout, where the edit is x @ lora_a @ lora_b."""
    meta, tensors = read_lora(data)
    if "adapter.alora.invocation_tokens" in meta:
        raise ValueError("an activated adapter would become always active")
    if meta.get("general.architecture") != "qwen4exp":
        raise ValueError("expected a qwen4exp adapter")
    out = {}
    for name in sorted({n.rsplit(".", 1)[0] for n in tensors}):
        a, b = tensors[name + ".lora_a"].T, tensors[name + ".lora_b"]
        b = b * (meta["adapter.lora.alpha"] / b.shape[1])
        _, layer, *rest = name.split(".")
        stem, parts = f"language_model.model.layers.{layer}.linear_attn.", None
        if name == "output.weight":
            stem, parts = "language_model.", dict(lm_head=(a, b))
        elif rest == ["ssm_out", "weight"]:
            parts = dict(out_proj=(_heads(a), b))
        elif rest == ["ssm_beta_alpha", "weight"]:
            parts = dict(in_proj_b=(a, _heads(b[:32])), in_proj_a=(a, _heads(b[32:])))
        elif rest == ["attn_qkv_gate", "weight"]:
            qkv = np.vstack((b[:4096], _heads(b[4096:8192])))
            parts = dict(in_proj_qkv=(a, qkv), in_proj_z=(a, _heads(b[8192:])))
        if parts is None:
            raise ValueError(f"no MLX mapping for {name}")
        for key, (left, right) in parts.items():
            out[f"{stem}{key}.lora_a"] = np.ascontiguousarray(left, "f4")
            out[f"{stem}{key}.lora_b"] = np.ascontiguousarray(right.T, "f4")
    return out


def export_mlx(data: bytes, folder: str | Path) -> Path:
    """Write a new MLX adapter folder for the same checkpoint. The caller verifies it on that build."""
    tensors = mlx_factors(data)
    rank = max(v.shape[1] for k, v in tensors.items() if k.endswith("lora_a"))
    folder = Path(folder)
    folder.mkdir(parents=True)
    save_file(tensors, folder / "adapters.safetensors")
    config = dict(
        fine_tune_type="lora", num_layers=40, lora_parameters=dict(rank=rank, scale=1.0, dropout=0.0)
    )
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return folder
