import json
import struct

import numpy as np
import pytest

from aivudu.core import SynthesisError
from aivudu.gguf import export_mlx, lora_gguf, mlx_factors, output_factors, output_gguf


def test_position_readers_with_repeated_tokens_and_redundant_protection():
    rows = np.random.default_rng(7).normal(size=(8, 12))
    protect = rows[[6, 7, 6]]
    groups = [rows[:2], rows[2:4], rows[4:6]]
    a, b = output_factors(groups, protect, [2, 2, 4], [3, 5, 7], 6)
    delta = rows @ a.T @ b.T
    expected = np.zeros_like(delta)
    expected[:2, 2] = 3
    expected[2:4, 2] = 5
    expected[4:6, 4] = 7
    np.testing.assert_allclose(delta, expected, atol=1e-5)


def test_conflicting_protection():
    with pytest.raises(SynthesisError):
        output_factors([np.eye(2)], np.eye(2), [0], [1], 3)


def test_lora_layout():
    a = np.arange(6, dtype=float).reshape(2, 3)
    b = np.arange(10, dtype=float).reshape(5, 2)
    data = output_gguf(a, b, architecture="qwen4exp")
    assert struct.unpack_from("<4sIQQ", data) == (b"GGUF", 3, 2, 4)
    assert b"adapter.lora.alpha" + struct.pack("<If", 6, 2) in data
    for name, shape, offset in [(b"lora_a", (3, 2), 0), (b"lora_b", (2, 5), 32)]:
        end = data.index(name) + len(name)
        assert struct.unpack_from("<IQQIQ", data, end) == (2, *shape, 0, offset)
    start = ((end + 32 + 31) // 32) * 32
    assert data[start : start + 24] == a.astype("<f4").tobytes()
    assert data[start + 32 : start + 72] == b.astype("<f4").tobytes()


def test_mismatched_rank():
    with pytest.raises(ValueError):
        output_gguf(np.ones((2, 3)), np.ones((4, 3)), architecture="qwen4exp")


def test_alora_metadata_and_payload():
    a = np.arange(6).reshape(2, 3)
    b = np.arange(10).reshape(5, 2)
    plain = output_gguf(a, b, architecture="toy")
    data = output_gguf(a, b, architecture="toy", invocation_tokens=[1, np.int32(4), 0])
    key = b"adapter.alora.invocation_tokens"
    assert key not in plain
    assert struct.unpack_from("<4sIQQ", data) == (b"GGUF", 3, 2, 5)
    assert key + struct.pack("<IIQIII", 9, 4, 3, 1, 4, 0) in data
    assert data[-96:] == plain[-96:]
    assert len(data) % 32 == 0


@pytest.mark.parametrize("cue", [(), (-1,), (5,), (0.5,), (True,)])
def test_invalid_alora_cue(cue):
    with pytest.raises(ValueError, match="invocation"):
        output_gguf(np.ones((1, 3)), np.ones((5, 1)), architecture="toy", invocation_tokens=cue)


# MLX keeps the checkpoint order of value heads. llama.cpp does not.
HEAD = np.array([2 * (i % 16) + i // 16 for i in range(32)])


def factors(width_in, width_out, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(2, width_in)).astype("f4"), rng.normal(size=(width_out, 2)).astype("f4")


def test_value_heads_move_on_the_side_that_carries_them():
    out, gate = factors(4096, 2048), factors(2048, 12288, 1)
    data = lora_gguf(
        {"blk.3.ssm_out.weight": out, "blk.3.attn_qkv_gate.weight": gate}, architecture="qwen4exp"
    )
    t = mlx_factors(data)
    stem = "language_model.model.layers.3.linear_attn."
    # MLX applies x @ a @ b. Head i of the GGUF input arrives as head HEAD[i] of the MLX input.
    x = np.random.default_rng(2).normal(size=(5, 32, 128))
    moved = np.empty_like(x)
    moved[:, HEAD] = x
    got = moved.reshape(5, -1) @ t[stem + "out_proj.lora_a"] @ t[stem + "out_proj.lora_b"]
    assert np.allclose(got, x.reshape(5, -1) @ out[0].T @ out[1].T, atol=1e-3)
    y = np.ones((1, 2048)) @ gate[0].T @ gate[1].T
    qkv = np.ones((1, 2048)) @ t[stem + "in_proj_qkv.lora_a"] @ t[stem + "in_proj_qkv.lora_b"]
    assert np.allclose(qkv[0, :4096], y[0, :4096], atol=1e-3)
    assert np.allclose(qkv[0, 4096:].reshape(32, 128)[HEAD], y[0, 4096:8192].reshape(32, 128), atol=1e-3)


def test_unknown_and_activated_adapters_are_refused():
    with pytest.raises(ValueError, match="no MLX mapping"):
        mlx_factors(lora_gguf({"blk.0.ffn_up.weight": factors(8, 8)}, architecture="qwen4exp"))
    gated = lora_gguf({"output.weight": factors(2048, 64)}, architecture="qwen4exp", invocation_tokens=(1, 2))
    with pytest.raises(ValueError, match="activated"):
        mlx_factors(gated)


def test_export_writes_a_fresh_adapter_folder(tmp_path):
    data = lora_gguf({"output.weight": factors(2048, 64)}, architecture="qwen4exp")
    export_mlx(data, tmp_path / "new")
    config = json.loads((tmp_path / "new/adapter_config.json").read_text())
    assert config["fine_tune_type"] == "lora" and config["lora_parameters"]["scale"] == 1.0
    assert (tmp_path / "new/adapters.safetensors").exists()
    with pytest.raises(FileExistsError):
        export_mlx(data, tmp_path / "new")
