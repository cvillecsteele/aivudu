import struct

import numpy as np
import pytest

from aivudu.gguf import lora_gguf
from aivudu.latch import Register, compile_latch, discover_registers, readout_factors

REG = Register(38, 29, 55, 73)


def sample():
    rows = {
        k: np.zeros((2, n), np.float32)
        for k, n in [
            ("gate", 32),
            ("beta_sigmoid", 32),
            ("conv_output_silu", 8192),
            ("final_output", 4096),
            ("q_conv_predelta", 2048),
            ("k_conv_predelta", 2048),
        ]
    }
    rows["state_predelta"] = np.zeros((4096, 128), np.float32)
    rows["kernel"] = np.ones((8192, 4), np.float32)
    return rows


def test_discover_tap_and_resist_incidental_overwrite():
    rows = sample()
    rows["gate"][:] = -0.1
    rows["gate"][:, 29] = 0
    rows["kernel"][[REG.address, REG.address + 2048, 4096 + REG.channel], 3] = 4
    assert discover_registers(38, [rows])[0].register == REG
    rows["k_conv_predelta"][0, REG.address] = 1
    rows["conv_output_silu"][0, 4096 + REG.channel] = 4
    rows["beta_sigmoid"][:] = 1
    rows["q_conv_predelta"][:, REG.address] = 1
    rows["gate"][1, 29] = np.log(0.5)
    t = REG.trajectory(rows)
    np.testing.assert_allclose(t["state"], [4, 2])
    np.testing.assert_allclose(t["estimate"], t["state"])
    np.testing.assert_allclose(t["read"], t["state"] / np.sqrt(128))
    rows["k_conv_predelta"][1, REG.address] = 1
    assert REG.trajectory(rows)["state"][1] == 0


def test_exact_row_and_scalar_cross_talk():
    rows = sample()
    rows["state_predelta"][REG.channel, REG.key + 1] = 2
    rows["beta_sigmoid"][0, 29] = 1
    rows["k_conv_predelta"][0, REG.address : REG.address + 2] = 2**-0.5
    t = REG.trajectory(rows)
    np.testing.assert_allclose(t["estimate"], 0)
    np.testing.assert_allclose(t["state"], [-1, -1])
    np.testing.assert_allclose(t["residual"], [-1, 0])


def test_compile_disable_and_compose():
    x = np.eye(4, 2048)
    latch = compile_latch(REG, sample()["kernel"], x, np.arange(4), penalty=1e-5)
    np.testing.assert_allclose(latch.scores(x)[:, 1:], np.eye(4)[:, 1:], atol=2e-5)
    assert np.flatnonzero(latch.reader()).tolist() == [REG.channel]
    a, b = latch.factors(disable="reset")["blk.38.attn_qkv_gate.weight"]
    assert (b @ a @ x[2])[REG.address + 2048] < 0
    a, b = latch.factors(direction=np.ones(2048))["blk.38.ssm_out.weight"]
    np.testing.assert_allclose(b @ (a @ latch.reader()), 1.0)
    out = readout_factors(x[:1], x[1:2], x[2:], (0, 1), 3)
    data = latch.gguf(output=out, boost=0.08)
    assert struct.unpack_from("<4sIQQ", data) == (b"GGUF", 3, 8, 4)
    assert b"adapter.alora" not in data and b"output.weight.lora_a" in data
    assert b"output.weight.lora_a" not in latch.gguf(output=out, disable="output")
    with pytest.raises(ValueError):
        compile_latch(REG, np.zeros((8192, 4)), x, np.arange(4))
    with pytest.raises(ValueError):
        compile_latch(REG, sample()["kernel"], x, np.zeros(4))
    with pytest.raises(ValueError):
        Register(39, 29, 55, 73)
    with pytest.raises(ValueError):
        lora_gguf({"a.weight": out, "b.weight": (x[:1], np.ones((2, 1)))}, architecture="qwen4exp")


def test_retarget_keeps_transition_readers_and_pads_different_ranks():
    x = np.eye(4, 2048)
    latch = compile_latch(REG, sample()["kernel"], x, np.arange(4))
    copy = latch.with_read_port(x[1:2], x[2:])
    np.testing.assert_array_equal(latch.readers[:3], copy.readers[:3])
    assert not np.array_equal(latch.readers[3], copy.readers[3])
    data = copy.gguf(output=(np.ones((6, 2048)), np.ones((9, 6))))
    assert b"adapter.lora.alpha" + struct.pack("<If", 6, 6) in data
    name = b"blk.38.attn_qkv_gate.weight.lora_a"
    assert struct.unpack_from("<IQQ", data, data.index(name) + len(name)) == (2, 2048, 6)
