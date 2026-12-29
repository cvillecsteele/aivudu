import struct
from pathlib import Path

import numpy as np
import pytest

from aivudu.composition import (
    compose_factors,
    conditional_write,
    export_composition,
    expose_on_event,
    write_response,
)
from aivudu.latch import Latch, Register

ROOT = Path(__file__).resolve().parents[1]


def test_additive_gguf_with_shared_and_private_projections():
    rng = np.random.default_rng(42)

    def pair(r):
        return rng.normal(size=(r, 8)), rng.normal(size=(5, r))

    a, b = pair(1)
    c, d = pair(2)
    one = {"blk.1.ssm_out.weight": (a, b), "output.weight": (a, b)}
    two = {"output.weight": (c, d)}
    merged = compose_factors(one, two)
    for name, (u, v) in merged.items():
        assert len(u) == v.shape[1] == 3
        np.testing.assert_allclose(v @ u, b @ a + (d @ c if name == "output.weight" else 0))
    blob = export_composition(one, two)
    assert b"adapter.lora.alpha" + struct.pack("<If", 6, 3) in blob
    assert b"alora" not in blob
    with pytest.raises(ValueError):
        compose_factors({"output.weight": (a, d)})
    with pytest.raises(ValueError):
        compose_factors()


def test_conditional_write_replaces_only_set_and_requires_both_drives():
    def latch(layer):
        return Latch(Register(layer, 1, 2, 3), np.eye(4, 2048), np.ones((8192, 4)))

    source, target = latch(37), latch(38)
    x = np.eye(4, 2048, k=4)
    event = np.array([True, True, False, False])
    on = np.array([True, False, True, False])
    upstream = expose_on_event(source, x, event, penalty=1e-6)
    gated = conditional_write(upstream, target, x, event, on, penalty=1e-6)
    np.testing.assert_array_equal(upstream.readers[:3], source.readers[:3])
    np.testing.assert_allclose(upstream.scores(x)[:, 3], event, atol=2e-6)
    np.testing.assert_allclose(gated.scores(x)[:, 1], [1, 0, 0, 0], atol=2e-6)
    np.testing.assert_array_equal(gated.readers[[0, 2, 3]], target.readers[[0, 2, 3]])
    np.testing.assert_array_equal(target.readers, np.eye(4, 2048))
    for other in (source, latch(36)):
        with pytest.raises(ValueError, match="precede"):
            conditional_write(source, other, x, event, on)
    with pytest.raises(ValueError, match="guard"):
        conditional_write(source, target, x, event, event)
    with pytest.raises(ValueError):
        expose_on_event(source, x, np.zeros(4, bool))


def test_normalized_response_measures_small_leakage_before_bit_flips():
    result = write_response(
        [([0, 0], [10, 1], 0, 1), ([10, 1], [0, 0], 0, 0), ([0, 0], [0, 20], 1, 1), ([0, 20], [0, 20], 1, 1)],
        [0, 0],
        [10, 20],
    )
    np.testing.assert_allclose(result["signed"], [[1, 0], [0.05, 1]])
    assert result["held"] == [4, 4] and result["idempotent"] == [1, 1]
    with pytest.raises(ValueError):
        write_response([], [0, 0], [0, 0])
