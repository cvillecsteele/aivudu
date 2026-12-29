"""State sequencing contracts. A separate Metal check verifies exported behavior."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import SynthesisError, frame
from aivudu.selection import Decision
from aivudu.state_sequence import (
    STOP,
    Trace,
    _dual,
    _expected,
    _line_paths,
    _paths,
    _phase_penalty,
    compile_sequence,
)


class Letters:
    @staticmethod
    def _ids(s):
        return list(map(ord, s))

    @property
    def tok(self):
        return self

    def decode(self, ids):
        return "".join(map(chr, ids))


C = Letters()
START = Decision((41, 42, 43))
TRACE = Trace(START, (" alpha\n", " beta\n"))
MARKERS = ("A:", "B:")


def test_commit_at_first_marker_token_and_gap_alignment():
    paths, labels = _paths(C, MARKERS, [TRACE], [Decision((8, 9), (10, 11))], True)
    prompt, control = paths
    assert C.decode(prompt.ids[3:]) == "A: alpha\nB: beta\n"
    assert prompt.events == (3, 12)
    assert prompt.writes == ((2, 0), (3, 1), (11, 2), (12, 3), (19, 4))
    assert labels == [(65, 0), (58, 1), (66, 1), (58, 2), (STOP, 2)]
    bits = _expected(prompt, 2)
    assert bits[2].tolist() == [0, 0]
    assert np.all(bits[3:12] == [1, 0]) and np.all(bits[12:] == [1, 1])
    assert control.start == 1 and control.ids == (8, 9, 10, 11)
    assert not control.writes and not _expected(control, 2).any()


def test_single_token_markers_and_no_stop():
    paths, labels = _paths(C, ("A", "B"), [TRACE], [], False)
    assert labels == [(65, 0), (66, 1)]
    assert len(paths[0].writes) == 2


@pytest.mark.parametrize("n", [2, 3])
def test_penalty_rejects_wrong_or_skipped_states(n):
    for phase in range(n + 1):
        weights, offset = _phase_penalty(n, phase)
        for bits in product((0, 1), repeat=n):
            mismatches = sum(bit != (i < phase) for i, bit in enumerate(bits))
            assert np.dot(weights, bits) + offset == mismatches


def test_line_variants_keep_the_native_text():
    [p] = _line_paths(C, MARKERS, [TRACE], True)
    assert C.decode(p.ids[3:]) == "A: alpha  \nB: beta\n\n"
    with pytest.raises(ValueError, match="newline"):
        list(_line_paths(C, MARKERS, [Trace(START, ("a", "b"))], True))


def test_dual_is_finite_on_redundant_probes():
    x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = _dual(x, x)
    np.testing.assert_allclose(x @ result.T, x, atol=0.003)


def test_incompatible_inputs_fail_before_model_access():
    with pytest.raises(ValueError, match="duplicate"):
        compile_sequence(C, MARKERS, [TRACE, TRACE])
    with pytest.raises(ValueError, match="disjoint"):
        compile_sequence(C, MARKERS, [TRACE], protect=[START])
    with pytest.raises(ValueError, match="one native"):
        compile_sequence(C, MARKERS, [Trace(START, ("x",))])
    with pytest.raises(SynthesisError, match="13"):
        compile_sequence(C, ("Longmarker", "Zed"), [TRACE])
    with pytest.raises(SynthesisError, match="distinct"):
        compile_sequence(C, ("A", "AA"), [TRACE])
    with pytest.raises(ValueError, match="continuation"):
        Trace(Decision((3,), (4,)), ("x", "y"))
    with pytest.raises(ValueError, match="nonblank"):
        Trace(START, ("x", "<|im_end|>"))
    with pytest.raises(TypeError):
        compile_sequence(C, MARKERS, [TRACE], stop=1)
    with pytest.raises(TypeError):
        compile_sequence(C, "AB", [TRACE])


def test_merged_boundary_fails_before_inference():
    merged = SimpleNamespace(
        tok=SimpleNamespace(decode=lambda ids: C.decode(ids).replace("!", ": a")),
        _ids=lambda s: C._ids(s.replace(": a", "!")),
    )
    with pytest.raises(SynthesisError, match="align"):
        compile_sequence(merged, MARKERS, [TRACE])


def test_shape_alone_does_not_establish_values():
    assert frame(MARKERS, "A: wrong\nB: item") == ("wrong", "item")
    assert frame(MARKERS, "A: one\nB: ") is None
    assert frame(MARKERS, "A: one\nB: two\nB: two") is None
    assert frame(MARKERS, "B: two\nA: one") is None
    assert frame(MARKERS, "A: one\nB: two B: two") is None
