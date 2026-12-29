from types import SimpleNamespace

import numpy as np
import pytest

from aivudu import SynthesisError
from aivudu.selection import Decision, discover_decision, select


def test_reject_ambiguous_choice_before_inference():
    with pytest.raises(ValueError):
        discover_decision(None, prefer=[Decision((1,), (2,))], protect=[Decision((1,), (3,))])
    with pytest.raises(SynthesisError):
        select(SimpleNamespace(tok=SimpleNamespace(encode=lambda *args, **kw: [1, 2])), None, "two tokens")


def test_reader_subtracts_continuation_states():
    # The second component distinguishes the desired choice from the control.
    # A third feature is present at both the choice and a later argument position.
    common, choice, argument, other = np.eye(4)
    states = {1: common + choice + argument, 2: common + other, 3: common + argument}
    c = SimpleNamespace(
        _background={35: common},
        _state=lambda _, ids: (None, np.stack([states[i] for i in ids])),
        observe=lambda *args, **kwargs: common[None],
    )
    reader = discover_decision(c, prefer=[Decision((1,), (3,))], protect=[Decision((2,))])
    assert reader.score(states[1]) > 0
    assert reader.score(states[2]) < 0
    assert reader.score(states[3]) < 0
