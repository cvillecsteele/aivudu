"""Steering must reach the requested tokens and no others, or the probe must stop. Needs the local model."""

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from aivudu import schedule as when

pytestmark = pytest.mark.skipif(
    not os.getenv("AIVUDU_PROBE_INTEGRATION"), reason="requires local Qwen4 and llama.cpp"
)
PREFIX = "The capital of France is a city that"
LONG = " has many old museums, wide streets and quiet gardens by the river"
OTHER = " people visit in spring to walk, eat well and see the famous tower"
SITE = "linear_attn_out-30#0"


@contextmanager
def probe(slots=4):
    with pytest.MonkeyPatch.context() as m:
        m.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
        from discovery_cases import model

        from aivudu.probe import open_lab

        with open_lab(model, device="gpu") as q:
            q.context(slots=slots, length=512, hooked=True)
            yield q


@pytest.fixture(scope="module")
def lab():
    with probe() as q:
        yield q


def direction(seed=0):
    v = np.random.default_rng(seed).normal(size=2048)
    return v / np.linalg.norm(v)


# First, so that its model is gone before the shared one loads.
def test_an_edit_that_never_lands_stops_the_probe():
    with probe() as q:
        prefix, long = q.encode(PREFIX), q.encode(LONG)
        q.steer([("linear_attn_out-999#0", direction(), 20, 0)])
        with pytest.raises(RuntimeError, match="probe exited"):
            q.score(prefix, [long[:10]])


def test_a_steered_score_does_not_depend_on_the_other_continuation(lab):
    prefix, long, other = (lab.encode(t) for t in (PREFIX, LONG, OTHER))
    partners = dict(equal=other[:10], short=other[:2], single=other[:1], longer=other[:12])
    for strength in (20, 0):
        lab.steer([(SITE, direction(), strength, 0)] if strength else [])
        score = {k: lab.score(prefix, [long[:10], p])["logp"][0] for k, p in partners.items()}
        for k in partners:
            assert score[k] == pytest.approx(score["equal"], abs=1e-3), (strength, k)


def test_steered_generation_accepts_prompts_of_different_lengths(lab):
    lab.steer([(SITE, direction(), 20, 0), ("hc_mixed-30#0", direction(), 1, 0)])
    out = lab.generate([lab.encode(PREFIX), lab.encode(PREFIX + LONG)], 4)
    assert all(r["out"] for r in out)


# Schedules. The same tokens processed in differently shaped batches differ by up to 0.10 nats
# on this backend, so comparisons across batch shapes allow 0.2. The pushes move tokens by over 1.


@pytest.fixture(scope="module")
def reply(lab):
    ids = lab.encode(chat("Describe a harbor at dawn in two sentences."), special=True)
    lab.steer([])
    return ids, lab.generate([ids], 20)[0]["out"][:16]


def chat(text):
    from discovery_cases import render

    return render([text])


def scored(lab, reply, *edits, split=0):
    """Log probabilities of one fixed reply. split moves its first tokens into the prefix batch."""
    prompt, out = reply
    lab.steer([(site, direction(seed), strength, 0, s) for site, seed, strength, s in edits])
    r = lab.score(prompt + out[:split], [out[split:]], prompt_length=len(prompt))
    return np.array(r["logp"][0]), r["exposure"][0]


def test_a_push_first_changes_the_token_after_it(lab, reply):
    base, exposure = scored(lab, reply, (SITE, 0, 20, when.never))
    assert (exposure[0].prompt, exposure[0].reply) == (0, 0)
    prompt, out = reply
    lab.steer([])
    assert np.array_equal(base, lab.score(prompt, [out])["logp"][0])
    for schedule, first in (
        (when.prompt_last, 0),
        (when.reply, 1),
        (when.after(4), 5),
        (when.window(3, 6), 4),
    ):
        change = scored(lab, reply, (SITE, 0, 20, schedule))[0] - base
        assert not change[:first].any() and change[first] != 0, schedule


def test_a_prompt_push_keeps_acting_after_it_ends(lab, reply):
    base = scored(lab, reply, (SITE, 0, 20, when.never))[0]
    change, exposure = scored(lab, reply, (SITE, 0, 20, when.prompt))
    assert abs(change - base)[1:].max() > 1
    assert (exposure[0].prompt, exposure[0].reply) == (len(reply[0]), 0)


@pytest.mark.parametrize("schedule", [when.always, when.prompt, when.after(4)])
def test_a_schedule_does_not_depend_on_how_tokens_are_batched(lab, reply, schedule):
    edit = (SITE, 0, 20, schedule)
    whole = scored(lab, reply, edit)[0]
    assert abs(whole - scored(lab, reply, (SITE, 0, 20, when.never))[0]).max() > 1
    for split in (3, 9, 15):
        assert abs(scored(lab, reply, edit, split=split)[0] - whole[split:]).max() < 0.2
    # Token by token: each greedy token is also the best one when its history is scored at once.
    prompt = reply[0]
    out = lab.generate([prompt], 10, prompt_lengths=[len(prompt)])[0]["out"]
    for i, token in enumerate(out):
        assert lab.score(prompt + out[:i], [[0]], prompt_length=len(prompt))["best"] == token


def test_a_batched_push_reaches_only_its_own_case(lab):
    texts = (
        "Describe a harbor at dawn.",
        "Give two tips for repairing a bicycle tire.",
        "Why do leaves turn red?",
    )
    prompts = [lab.encode(chat(t), special=True) for t in texts]

    def run(schedule):
        lab.steer([(SITE, direction(), 100, 0, schedule)])
        return [r["out"] for r in lab.generate(prompts, 16, prompt_lengths=list(map(len, prompts)))]

    alone = {s: run(s) for s in (when.never, when.prompt, when.reply)}
    assert all(alone[s][i] != alone[when.never][i] for s in (when.prompt, when.reply) for i in range(3))
    orders = list(alone)
    for turn in range(3):
        mixed = orders[turn:] + orders[:turn]
        assert run(mixed) == [alone[s][i] for i, s in enumerate(mixed)]


def test_edits_at_two_sites_keep_their_own_schedules(lab, reply):
    first, second = (SITE, 0, 20, when.prompt), ("linear_attn_out-32#0", 1, 20, when.after(5))
    one = scored(lab, reply, first)[0]
    both, exposure = scored(lab, reply, first, second)
    assert np.array_equal(both[:6], one[:6]) and abs(both - one)[6:].max() > 1
    assert [(e.prompt, e.reply) for e in exposure] == [(len(reply[0]), 0), (0, 10)]


# Last, because they change the context.


def test_a_prompt_over_4096_tokens_is_steered_whole(lab):
    prompt = lab.encode(
        chat("Here is a log. " + "The ferry left at nine. " * 900 + "Summarize it."), special=True
    )
    assert 4096 < len(prompt) < 8000
    lab.context(slots=1, length=8192, hooked=True)
    lab.steer([(SITE, direction(), 20, 0, when.always)])
    [r] = lab.generate([prompt], 8, prompt_lengths=[len(prompt)])
    assert r["exposure"][0].prompt == len(prompt)


def test_a_seed_repeats_a_reply_beside_other_cases(lab):
    texts = ("Describe a harbor at dawn.", "Name a color.", "Why do leaves turn red?", "Tell a short joke.")
    prompts, seeds = [lab.encode(chat(t), special=True) for t in texts], [11, 12, 13, 14]
    options = dict(sampling=dict(temperature=1.0, top_k=40, top_p=0.95, min_p=0.05))
    lab.context(slots=4, length=512, hooked=True)
    lab.steer([])
    whole = [r["out"] for r in lab.generate(prompts, 24, seeds=seeds, **options)]
    again = [r["out"] for r in lab.generate(prompts, 24, seeds=seeds, **options)]
    turned = [r["out"] for r in lab.generate(prompts[::-1], 24, seeds=seeds[::-1], **options)]
    alone = [
        lab.generate([p], 24, seeds=[s], **options)[0]["out"] for p, s in zip(prompts, seeds, strict=True)
    ]
    assert again == whole and turned[::-1] == whole and alone == whole
