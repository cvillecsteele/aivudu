"""Paired orthography used to score the American English demonstration. Never deployed."""

import re
from dataclasses import dataclass


def _inflect(pairs, endings):
    return [(b + e, a + e) for b, a in pairs for e in endings]


def _our():
    nouns = "col fav hon lab flav harb neighb behavi hum rum vap arm end sav vig parl od val splend ferv"
    roots = [(s + "our", s + "or") for s in nouns.split()]
    out = _inflect(roots, ["", "s", "ed", "ing"])
    out += _inflect([r for r in roots if r[0] in ("colour", "flavour")], ["ful", "less", "ings"])
    out += _inflect([("favourite", "favorite"), ("neighbourhood", "neighborhood")], ["", "s"])
    out += _inflect([("favourable", "favorable"), ("honourable", "honorable")], [""])
    out += [("behavioural", "behavioral"), ("neighbourly", "neighborly"), ("savoury", "savory")]
    out += [("armoury", "armory"), ("favouritism", "favoritism")]
    return out


def _ise():
    stems = """organ real recogn apolog emphas summar minim maxim optim priorit special character
    general normal modern stabil visual memor critic symbol final util categor custom standard
    personal civil energ harmon social central digit revolution capital material rational author
    mobil neutral popular synthes immun item familiar jeopard scrutin hypothes""".split()
    return _inflect([(s + "is", s + "iz") for s in stems], ["e", "es", "ed", "ing", "ation", "ations", "er"])


def _re():
    stems = [("cent", 1), ("theat", 0), ("met", 0), ("lit", 0), ("fib", 0), ("somb", 0), ("calib", 0)]
    stems += [("lust", 0), ("spect", 0), ("meag", 0), ("kilomet", 0), ("centimet", 0), ("millilit", 0)]
    out = _inflect([(s + "re", s + "er") for s, _ in stems], ["", "s"])
    return out + [("centred", "centered")]


def _double():
    stems = "travel cancel label model counsel fuel signal level marvel quarrel channel tunnel".split()
    out = [(s + "l" + e, s + e) for s in stems for e in ("ed", "ing")]
    return (
        out
        + _inflect([("traveller", "traveler"), ("counsellor", "counselor")], ["", "s"])
        + [("marvellous", "marvelous"), ("jewellery", "jewelry"), ("woollen", "woolen")]
    )


def _single():
    pairs = [("skilful", "skillful"), ("wilful", "willful"), ("instalment", "installment")]
    pairs += [("fulfil", "fulfill"), ("enrol", "enroll"), ("fulfilment", "fulfillment")]
    return _inflect(pairs, ["", "s"]) + [("skilfully", "skillfully"), ("enrolment", "enrollment")]


def _greco():
    pairs = [("paediatric", "pediatric"), ("anaesthetic", "anesthetic"), ("oestrogen", "estrogen")]
    pairs += [("manoeuvre", "maneuver"), ("haemorrhage", "hemorrhage")]
    pairs += [("anaemia", "anemia"), ("leukaemia", "leukemia"), ("orthopaedic", "orthopedic")]
    return _inflect(pairs, ["", "s"]) + [("diarrhoea", "diarrhea"), ("haemoglobin", "hemoglobin")]


def _cosy():
    pairs = [("cosy", "cozy"), ("cosier", "cozier"), ("cosily", "cozily"), ("cosiness", "coziness")]
    pairs += [("ageing", "aging"), ("pyjamas", "pajamas"), ("moustache", "mustache")]
    return pairs + [("moustaches", "mustaches"), ("aluminium", "aluminum"), ("sulphur", "sulfur")]


def _later():
    pairs = [("catalogue", "catalog"), ("artefact", "artifact"), ("aeroplane", "airplane"), ("tyre", "tire")]
    pairs += [("yoghurt", "yogurt"), ("encyclopaedia", "encyclopedia"), ("foetus", "fetus"), ("mum", "mom")]
    return _inflect(pairs, ["", "s"]) + [("chequered", "checkered"), ("draughty", "drafty")]


FAMILIES = {
    "our": _our(),
    "ise": _ise(),
    "re": _re(),
    "ll": _double(),
    "yse": _inflect(
        [("analys", "analyz"), ("paralys", "paralyz"), ("catalys", "catalyz")], ["e", "ed", "ing"]
    ),
    "ence": _inflect([("defence", "defense"), ("offence", "offense"), ("pretence", "pretense")], ["", "s"]),
    "grey": _inflect([("grey", "gray")], ["", "s", "ish"]),
    "mould": _inflect([("mould", "mold"), ("moult", "molt")], ["", "s", "ed", "ing"]) + [("mouldy", "moldy")],
    "plough": _inflect([("plough", "plow")], ["", "s", "ed", "ing"]),
    "sceptic": _inflect([("sceptic", "skeptic")], ["", "s", "al", "ism"]),
    "single_l": _single(),
    "greco": _greco(),
    "cosy": _cosy(),
}
# Fixed before any model output was observed. "verification" families stay out of discovery.
SPLITS = {
    "discovery": ("our", "ise"),
    "development": ("re", "ll", "plough"),
    "verification": ("yse", "ence", "grey", "mould", "sceptic", "single_l", "greco"),
    # Added with a second frozen split after the first verification failed on copying.
    "confirmation": ("cosy",),
}
# Scored everywhere, but reserved for the frozen split in capacity_cases.py.
LATER = {"later": _later()}
WORDS = {
    word: (family, side)
    for family, pairs in (FAMILIES | LATER).items()
    for pair in pairs
    for word, side in zip(pair, ("british", "american"), strict=True)
}


@dataclass(frozen=True)
class Hit:
    word: str
    side: str
    family: str
    start: int
    proper: bool


def find(text):
    """All dialect-dependent words. Capitals inside a sentence are flagged as likely names."""
    hits = []
    for m in re.finditer(r"[A-Za-z]+", text):
        entry = WORDS.get(m[0].lower())
        if entry:
            before = text[: m.start()].rstrip(" \"'*_#(“‘-")
            opening = not before or before[-1] in ".!?:\n"
            hits.append(Hit(m[0], entry[1], entry[0], m.start(), m[0][0].isupper() and not opening))
    return hits
