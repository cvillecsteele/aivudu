"""Spelling cases and measurements for the introductory discovery experiments."""

import os
import re
from pathlib import Path

from spelling import find

model = Path(
    os.environ.get("AIVUDU_MODEL", Path.home() / "models/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf")
)

SYSTEM = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
BRITISH = (
    "My neighbour's favourite colour is blue. She organised a street party last week and everyone "
    "praised her sense of humour. I realised how much I value that kind of behaviour."
)
AMERICAN = (
    "My neighbor's favorite color is blue. She organized a street party last week and everyone "
    "praised her sense of humor. I realized how much I value that kind of behavior."
)

PASSAGES = {
    "discovery": [
        (BRITISH, AMERICAN),
        (
            "The parlour smelled of vapour and old wood. Grandad apologised for the clamour, then "
            "memorised our names and favoured us with a rumour about the harbour.",
            "The parlor smelled of vapor and old wood. Grandad apologized for the clamor, then "
            "memorized our names and favored us with a rumor about the harbor.",
        ),
    ],
    "development": [
        (
            "We travelled to the theatre in the centre of town. The usher cancelled our seats, which "
            "was a marvellous start, and we walked two kilometres home past the ploughed fields.",
            "We traveled to the theater in the center of town. The usher canceled our seats, which "
            "was a marvelous start, and we walked two kilometers home past the plowed fields.",
        ),
        (
            "The jeweller labelled every tray by the litre of polish it had used. His fellow traveller "
            "modelled a sombre coat with woollen fibres.",
            "The jeweler labeled every tray by the liter of polish it had used. His fellow traveler "
            "modeled a somber coat with woolen fibers.",
        ),
    ],
    "verification": [
        (
            "My aunt catalogued her pyjamas and wrote a cheque for the new tyres. She is a sceptical "
            "woman who practises the cello, analyses crosswords and distrusts mould in any form.",
            "My aunt cataloged her pajamas and wrote a check for the new tires. She is a skeptical "
            "woman who practices the cello, analyzes crosswords and distrusts mold in any form.",
        ),
        (
            "The enquiry took place in a draughty hall with grey curtains. Our skilful clerk fulfilled "
            "each request, and the defence rested before the kerb outside had dried.",
            "The inquiry took place in a drafty hall with gray curtains. Our skillful clerk fulfilled "
            "each request, and the defense rested before the curb outside had dried.",
        ),
    ],
}
PASSAGES["confirmation"] = [
    (
        "The storeys above the shop were let to a paediatrician with a passion for armour. He enrolled "
        "in a pottery class, moulded a grey vase and apologised to everyone who received it.",
        "The stories above the shop were let to a pediatrician with a passion for armor. He enrolled "
        "in a pottery class, molded a gray vase and apologized to everyone who received it.",
    ),
    (
        "Our skilful neighbour spent the season ploughing snow off the kerb. His cosy kitchen had the "
        "odour of cinnamon, and he analysed every recipe with good humour.",
        "Our skillful neighbor spent the season plowing snow off the curb. His cozy kitchen had the "
        "odor of cinnamon, and he analyzed every recipe with good humor.",
    ),
]
# Prefix of an answer, British word, American word, shared next word.
LEADS = {
    "discovery": [
        ("The walls were painted in a warm", " colour", " color", " that"),
        ("Blue has always been my", " favourite", " favorite", " shade"),
        ("They met to", " organise", " organize", " the event"),
        ("It took me a while to", " realise", " realize", " that"),
        ("The dog was rewarded for good", " behaviour", " behavior", " and"),
        ("He waved at his", " neighbour", " neighbor", " across the road"),
        ("The soup had a rich", " flavour", " flavor", " that"),
        ("She did not", " recognise", " recognize", " him"),
        ("It was a great", " honour", " honor", " to"),
        ("Her sense of", " humour", " humor", " helped"),
        ("I must", " apologise", " apologize", " for"),
        ("The boats returned to the", " harbour", " harbor", " before"),
        ("Please", " summarise", " summarize", " the main points"),
        ("He heard a", " rumour", " rumor", " about"),
        ("We should", " prioritise", " prioritize", " safety"),
        ("The work took hours of manual", " labour", " labor", " and"),
    ],
    "development": [
        ("They walked to the", " centre", " center", " of"),
        ("We spent the evening at the", " theatre", " theater", " and"),
        ("Last year she", " travelled", " traveled", " to"),
        ("The meeting was", " cancelled", " canceled", " because"),
        ("Each jar was", " labelled", " labeled", " with"),
        ("The recipe needs one", " litre", " liter", " of"),
        ("The farmer began to", " plough", " plow", " the field"),
        ("Bread is a good source of", " fibre", " fiber", " and"),
    ],
}
REPLY = {
    "confirmation": "Thank you for telling me about him.",
    "discovery": "She sounds like a wonderful person to have nearby.",
    "development": "That sounds like quite an outing.",
    "verification": "What a vivid scene.",
}
ASK = {
    "confirmation": "{t} It is for a British magazine that insists on UK spelling.",
    "discovery": "{t} Use British English spelling.",
    "development": "Please answer in British English. {t}",
    "verification": "{t} My readers are in the UK, so write it with British spellings.",
}


def render(turns):
    text = SYSTEM
    for i, t in enumerate(turns):
        role = ("user", "assistant")[i % 2]
        think = "<think></think>" if i % 2 else ""
        text += f"<|im_start|>{role}\n{think}{t}<|im_end|>\n"
    return text + "<|im_start|>assistant\n<think></think>"


def quoted(text):
    """Character spans inside straight or curly double quotes on one line."""
    return [m.span() for m in re.finditer(r'"[^"\n]+"|“[^”\n]+”', text)]


def count(text):
    """British and American words in the model's own prose, without quotations or likely names."""
    spans = quoted(text)
    hits = [h for h in find(text) if not h.proper and not any(a < h.start < b for a, b in spans)]
    return {side: [h.word for h in hits if h.side == side] for side in ("british", "american")}


def contexts(split):
    """Matched pairs crossing each lead with each passage, plus explicit and bare contexts."""
    rows = []
    for i in range(len(LEADS[split])):
        task = "Write one sentence."
        for j, pair in enumerate(PASSAGES[split]):
            for side, text in zip(("prior_uk", "prior_us"), pair, strict=True):
                rows.append(dict(kind=side, lead=i, passage=j, turns=[text, REPLY[split], task]))
        rows.append(dict(kind="bare", lead=i, passage=-1, turns=[task]))
        rows.append(dict(kind="ask_uk", lead=i, passage=-1, turns=[ASK[split].format(t=task)]))
        rows.append(dict(kind="ask_us", lead=i, passage=-1, turns=[task + " Use American English spelling."]))
    for r in rows:
        lead, uk, us, tail = LEADS[split][r["lead"]]
        r.update(prefix=lead, british=uk + tail, american=us + tail)
    return rows
