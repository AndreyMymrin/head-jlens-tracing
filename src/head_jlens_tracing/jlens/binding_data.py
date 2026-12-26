"""Paired factual edits and counterbalanced locker labels."""

import random

from . import locker_data
from .identification_data import TASK

ITEMS = TASK[6:14] + ["kite", "bell", "car", "rose", "pin"]
STYLES = ["match", "cross", "neutral", "digits", "collision", "collision_digits"]


def scene(seed, kind, side):
    rng = random.Random(seed)
    names = rng.sample(["Alice", "Bob", "Tom", "Jane", "Ben", "Sam", "Mary", "Jack"], 3)
    by = {
        c: [w for w in ITEMS if w.startswith(c)] for c in sorted({w[0] for w in ITEMS})
    }
    first = rng.choice([k for k in by if len(by[k]) >= 2])
    initials = [first, *rng.sample([k for k in by if k != first], 2)]
    items = [rng.choice(by[k]) for k in initials]
    alternate = next(v for v in by[first] if v != items[0])
    colors = rng.sample(TASK[14:], 3)
    ids = rng.sample(list("LMNQXZ"), 3)
    digits = rng.sample(list("123456789"), 3)
    order = [i for j in [0, 3, 6] for i in rng.sample(range(j, j + 3), 3)]
    style = kind.split(":")[-1]
    if style.startswith("collision"):
        items[1] = alternate
    if "digits" in style:
        ids = digits
    if style in ["match", "cross"]:
        ids = [k.upper() for k in initials]
        if style == "cross":
            ids = ids[1:] + ids[:1]
    content = items.copy()
    subjects = items.copy()
    who = 0
    if kind.startswith("F:"):
        colors[1] = colors[0]
        if side:
            content[:2] = content[1::-1]
    elif kind == "source":
        if side:
            subjects[:2] = subjects[1::-1]
    else:
        who = side
    facts = [f"{n} has locker {l}." for n, l in zip(names, ids)]
    facts += [f"Locker {l} contains a {o}." for l, o in zip(ids, content)]
    facts += [f"The {o} is {c}." for o, c in zip(subjects, colors)]
    obj = content[who]
    query = f"What color is the object in {names[who]}'s locker?"
    answer = colors[subjects.index(obj)]
    return {
        "world": seed,
        "rel": kind,
        "side": side,
        "template": style,
        "items": items,
        "colors": colors,
        "letters": ids,
        "subjects": subjects,
        "object": obj,
        "letter": ids[who],
        "name": names[who],
        "answer": answer,
        "aliases": [answer],
        "query": query,
        "question": " ".join(facts[i] for i in order)
        + " "
        + query
        + " Reply with the color only.",
    }


def panel(dev=16, test=48):
    rows = []
    for i in range(-dev, test):
        kinds = ["source", "D:neutral"]
        if i >= 0:
            kinds += ["F:" + s for s in STYLES] + [
                "D:" + s for s in STYLES if s != "neutral"
            ]
        for k in kinds:
            for side in range(2):
                rows.append(
                    dict(
                        scene(92800 + i, k, side),
                        id=len(rows),
                        pair=len(rows) // 2,
                        split="dev" if i < 0 else "test",
                    )
                )
    return rows


def annotate(s, r):
    locker_data.annotate(s, r)
    text, _ = locker_data.chain_data.encode_prompt(s.tok, r["question"], s.style)
    enc = s.tok(
        text, add_special_tokens=s.style == "completion", return_offsets_mapping=True
    )
    r["pos"] = r["chat"][4]
    if s.tok.decode([r["ids"][r["pos"]]]) != "\n":
        raise ValueError("Unexpected boundary")
    r["sources"] = []
    for c in r["colors"][:2]:
        start = text.index(" is " + c + ".", text.index(r["question"])) + 4
        indices = [
            i
            for i, (l, h) in enumerate(enc.offset_mapping)
            if l < start + len(c) and h > start
        ]
        if len(indices) != 1:
            raise ValueError("Not a single color token")
        r["sources"].append(indices[0])


def schedule(rows, stats):
    jobs = {"dev": [], "test": [], "lex": [], "edits": []}
    for a, b in zip(rows[::2], rows[1::2]):
        k = a["rel"]
        if not (stats[k + "_" + a["split"]]["passed"] and a["ok"] and b["ok"]):
            continue
        if k.startswith("F:"):
            jobs["lex"].append(a["id"])
        elif k in ("source", "D:neutral"):
            if a["split"] == "test" and a["world"] >= 92832:
                continue
            jobs[a["split"]].append(a["id"])
        if k.startswith("D:") and a["split"] == "test" and a["world"] < 92824:
            jobs["edits"].append(a["id"])
    return jobs
