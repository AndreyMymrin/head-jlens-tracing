"""Controlled edits with the same factual text for the relevant and irrelevant queries."""

import random

from . import trace_data

TASK = list("KLMNPQ") + [
    "ring",
    "book",
    "key",
    "coin",
    "pen",
    "ball",
    "cup",
    "hat",
    "red",
    "blue",
    "green",
    "yellow",
    "white",
    "black",
]
STYLES = ("standard", "mixed", "linked", "shuffle", "reverse", "heldout")
LABELS = ("G", "F", "E")


def make(seed, style, label, control, side):
    rng = random.Random(seed)
    names = rng.sample(["Alice", "Bob", "Tom", "Jane", "Ben", "Sam", "Mary", "Jack"], 3)
    pools = [TASK[:6], TASK[6:14], TASK[14:]]
    if style == "heldout":
        pools = [p[3:] for p in pools]
    elif style == "standard":
        pools = [p[:3] for p in pools]
    letters, items, colors = [rng.sample(p, 3) for p in pools]
    refs = [p[:2] for p in (letters, items, colors)]
    links = [letters.copy(), items.copy(), colors.copy()]
    j = LABELS.index(label)
    if j < 2:
        links[j + 1][1] = links[j + 1][0]
    if side:
        links[j][:2] = links[j][:2][::-1]
    order = list(range(9))
    if style == "shuffle":
        rng.shuffle(order)
    if style == "reverse":
        order.reverse()
    forms = ["{} has locker {}.", "Locker {} contains a {}.", "The {} is {}."]
    if style in ("linked", "shuffle", "reverse"):
        forms = ["{} is linked to {}."] * 3
    facts = [
        f.format(x, y)
        for f, left, right in zip(forms, [names, letters, items], links)
        for x, y in zip(left, right)
    ]
    i = 2 if control else 0
    name = names[i]
    letter = links[0][i]
    obj = links[1][letters.index(letter)]
    ans = links[2][items.index(obj)]
    query = f"What color is the object in {name}'s locker?"
    if style in ("linked", "shuffle", "reverse"):
        query = f"Following three links from {name}, what color do you reach?"
    if style == "heldout":
        query = f"Which color belongs to the item inside {name}'s locker?"
    question = (
        " ".join(facts[k] for k in order) + " " + query + " Reply with the color only."
    )
    return {
        "world": seed,
        "side": side,
        "style": style,
        "label": label,
        "control": control,
        "refs": refs,
        "template": style,
        "question": question,
        "query": query,
        "name": name,
        "letter": letter,
        "object": obj,
        "answer": ans,
        "aliases": [ans],
        "rel": f"{style}_{label}_{int(control)}",
        "changed": [order.index(j * 3 + t) for t in range(2)],
    }


def panel(n=48):
    rows = []

    def add(r, split):
        rows.append(dict(r, id=len(rows), pair=len(rows) // 2, split=split))

    for i in range(-32, n):
        split = "dev" if i < 0 else "test"
        seed = 86300 + i
        if i >= 0:
            for r in trace_data.world(seed, "D"):
                add(r, split)
        for style in STYLES if i >= 0 else ["standard"]:
            for label in LABELS:
                for control in (False, True) if i >= 0 else (False,):
                    for side in range(2):
                        add(make(seed, style, label, control, side), split)
    return rows


def select(rows, stats):
    out = []
    for a, b in zip(rows[::2], rows[1::2]):
        if a["ok"] and b["ok"] and stats[a["rel"] + "_" + a["split"]]["passed"]:
            out.append((a, b))
    return out
