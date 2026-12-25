"""Paired worlds for intervention-based semantic tracing. All field indices are zero based."""

import random
import re

from . import query_data as old

FIELDS = old.FIELDS
KINDS = "ABCDEFGHR"
UP = [(l, "h", h) for l, h in [(15, 11), (17, 5), (15, 1), (15, 2)]]
CTRL = [(15, "h", 0), (17, "h", 0), (15, "h", 3), (15, "h", 4)]


def world(seed, kind):
    rng = random.Random(seed)
    names, letters, items, colors = [
        rng.sample(pool, n)
        for pool, n in (
            (["Alice", "Bob", "Tom", "Sam", "Jane", "Jack", "Ben", "Mary"], 3),
            (list("KLMNPQ"), 3),
            (["ring", "book", "key", "coin", "pen", "ball", "cup", "hat"], 3),
            (["red", "blue", "green", "yellow", "white", "black"], 5),
        )
    ]
    order = list(range(9))
    shuffled = seed % 2
    if shuffled:
        rng.shuffle(order)
    else:
        order = [
            j for start in (0, 3, 6) for j in rng.sample(range(start, start + 3), 3)
        ]
    template = (seed // 2) % 4
    for side in (0, 1):
        who = side if kind in "ABCDR" else 0
        assigns = letters.copy()
        contents = items.copy()
        palette = colors[:3]
        if kind == "A":
            assigns[1] = assigns[0]
        if kind in "BG":
            contents[1] = contents[0]
        if kind in "CFH":
            palette[1] = palette[0]
        if kind == "R":
            palette[:2] = colors[3:5]
        if side and kind in "GH":
            assigns[:2] = assigns[:2][::-1]
        if side and kind == "F":
            contents[:2] = contents[:2][::-1]
        if side and kind == "E":
            palette[:2] = palette[:2][::-1]
        facts = [f"{a} has locker {b}." for a, b in zip(names, assigns)]
        facts += [f"Locker {a} contains a {b}." for a, b in zip(letters, contents)]
        facts += [f"The {a} is {b}." for a, b in zip(items, palette)]
        name = names[who]
        letter = assigns[who]
        obj = contents[letters.index(letter)]
        ans = palette[items.index(obj)]
        query = [
            f"What color is the object in {name}'s locker?",
            f"Which color is the item stored in {name}'s locker?",
            f"What is the color of the item in {name}'s locker?",
            f"Which color is the object inside {name}'s locker?",
        ][template]
        if kind == "lookup":
            query = f"What object is in locker {letter}?"
            ans = obj
        if kind == "explicit":
            query = f"What color is the {obj}?"
        question = (
            " ".join(facts[i] for i in order)
            + " "
            + query
            + " Reply with the "
            + ("object" if kind == "lookup" else "color")
            + " only."
        )
        yield {
            "rel": kind,
            "world": seed,
            "side": side,
            "template": template,
            "shuffle": shuffled,
            "name": name,
            "letter": letter,
            "object": obj,
            "answer": ans,
            "aliases": [ans],
            "foil": next(v for v in palette if v != ans),
            "question": question,
            "query": query,
            "fact_text": facts[3:5],
            "letters": letters,
            "items": items,
        }


def panel():
    rows = []
    for kind in [*KINDS, "lookup", "explicit"]:
        for i in range(-32, 0 if len(kind) > 1 else 128):
            for r in world(62720 + i, kind):
                rows.append(
                    dict(
                        r,
                        id=len(rows),
                        pair=len(rows) // 2,
                        split="dev" if i < 0 else "test",
                    )
                )
    return rows


def schedule(rows):
    stats, _ = old.ld.chain_data.qualify(rows)
    plan = {"dev": [], "test": []}
    rng = random.Random(813)
    for k in [*KINDS, "lookup", "explicit"]:
        if not stats[k + ("_test" if k in KINDS else "_dev")]["passed"]:
            continue
        pairs = [
            (a, b)
            for a, b in zip(rows[::2], rows[1::2])
            if a["rel"] == k and a["ok"] and b["ok"]
        ]
        test = [a["world"] for a, b in pairs if a["split"] == "test"]
        deep = set(rng.sample(test, min(len(test), 32)))
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                plan[a["split"]].append(
                    {
                        "source": x["id"],
                        "donor": y["id"],
                        "world": x["world"],
                        "side": x["side"],
                        "rel": k,
                        "deep": x["world"] in deep,
                    }
                )
    return plan


def annotate(s, row):
    # Store both physical fact spans. In A, E and F the two queries refer to the same locker.
    old.annotate(s, row)
    text, _ = old.ld.chain_data.encode_prompt(s.tok, row["question"], s.style)
    offsets = s.tok(
        text, add_special_tokens=s.style == "completion", return_offsets_mapping=True
    ).offset_mapping
    start = text.index(row["question"])
    stop = text.index(row["query"], start)

    def tokens(regex, lo, hi):
        spans = [
            (lo + m.start(), lo + m.end()) for m in re.finditer(regex, text[lo:hi])
        ]
        return [
            i
            for i, (l, h) in enumerate(offsets)
            if any(l < b and h > a for a, b in spans)
        ]

    def terms(words):
        return r"\b(?:" + "|".join(words) + r")\b"

    name = tokens(terms([row["name"]]), stop, start + len(row["question"]))
    row["groups"] = {
        "names": tokens(
            terms(["Alice", "Bob", "Tom", "Sam", "Jane", "Jack", "Ben", "Mary"]),
            start,
            stop,
        ),
        "letters": tokens(terms(row["letters"]), start, stop),
        "objects": tokens(terms(row["items"]), start, stop),
        "asked": name,
        "other": [
            i
            for i in tokens(r".+", stop, start + len(row["question"]))
            if i not in name
        ],
        "chat": row["chat"],
        "query": [row["pos"]],
        "early": [row["pos"] - 14],
        "all": list(range(len(row["ids"]))),
    }
    if not name or not all(row["groups"].values()):
        raise ValueError("Missing token groups")
