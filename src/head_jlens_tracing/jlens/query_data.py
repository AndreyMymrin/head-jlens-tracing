"""Matched three-locker scenes, disjoint dev/test worlds and exact fact offsets."""

import random

from . import locker_data as ld

D_TASKS = ("D", "shuffle")
FIELDS = ld.FIELDS


def world(seed, kind, shuffle):
    rng = random.Random(seed)
    names, letters, items, colors = [
        rng.sample(pool, 3)
        for pool in (
            ["Alice", "Bob", "Tom", "Sam", "Jane", "Jack", "Ben", "Mary"],
            list("KLMNPQ"),
            ["ring", "book", "key", "coin", "pen", "ball", "cup", "hat"],
            ["red", "blue", "green", "yellow", "white", "black"],
        )
    ]
    order = list(range(9))
    if shuffle:
        rng.shuffle(order)
    else:
        order = [
            i for start in (0, 3, 6) for i in rng.sample(range(start, start + 3), 3)
        ]
    assignments = letters.copy()
    contents = items.copy()
    if kind == "A":
        assignments[1] = assignments[0]
    if kind == "B":
        contents[1] = contents[0]
    if kind == "C":
        colors[1] = colors[0]
    for side in (0, 1):
        palette = colors.copy()
        if kind == "E" and side:
            palette[:2] = palette[:2][::-1]
        who = 0 if kind == "E" else side
        facts = [f"{a} has locker {b}." for a, b in zip(names, assignments)]
        facts.extend(f"Locker {a} contains a {b}." for a, b in zip(letters, contents))
        facts.extend(f"The {a} is {b}." for a, b in zip(items, palette))
        name = names[who]
        letter = assignments[who]
        obj = contents[letters.index(letter)]
        answer = palette[items.index(obj)]
        q = " ".join(facts[i] for i in order)
        query = (
            f"What color is the object in {name}'s locker?"
            if seed % 2 == 0
            else f"Which color is the item stored in {name}'s locker?"
        )
        q += " " + query + " Reply with the color only."
        yield {
            "world": seed,
            "kind": kind,
            "template": seed % 2,
            "question": q,
            "name": name,
            "letter": letter,
            "object": obj,
            "answer": answer,
            "aliases": [answer],
            "foil": next(v for v in palette if v != answer),
            "fact_text": [facts[3 + letters.index(l)] for l in assignments[:2]],
            "side": side,
        }


def panel():
    rows = []
    for rel in (*D_TASKS, "A", "B", "C", "E"):
        n = {"D": 128, "shuffle": 64}.get(rel, 48)
        for i in range(-16 if rel in D_TASKS else 0, n):
            seed = (38201 if rel == "shuffle" else 37201) + i
            for v in world(seed, "D" if rel in D_TASKS else rel, rel == "shuffle"):
                rows.append(
                    dict(
                        v,
                        id=len(rows),
                        pair=len(rows) // 2,
                        rel=rel,
                        split="dev" if i < 0 else "test",
                    )
                )
    return rows


def annotate(s, v):
    ld.annotate(s, v)
    text, _ = ld.chain_data.encode_prompt(s.tok, v["question"], s.style)
    bounds = s.tok(
        text, add_special_tokens=s.style == "completion", return_offsets_mapping=True
    ).offset_mapping
    pos = v["chat"][4]
    if (
        s.tok.decode([v["ids"][pos]]) != "\n"
        or s.tok.decode([v["ids"][pos - 1]]) != "assistant"
    ):
        raise ValueError("Unexpected query boundary")
    v["pos"] = pos
    v["facts"] = []
    for fact in v["fact_text"]:
        start = text.index(fact)
        end = start + len(fact)
        ids = [i for i, (lo, hi) in enumerate(bounds) if lo < end and hi > start]
        obj = max(i for i in ids if bounds[i][0] < end - 1)
        v["facts"].append({"span": ids, "object": obj})
    return {"pos": pos, "chat": v["chat"], "facts": v["facts"]}


def schedule(rows, eligible):
    qualified = {v["rel"] for v in eligible}
    plan = {"dev": [], "test": []}
    rng = random.Random(812)
    for rel in sorted(qualified):
        by_split = {"dev": [], "test": []}
        for a, b in zip(rows[::2], rows[1::2]):
            if a["rel"] == rel and a["ok"] and b["ok"]:
                by_split[a["split"]].append((a, b))
        for split, pairs in by_split.items():
            chosen = rng.sample(pairs, min(12, len(pairs))) if rel in D_TASKS else []
            for a, b in pairs:
                for src, dst in [(a, b), (b, a)]:
                    plan[split].append(
                        {
                            "source": src["id"],
                            "donor": dst["id"],
                            "pair": src["pair"],
                            "rel": rel,
                            "world": src["world"],
                            "side": src["side"],
                            "deep": split == "test" and (a, b) in chosen,
                        }
                    )
    return plan
