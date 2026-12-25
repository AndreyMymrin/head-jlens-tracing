"""Independent aligned worlds for testing semantic roles and token position."""

import random

from . import trace_data as base
from .routes import chain_data

ROLES = ("G", "F", "E")
SHIFTS = ("front", "back", "long_front", "long_back")
KINDS = ("D", "C", *ROLES, "R", *SHIFTS)
SEED = 79200
DEV = 32
TEST = 128
INTENSIVE = 32


def panel(dev=DEV, test=TEST):
    rows = []
    for rel in KINDS:
        for i in range(-dev, test):
            for r in base.world(SEED + i, "D" if rel in SHIFTS else rel):
                if rel in SHIFTS:
                    # Move the same neutral sentence across the question within a pair.
                    hint = (
                        "Use the facts above."
                        if not rel.startswith("long")
                        else "Use only the facts in the list above to determine your answer."
                    )
                    question = r["query"]
                    text = (
                        hint + " " + question
                        if rel.endswith("front")
                        else question + " " + hint
                    )
                    r["question"] = r["question"].replace(question, text)
                r.update(
                    rel=rel,
                    id=len(rows),
                    pair=len(rows) // 2,
                    split="test" if i >= 0 else "dev",
                )
                rows.append(r)
    return rows


def prepare(s, rows):
    for r in rows:
        base.annotate(s, r)
        r["offsets"] = [i - r["pos"] for i in r["groups"]["asked"]]
    for a, b in zip(rows[::2], rows[1::2]):
        if (a["pos"], len(a["ids"]), a["offsets"]) != (
            b["pos"],
            len(b["ids"]),
            b["offsets"],
        ):
            raise ValueError("Unaligned pair " + str(a["pair"]))


def schedule(rows, limit=INTENSIVE):
    """Only test-eligible families. Sample complete pairs, never individual directions."""
    stats, _ = chain_data.qualify(rows)
    allowed = {k for k in KINDS if stats[k + "_test"]["passed"]}
    good = {split: {k: set() for k in KINDS} for split in ("dev", "test")}
    for a, b in zip(rows[::2], rows[1::2]):
        if a["ok"] and b["ok"] and a["rel"] in allowed:
            good[a["split"]][a["rel"]].add(a["world"])

    def common(split, kinds):
        return set.intersection(*(good[split][k] for k in kinds))

    def sample(worlds):
        # Common ordering keeps paired contrasts aligned without conditioning D on R.
        pool = sorted(worlds)
        random.Random(961).shuffle(pool)
        return sorted(pool[:limit])

    test = good["test"]
    plans = {
        "dev_d": sorted(good["dev"]["D"]),
        "dev_roles": sorted(common("dev", ROLES)),
        "d": sample(test["D"]),
        "roles": sample(common("test", ROLES)),
        "c": sample(test["C"]),
        "remap": sorted(test["R"] & set(sample(test["D"]))),
        "short": sample(common("test", SHIFTS[:2])),
        "long": sample(common("test", SHIFTS[2:])),
    }
    return {"stats": stats, "allowed": sorted(allowed), "worlds": plans}


def jobs(plan):
    w = plan["worlds"]
    for stage, rels in (
        ("dev_d", ("D",)),
        ("dev_roles", ROLES),
        ("d", ("D",)),
        ("c", ("C",)),
        ("roles", ROLES),
        ("short", SHIFTS[:2]),
        ("long", SHIFTS[2:]),
    ):
        for world in w[stage]:
            for side in range(2):
                for rel in rels:
                    yield {"stage": stage, "rel": rel, "world": world, "side": side}


def references(rows, a, b, words):
    """Use the same three oriented contrasts in G, F and E, including unchanged labels."""
    if a["rel"] in ROLES:
        a, b = [rows["D", a["world"], i] for i in (a["side"], 1 - a["side"])]
    return [words.index(r[k]) for k in base.FIELDS for r in (a, b)]
