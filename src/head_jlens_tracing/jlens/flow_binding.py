"""Counterbalanced three-way binding with the original value and gate paths."""

import itertools
import logging
import random
from types import SimpleNamespace

import torch

from . import (
    binding_data as bd,
)
from . import (
    binding_path as bp,
)
from . import (
    relay_core as c,
)
from . import (
    relay_rank as rank,
)
from .routes import chain_data, m
from .universal import capture

STYLES = [
    "base",
    "digits",
    "order",
    "items",
    "colors",
    "alias",
    "similar",
    "relation",
    "question",
]
PERMS = list(itertools.permutations(range(3)))
NEW = ["bag", "box", "map", "toy", "jar", "card"]
ALIASES = [("bike", "bicycle"), ("sofa", "couch"), ("gift", "present")]


def scene(seed, style):
    rng = random.Random(seed)
    orig = [
        bd.scene(seed, "D:digits" if style == "digits" else "D:neutral", j)
        for j in range(3)
    ]
    a = orig[0]
    items = a["items"] if style != "items" else rng.sample(NEW, 3)
    subjects = items
    colors = a["colors"]
    if style == "colors":
        colors = colors[1:] + colors[:1]
    if style == "alias":
        items, subjects = map(list, zip(*rng.sample(ALIASES, 3)))
    if style == "similar":
        subjects = items = ["cap", "cup", "can"]
    facts = a["question"].split(" What color")[0].rstrip(".").split(". ")
    if style == "order":
        facts.reverse()
    rows = []
    for index, perm in enumerate(PERMS):
        for j, r in enumerate(orig):
            lines = []
            for line in facts:
                for i, obj in enumerate(a["items"]):
                    if line == f"Locker {a['letters'][i]} contains a {obj}":
                        line = f"Locker {a['letters'][i]} contains a {items[i]}"
                        break
                    if line == f"The {obj} is {a['colors'][i]}":
                        line = f"The {subjects[perm[i]]} is {colors[i]}"
                        if style == "relation":
                            line = f"The tag on the {subjects[perm[i]]} is {colors[i]}"
                        break
                lines.append(line)
            query = r["query"]
            if style == "relation":
                query = f"What color is the tag on the object in {r['name']}'s locker?"
            if style == "question":
                query = (
                    f"Which color belongs to the item stored in {r['name']}'s locker?"
                )
            ans = colors[perm.index(j)]
            rows.append(
                dict(
                    r,
                    items=items,
                    subjects=[subjects[i] for i in perm],
                    object=items[j],
                    colors=colors,
                    query=query,
                    answer=ans,
                    aliases=[ans],
                    rel=style,
                    split="test",
                    perm=index,
                    who=j,
                    question=". ".join(lines)
                    + ". "
                    + query
                    + " Reply with the color only.",
                )
            )
    return rows


def edges():
    pairs = []
    for i in range(18):
        for j in range(i):
            if i // 3 == j // 3:
                pairs.append(("q", i, j))
            if i % 3 == j % 3 and PERMS[i // 3].index(i % 3) != PERMS[j // 3].index(
                j % 3
            ):
                pairs.append(("k", i, j))
    return pairs


def prepare(s, root):
    folder = root / "binding"
    folder.mkdir()
    rows = []
    for style in STYLES:
        for seed in range(99000, 99016):
            for r in scene(seed, style):
                rows.append(dict(r, id=len(rows), pair=len(rows) // 2))
    rows, _ = chain_data.prepare(s, folder, rows)
    report = {}
    jobs = []
    for style in STYLES:
        panel = [r for r in rows if r["rel"] == style]
        groups = [panel[i : i + 18] for i in range(0, len(panel), 18)]
        rates = {}
        for arm in ["q", "k"]:
            ok = [
                g[i]["ok"] and g[j]["ok"]
                for g in groups
                for key, i, j in edges()
                if key == arm
            ]
            rates[arm] = [sum(ok), len(ok)]
        selected = []
        if all(5 * a >= 4 * b for a, b in rates.values()):
            for group in groups:
                if not all(r["ok"] for r in group):
                    continue
                for r in group:
                    bd.annotate(s, r)
                    extra = dict(r, colors=r["colors"][1:])
                    bd.annotate(s, extra)
                    r["sources"].append(extra["sources"][-1])
                if (
                    len({(r["pos"], tuple(r["sources"]), len(r["ids"])) for r in group})
                    == 1
                ):
                    selected.append(group[0]["world"])
                    jobs.append(group)
                if len(selected) == 6:
                    break
        report[style] = {"rates": rates, "selected": selected}
        logging.getLogger(__name__).info("Binding %s %s", style, report[style])
    m.atomic_json(root / "families.json", report)
    return jobs


def evaluate(model, s, group, words, bank, logs):
    a = group[0]
    rec, _, rope = bp.record(model, a, group[3], True)
    path = bp.Path(model, rec, rope, a, True)
    ids = [0, 1, 2, 3, 6, 9, 12, 15]
    x = capture(model, torch.cat([c.cp.sequence(group[i]) for i in ids]), True)[
        "input", 23
    ]
    q, k, v, gate = path.base
    dest, src = path.dest, path.src
    cases = {}
    stats = {}
    for i, r in enumerate(group):
        q1, k1 = q.clone(), k.clone()
        q1[:, :, dest] = path.qkv(x[r["who"] : r["who"] + 1, dest], dest)[0]
        j = ids.index(i // 3 * 3)
        k1[:, :, src] = path.qkv(x[j : j + 1, src], src)[1]
        z, _ = path.out([q1, k1, v, gate])
        cases[str(i)] = (rank.route_jobs(path, (z - path.z)[0]), None)
        logits = q1[:, :, dest] @ k1.transpose(-1, -2) * path.att.scaling
        mask = (
            torch.arange(k.size(2), device=k.device)
            > torch.tensor(dest, device=k.device)[:, None]
        )
        delta = (z - path.z)[0]

        def scores(names, delta=delta):
            axes = bank[23, "h"][0, [words.index(n) for n in names]][:, c.HEADS]
            return torch.einsum("phd,chd->phc", delta, axes).tolist()

        stats[str(i)] = {
            "style": r["rel"],
            "perm": r["perm"],
            "who": r["who"],
            "expected": r["answer"],
            "object_scores": scores(a["items"]),
            "color_scores": scores(a["colors"]),
            "attention": logits.masked_fill(mask, -torch.inf)
            .softmax(-1)[0, :, :, src]
            .tolist(),
            "keys": logits[0, :, :, src].tolist(),
        }

    def record(row):
        i = int(row["mode"])
        row.update(stats[row["mode"]], success=chain_data.hit(row["raw"], group[i]))
        logs["binding"](row)

    ctx = SimpleNamespace(
        model=model,
        s=s,
        a=a,
        b=group[1],
        bank=bank,
        dest=dest,
        logs={"binding": record},
        obj=[words.index(r["object"]) for r in group[:2]],
        color=[words.index(r["answer"]) for r in group[:2]],
    )
    c.evaluate(ctx, "binding", cases)
