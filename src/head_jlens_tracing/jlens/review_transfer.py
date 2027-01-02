"""Paired concept transfer, distributed receiver search and bidirectional interchange."""

import logging
import random
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import review_circuit as rc
from .review_circuit import A, B, C, atomic_json, sr

FICTION = [
    "dax",
    "wug",
    "blicket",
    "zorp",
    "mip",
    "glorp",
    "fep",
    "tulver",
    "nisk",
    "plim",
    "vorn",
    "koba",
]
SITES = sr.c.sites(28, 31)


def panel():
    rows = []
    for seed in range(209960, 210160):
        for kind in ("real", "fiction"):
            for side in (0, 1):
                a = sr.c.bd.scene(seed, "D:neutral", side)
                if kind == "fiction":
                    items = random.Random(seed).sample(FICTION, 3)
                    for old, new in zip(a["items"], items):
                        a["question"] = (
                            a["question"]
                            .replace(" a " + old + ".", " a " + new + ".")
                            .replace("The " + old + " is", "The " + new + " is")
                        )
                    a.update(items=items, subjects=items, object=items[side])
                rows.append(
                    dict(
                        a,
                        id=len(rows),
                        pair=len(rows) // 2,
                        rel=kind,
                        country=a["object"],
                        split="dev" if seed < 210000 else "test",
                    )
                )
    return rows


def transfer(x, scale):
    for meta, edits in rc.specificity(x, scale):
        if meta["alpha"] == 1:
            yield meta, edits


def interchange(x):
    # Absolute donor writes for the full patch, matched clean baseline for projections.
    dst = list(range(x.b["pos"], len(x.b["ids"])))
    if len(dst) != len(x.dest):
        raise ValueError("Unaligned chat suffix")
    for sites, region in [([A], "boundary"), (sr.c.TRIPLE, "suffix")]:
        pos = x.dest[:1] if region == "boundary" else x.dest
        jobs = {
            k: []
            for k in (
                "full",
                "color",
                "object",
                "remainder",
                "random",
                "reverse",
                "sham",
            )
        }
        gen = torch.Generator(device=x.u.device).manual_seed(x.a["world"])
        for t in sites:
            z = sr.c.get(x.rec[0], t, 0, pos)
            y = sr.c.get(x.rec[1], t, 0, dst[: len(pos)])
            delta = y - z

            def proj(pair, t=t, delta=delta):
                v = F.normalize(sr.c.axis(x.bank, t, pair), dim=0)
                return (delta @ v)[:, None] * v

            color = proj(x.color)
            rnd = F.normalize(
                torch.randn(z.shape, generator=gen, device=z.device), dim=-1
            )
            for k, d in {
                "full": delta,
                "color": color,
                "object": proj(x.obj),
                "remainder": delta - color,
                "random": rnd * color.norm(dim=-1, keepdim=True),
                "reverse": -color,
                "sham": 0,
            }.items():
                jobs[k].append(
                    (t, pos, (lambda clean, donor=y: donor) if k == "full" else z + d)
                )
        for k, edits in jobs.items():
            yield {"mode": k, "region": region, "alpha": 1}, edits


def factorial(x, groups, alpha):
    edits = sr.perturb(x, sr.vectors(x, sr.c.TRIPLE, "color"), alpha)
    for name, sites in groups.items():
        clamps = [sr.write(x, t, [x.dest[-1]]) for t in sites]
        for fixed in (False, True):
            yield (
                {"mode": name, "fixed": fixed, "alpha": alpha},
                edits + clamps + ([sr.write(x, B, x.dest)] if fixed else []),
            )


def search(x):
    cases = list(factorial(x, {"free": [], **{sr.c.name(t): [t] for t in SITES}}, 1.5))
    margins = []
    for i in range(0, len(cases), 24):
        jobs = [rc.matched(x, ed) for _, ed in cases[i : i + 24]]
        logits, _, _ = sr.forward(x, jobs + [[] for _ in range(25 - len(jobs))], [])
        margins.extend(sr.margin(x, logits)[: len(jobs)].tolist())
    effects = [b - a for a, b in zip(margins[::2], margins[1::2])]
    return {
        sr.c.name(t): effects[0] - v for t, v in zip(SITES, effects[1:], strict=True)
    }


def select(scores):
    ranked = sorted(SITES, key=lambda t: -sum(r[sr.c.name(t)] for r in scores))
    heads = [t for t in ranked if t[1] == "h"]
    groups = {"free": [], "anchor": [C], "mlps": [t for t in ranked if t[1] == "m"]}
    for n in (1, 4, 8, 16):
        groups[f"top{n}"] = heads[:n]
        for j in range(3):
            rng = random.Random(210000 + j)
            control = []
            for t in heads[:n]:
                control.append(
                    rng.choice(
                        [u for u in heads[n:] if u[0] == t[0] and u not in control]
                    )
                )
            groups[f"control{n}_{j}"] = control
    groups["joint"] = heads[:8] + groups["mlps"]
    groups["without_anchor"] = [t for t in heads[:8] if t != C]
    for t in heads[:8]:
        groups["single_" + sr.c.name(t)] = [t]
    return groups


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(210000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)

    def pairs(kind, split):
        if not stats[kind + "_" + split]["passed"]:
            return {}
        return {
            a["world"]: (a, b)
            for a, b in zip(rows[::2], rows[1::2])
            if a["rel"] == kind and a["split"] == split and a["ok"] and b["ok"]
        }

    dev = pairs("real", "dev")
    real = pairs("real", "test")
    fiction = pairs("fiction", "test") if stats["fiction_dev"]["passed"] else {}
    if not dev or not real:
        raise ValueError("Real panel failed behavioral gate")
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, list("LMNQXZ") + FICTION)

    def context(pair):
        x = sr.sel.context(model, s, words, bank, u, pair, {})
        x.words = words
        return x

    with torch.no_grad(), ExitStack() as stack:
        scores = []
        norms = []
        for i, pair in enumerate(dev.values(), 1):
            status("search", index=i, total=len(dev))
            x = context(pair)
            z, y = sr.sel.values(x, A)
            norms.append(float((z - y).norm()))
            scores.append(search(x))
            logging.getLogger(__name__).info("Search %d/%d", i, len(dev))
        groups = select(scores)
        scale = float(torch.tensor(norms).median())
        test = list(real)[:128]
        atomic_json(
            root / "design.json",
            {
                "stats": stats,
                "words": words,
                "groups": groups,
                "scale": scale,
                "dev": list(dev),
                "scores": scores,
                "test": test,
                "matched": [w for w in test if w in fiction],
            },
        )
        logs = {
            k: stack.enter_context(sr.m.journal(root, k))
            for k in ("transfer", "distributed", "interchange")
        }
        counts = {k: 0 for k in logs}

        def save(key, x, cases, **tags):
            cases = list(cases)
            rc.measure(
                x, cases, lambda r: logs[key](dict(r, **tags)), key != "distributed"
            )
            counts[key] += len(cases)

        for i, w in enumerate(test, 1):
            status("test", index=i, total=len(test))
            for kind, data in [("real", real), ("fiction", fiction)]:
                if w not in data:
                    continue
                for direction in (0, 1):
                    x = context(data[w][::-1] if direction else data[w])
                    save(
                        "transfer",
                        x,
                        transfer(x, scale),
                        kind=kind,
                        direction=direction,
                    )
                    save(
                        "interchange", x, interchange(x), kind=kind, direction=direction
                    )
                    if kind == "real" and not direction:
                        for a in (1, 1.5):
                            save("distributed", x, factorial(x, groups, a))
            logging.getLogger(__name__).info("Test %d/%d world %d", i, len(test), w)
    for k, n in counts.items():
        with (root / (k + ".jsonl")).open() as f:
            if sum(1 for _ in f) != n:
                raise ValueError(k + " incomplete")
    atomic_json(root / "counts.json", counts)
