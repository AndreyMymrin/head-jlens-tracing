"""Five matched interchange tests on held-out object and color pairs."""

import itertools
import logging
import random
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import review_circuit as rc
from .review_circuit import atomic_json, sr

log = logging.getLogger(__name__)
HEADS = sr.c.TRIPLE
CANDIDATES = sr.c.sites(24, 31)
COLORS = sr.c.bd.TASK[14:]
LETTERS = list("LMNQXZ")
FORMS = ("color", "object", "locker", "paraphrase", "remap")


def heldout(a):
    def distance(vocab, pair):
        i, j = map(vocab.index, pair[:2])
        return min((i - j) % len(vocab), (j - i) % len(vocab))

    return distance(COLORS, a["colors"]) == 1, distance(sr.c.bd.ITEMS, a["items"]) <= 3


def panel():
    rows = []
    for split, start, n in [("dev", 220000, 96), ("test", 230000, 120)]:
        count = 0
        for seed in range(start, start + 9000):
            if heldout(sr.c.bd.scene(seed, "D:neutral", 0)) != (split == "test",) * 2:
                continue
            if split == "test":
                candidate = sr.c.bd.scene(seed, "D:neutral", 0)
                candidate["colors"][1:] = candidate["colors"][1:][::-1]
                if not heldout(candidate)[0]:
                    continue
            for form in FORMS if split == "test" else ("color",):
                for side in (0, 1):
                    a = sr.c.bd.scene(seed, "D:neutral", side)
                    facts = a["question"].split(a["query"])[0]
                    if form == "remap":
                        old = a["colors"]
                        a["colors"] = [old[0], old[2], old[1]]
                        for obj, c, d in zip(a["items"], old, a["colors"], strict=True):
                            facts = facts.replace(
                                f"The {obj} is {c}.", f"The {obj} is {d}."
                            )
                    a.update(color=a["colors"][side], locker=a["letter"])
                    q, suffix = {
                        "object": (
                            f"What object is in {a['name']}'s locker?",
                            "object",
                        ),
                        "locker": (f"Which locker does {a['name']} have?", "letter"),
                        "paraphrase": (
                            f"What is the color of the item in {a['name']}'s locker?",
                            "color",
                        ),
                    }.get(form, (a["query"], "color"))
                    ans = a[form if form in ("object", "locker") else "color"]
                    a.update(
                        query=q,
                        question=facts + q + f" Reply with the {suffix} only.",
                        answer=ans,
                        aliases=[ans],
                        country=a["object"],
                        rel=form,
                        split=split,
                        id=len(rows),
                        pair=len(rows) // 2,
                    )
                    rows.append(a)
            count += 1
            if count == n:
                break
        if count != n:
            raise ValueError("Panel underfilled")
    return rows


def captures(x):
    dest = list(range(x.b["pos"], len(x.b["ids"])))
    if len(dest) != len(x.dest) or len(dest) < 3:
        raise ValueError("Chat alignment")
    return torch.stack(
        [
            torch.stack([sr.c.get(rec, t, 0, pos) for t in HEADS])
            for rec, pos in zip(x.rec, [x.dest, dest], strict=True)
        ]
    )


def fit_baselines(z, labels):
    # N paired prompt sides x heads x positions x head width.
    y = F.one_hot(labels, len(COLORS)).float()
    if not (y.sum(0) > 0).all():
        raise ValueError("Missing development colors")
    z = z.permute(1, 2, 0, 3).double()
    z = z - z.mean(-2, keepdim=True)
    y = y.double()
    means = (y.T @ z) / y.sum(0)[:, None]
    gram = z @ z.transpose(-1, -2)
    penalty = gram.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True).unsqueeze(-1) * 0.1
    eye = torch.eye(len(labels), device=z.device)
    coef = torch.linalg.solve(
        gram + penalty.clamp_min(1e-9) * eye, y.expand(*gram.shape[:2], -1, -1)
    )
    return {"mean": means.float(), "probe": (coef.transpose(-1, -2) @ z).float()}


def project(delta, v):
    v = F.normalize(v, dim=-1)
    return (delta * v).sum(-1, keepdim=True) * v


def parts(x, base, z=None):
    z = captures(x) if z is None else z
    delta = z[1] - z[0]

    def axis(key):
        return torch.stack([sr.c.axis(x.bank, t, key) for t in HEADS])[:, None]

    v = axis(x.color)
    out = {
        "j": project(delta, v),
        "object": project(delta, axis(x.obj)),
        "locker": project(delta, axis(sr.pairs(x)["locker"])),
    }
    out["remainder"] = delta - out["j"]
    out["object_rest"] = delta - out["object"]
    out["locker_rest"] = delta - out["locker"]
    d = torch.stack([F.normalize(sr.sel.direct(x, t), dim=-1) for t in HEADS])
    out["direct"] = project(delta, (d[:, x.color[1]] - d[:, x.color[0]])[:, None])
    i, j = [COLORS.index(r["color"]) for r in (x.a, x.b)]
    for name, w in base.items():
        out[name] = project(delta, w[:, :, j] - w[:, :, i])
    gen = torch.Generator(device=z.device).manual_seed(x.a["world"])
    rnd = torch.randn(delta.shape, device=z.device, generator=gen)
    out["random"] = project(delta, rnd)
    out["matched_random"] = out["j"].norm(dim=-1, keepdim=True) * F.normalize(
        rnd, dim=-1
    )
    out["wrong"] = project(delta, axis([x.color[0], x.words.index(x.a["colors"][2])]))
    out["sham"] = torch.zeros_like(delta)
    return out


def edit(x, d, heads=(0, 1, 2), idx=None, absolute=False):
    idx = list(range(len(x.dest))) if idx is None else idx
    pos = [x.dest[i] for i in idx]

    def apply(v):
        if absolute:
            return lambda clean: v
        return lambda clean: clean + v

    return [(HEADS[h], pos, apply(d[h, idx])) for h in heads]


def masks(n):
    bins = [[0], list(range(1, n - 1)), [n - 1]]
    for nh, np in itertools.product(range(1, 8), repeat=2):
        yield (
            nh,
            np,
            [i for i in range(3) if nh >> i & 1],
            [j for i, b in enumerate(bins) if np >> i & 1 for j in b],
        )


def clamp(x, sites, final=False):
    return [(t, x.dest[-1:] if final else x.dest, lambda clean: clean) for t in sites]


def screen(x, j):
    sender = edit(x, j)
    jobs = [sender] + [sender + clamp(x, [t]) for t in CANDIDATES]
    values = []
    for i in range(0, len(jobs), 24):
        batch = jobs[i : i + 24]
        logits, _, _ = sr.forward(x, batch + [[] for _ in range(25 - len(batch))], [])
        m = sr.margin(x, logits)
        values.extend((m[: len(batch)] - m[-1]).tolist())
    return [values[0] - v for v in values[1:]]


def select(scores):
    rank = sorted(
        zip(
            torch.tensor(scores, dtype=torch.float32).mean(0).tolist(),
            CANDIDATES,
            strict=True,
        ),
        reverse=True,
    )
    heads = [t for _, t in rank if t[1] == "h"]
    mlps = [t for _, t in rank if t[1] == "m"]
    groups = {
        "free": [],
        "B": [rc.B],
        "C": [rc.C],
        "BC": [rc.B, rc.C],
        "mlp": mlps[:2],
        "joint": heads[:8] + mlps[:2],
        "opposing": heads[-4:],
    }
    for n in (1, 4, 8):
        groups[f"top{n}"] = heads[:n]
        for j in range(3):
            rng = random.Random(230000 + j)
            control = []
            for t in heads[:n]:
                control.append(
                    rng.choice(
                        [u for u in heads[n:] if u[0] == t[0] and u not in control]
                    )
                )
            groups[f"ctrl{n}_{j}"] = control
    return groups


def tests(x, base, groups, region, donor=None):
    z = captures(x)
    parts0 = parts(x, base, z)
    full = edit(x, z[1], absolute=True)
    j = parts0["j"]
    if region == "color":
        for k, v in parts0.items():
            yield {"stage": "benchmark", "mode": k, "norm": float(v.norm())}, edit(x, v)
        yield (
            {"stage": "benchmark", "mode": "full", "norm": float((z[1] - z[0]).norm())},
            full,
        )
        for nh, np, hs, idx in masks(len(x.dest)):
            yield (
                {"stage": "positions", "mode": "j", "heads": nh, "positions": np},
                edit(x, j, hs, idx),
            )
        for k, sites in groups.items():
            yield {"stage": "trace", "mode": k}, edit(x, j) + clamp(x, sites)
        yield (
            {"stage": "trace", "mode": "top8_final"},
            edit(x, j) + clamp(x, groups["top8"], True),
        )
    elif region in ("locker", "object"):
        for mode in (
            "object",
            "locker",
            "j",
            region + "_rest",
            "sham",
            "matched_random",
        ):
            yield {"stage": "intermediate", "mode": mode}, edit(x, parts0[mode])
        yield {"stage": "intermediate", "mode": "full"}, full
    else:
        for k in (
            "j",
            "direct",
            "mean",
            "probe",
            "object",
            "locker",
            "remainder",
            "sham",
            "matched_random",
        ):
            yield {"stage": "generalization", "mode": k}, edit(x, parts0[k])
        yield {"stage": "generalization", "mode": "full"}, full
        if donor is not None:
            for k in ("j", "object", "locker", "direct", "matched_random", "delta"):
                yield (
                    {"stage": "generalization", "mode": "frozen_" + k},
                    edit(x, donor[k]),
                )


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(230000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)

    def pairs(form, split):
        if not stats[form + "_" + split]["passed"]:
            return {}
        return {
            a["world"]: (a, b)
            for a, b in zip(rows[::2], rows[1::2])
            if a["rel"] == form and a["split"] == split and a["ok"] and b["ok"]
        }

    dev = pairs("color", "dev")
    data = {form: pairs(form, "test") for form in FORMS}
    if not dev or not data["color"]:
        raise ValueError("Color gate failed")
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, LETTERS)

    def context(pair):
        x = sr.sel.context(model, s, words, bank, u, pair, {})
        x.words = words
        return x

    with torch.no_grad(), ExitStack() as stack:
        dev_z = []
        labels = []
        scores = []
        for i, pair in enumerate(dev.values(), 1):
            status("development", index=i, total=len(dev))
            x = context(pair)
            z = captures(x)
            dev_z.append(z)
            labels.extend(COLORS.index(r["answer"]) for r in pair)
            if i <= 16:
                scores.append(screen(x, parts(x, {}, z)["j"]))
            log.info("Development %d/%d", i, len(dev))
        base = fit_baselines(torch.cat(dev_z), torch.tensor(labels, device=u.device))
        groups = select(scores)
        worlds = list(data["color"])[:96]
        atomic_json(
            root / "design.json",
            {
                "stats": stats,
                "words": words,
                "heads": HEADS,
                "groups": groups,
                "screen": scores,
                "candidates": CANDIDATES,
                "development": list(dev),
                "worlds": worlds,
                "coverage": {k: [w for w in worlds if w in v] for k, v in data.items()},
            },
        )
        logs = {
            k: stack.enter_context(sr.m.journal(root, k))
            for k in (
                "benchmark",
                "intermediate",
                "positions",
                "generalization",
                "trace",
            )
        }
        counts = dict.fromkeys(logs, 0)
        for i, w in enumerate(worlds, 1):
            status("test", index=i, total=len(worlds))
            for direction in (0, 1):
                frozen = None
                for form in FORMS:
                    if w not in data[form] or (direction and form == "remap"):
                        continue
                    pair = data[form][w]
                    x = context(pair[::-1] if direction else pair)
                    if form == "color":
                        z = captures(x)
                        frozen = parts(x, base, z)
                        frozen["delta"] = z[1] - z[0]
                        original = x.b["color"]

                    def save(row, form=form, direction=direction, original=original):
                        k = row["stage"]
                        logs[k](
                            dict(
                                row,
                                form=form,
                                direction=direction,
                                original_target=original,
                            )
                        )
                        counts[k] += 1

                    rc.measure(x, tests(x, base, groups, form, frozen), save, True)
            log.info("Test %d/%d world %d", i, len(worlds), w)
    for k, n in counts.items():
        path = root / (k + ".jsonl")
        if n and sum(1 for _ in path.open()) != n:
            raise ValueError(k + " incomplete")
    atomic_json(root / "counts.json", counts)
