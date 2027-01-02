"""Paired intervention, object specificity and switch-threshold study."""

import logging
import random
from contextlib import ExitStack
import torch
import torch.nn.functional as F
from . import signed_response as sr
from .universal import atomic_json

A = sr.sel.H
B = sr.H
C = sr.LAST
D = (31, "h", 14)
GRID = tuple(k / 20 for k in range(20, 41))
LENSES = (B, C, D)
METHODS = ("j_object", "direct_object", "activation", "random", "j_color", "j_third")


def panel():
    rows = []
    for seed in range(199968, 200320):
        for side in (0, 1):
            a = sr.c.bd.scene(seed, "D:neutral", side)
            rows.append(
                dict(
                    a,
                    id=len(rows),
                    pair=len(rows) // 2,
                    country=a["object"],
                    rel="locker",
                    split="test" if seed >= 200000 else "dev",
                )
            )
    return rows


def patches(x):
    return {
        key: sr.write(x, t, x.dest if t[0] == 27 else [x.dest[-1]])
        for key, t in [("b", B), ("c", C), ("p", (27, "h", 5)), ("q", (30, "h", 22))]
    }


def mediation(x):
    p = patches(x)
    v = sr.vectors(x, sr.c.TRIPLE, "color")
    for a in (0, -1.5, 1.5):
        for mode in ("", "b", "c", "bc", "p", "pc", "q", "bq", "pq"):
            yield (
                dict(alpha=a, mode=mode or "free"),
                sr.perturb(x, v, a) + [p[m] for m in mode],
            )


def challenge(x, doses):
    for name, v in sr.treatments(x).items():
        for fixed in (False, True):
            yield (
                dict(alpha=doses[name], mode=name, fixed=fixed),
                sr.perturb(x, v, doses[name])
                + ([sr.write(x, B, x.dest)] if fixed else []),
            )


def dense(x):
    v = sr.vectors(x, sr.c.TRIPLE, "color")
    ctrl = random.Random(x.a["world"]).choice([h for h in range(16) if h != 4])
    for a in (0, *GRID):
        for name, t in (("free", None), ("fixed", B), ("control", (27, "h", ctrl))):
            edits = sr.perturb(x, v, a)
            if t:
                edits.append(sr.write(x, t, x.dest))
            yield dict(alpha=a, mode=name, control=ctrl), edits


def specificity(x, scale):
    z, y = sr.sel.values(x, A)
    third = x.words.index(x.a["items"][2])
    u = F.normalize(sr.sel.direct(x, A), dim=-1)
    gen = torch.Generator(device=z.device).manual_seed(x.a["world"])
    vectors = [
        sr.c.axis(x.bank, A, x.obj),
        u[x.obj[1]] - u[x.obj[0]],
        (y - z)[0],
        torch.randn(z.shape[-1], generator=gen, device=z.device),
        sr.c.axis(x.bank, A, x.color),
        sr.c.axis(x.bank, A, [x.obj[0], third]),
    ]
    for method, v in zip(METHODS, vectors, strict=True):
        if not v.norm().item() > 0:
            raise ValueError("Empty direction")
        for a in (-0.25, 0.25, 1):
            yield (
                dict(alpha=a, mode=method),
                [(A, [x.dest[0]], z + a * scale * F.normalize(v, dim=0))],
            )


def matched(x, edits):
    # The last row is always clean. Apply sender deltas to that row's
    # prefill output, and copy receiver clamps directly from it.
    out = []
    for t, pos, value in edits:
        if callable(value):
            out.append((t, pos, value))
        elif t[0] == 23:
            delta = value - sr.c.get(x.rec[0], t, 0, pos)
            out.append((t, pos, lambda clean, d=delta: clean + d))
        else:
            out.append((t, pos, lambda clean: clean))
    return out


def measure(x, cases, log, rich=False):
    cases = list(cases)
    record = [t[:2] for t in LENSES]
    direct = (
        {t: F.normalize(sr.sel.direct(x, t), dim=-1) for t in LENSES} if rich else {}
    )
    for start in range(0, len(cases), 24):
        batch = cases[start : start + 24]
        logits, raw, rec = sr.forward(
            x,
            [matched(x, ed) for _, ed in batch] + [[] for _ in range(25 - len(batch))],
            record,
            True,
        )
        margin = sr.margin(x, logits).tolist()
        fields = {}
        for t in LENSES:
            z = rec[t[:2]][:, [x.dest[0], x.dest[-1]], t[2]].float()
            dz = z - z[-1]
            name = sr.c.name(t)
            fields[name] = (dz @ sr.c.axis(x.bank, t, x.color)).tolist()
            if rich:
                for key, w in [("j", x.bank[t[:2]][0, :, t[2]]), ("direct", direct[t])]:
                    fields[name + "_" + key] = (dz @ w.T).tolist()
        for i, (meta, _) in enumerate(batch):
            log(
                dict(
                    **meta,
                    world=x.a["world"],
                    eligible=sr.chain_data.hit(raw[-1], x.a),
                    raw=raw[i],
                    clean=raw[-1],
                    hit=sr.chain_data.hit(raw[i], x.b),
                    correct=sr.chain_data.hit(raw[i], x.a),
                    margin=margin[i],
                    shift=margin[i] - margin[-1],
                    response={k: v[i] for k, v in fields.items()},
                )
            )


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(200000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)
    if not all(v["passed"] for v in stats.values()):
        raise ValueError("Behavior below 80%")

    def pairs(split):
        return [
            (a, b)
            for a, b in zip(rows[::2], rows[1::2])
            if a["split"] == split and a["ok"] and b["ok"]
        ]

    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, list("LMNQXZ"))

    def context(pair):
        x = sr.sel.context(model, s, words, bank, u, pair, {})
        x.words = words
        return x

    with torch.no_grad(), ExitStack() as stack:
        dev = pairs("dev")
        test = pairs("test")[:256]
        norms = []
        calibration = []
        for pair in dev:
            devx = context(pair)
            scores = {}
            for name, v in sr.treatments(devx).items():
                edits = [
                    matched(
                        devx, sr.perturb(devx, v, a) + [sr.write(devx, B, devx.dest)]
                    )
                    for a in sr.GRID
                ]
                logits, _, _ = sr.forward(
                    devx, edits + [[] for _ in range(25 - len(edits))], []
                )
                margins = sr.margin(devx, logits)[: len(edits)]
                scores[name] = (margins - margins[0]).tolist()
            calibration.append(scores)
            z, y = sr.sel.values(devx, A)
            norms.append(float((z - y).norm()))
        means = {
            k: torch.tensor([r[k] for r in calibration]).mean(0).tolist()
            for k in calibration[0]
        }
        doses = {k: sr.choose(v) for k, v in means.items()}
        scale = float(torch.tensor(norms).median())
        if not scale > 0:
            raise ValueError("Invalid scale")
        atomic_json(
            root / "design.json",
            dict(
                doses=doses,
                calibration=calibration,
                damage_grid=sr.GRID,
                words=words,
                grid=GRID,
                scale=scale,
                stats=stats,
                development=[a["world"] for a, b in dev],
                test=[
                    dict(world=a["world"], objects=a["items"], colors=a["colors"])
                    for a, b in test
                ],
            ),
        )
        jobs = {
            "challenge": lambda x: challenge(x, doses),
            "mediation": mediation,
            "specificity": lambda x: specificity(x, scale),
            "dense": dense,
        }
        logs = {k: stack.enter_context(sr.m.journal(root, k)) for k in jobs}
        for i, pair in enumerate(test, 1):
            status("interventions", index=i, total=len(test))
            logging.info("World %d/%d seed %d", i, len(test), pair[0]["world"])
            x = context(pair)
            for k, fn in jobs.items():
                measure(x, fn(x), logs[k], k == "specificity")
        for key, n in [
            ("challenge", 10),
            ("mediation", 27),
            ("specificity", 18),
            ("dense", 66),
        ]:
            with (root / (key + ".jsonl")).open() as f:
                if sum(1 for line in f) != n * len(test):
                    raise ValueError(key + " incomplete")
