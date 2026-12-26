"""MLP and positional mediation, opposition and adaptive recovery."""

import torch

from . import relay_core as c
from .relay_rank import write_edit


def locations(ctx):
    return {
        "boundary": ctx.dest[:1],
        "middle": ctx.dest[1:-1],
        "last": ctx.dest[-1:],
        "suffix": ctx.dest,
        "all": list(range(len(ctx.a["ids"]))),
    }


def neural(ctx, dev):
    rec = ctx.rec["q"]
    p = ctx.a["pos"]
    v = rec["neurons", 19][:, p].float()
    w = ctx.model.layers[19].mlp.down_proj.weight.detach().float()
    delta = v[1] - v[0]
    vec = c.axis(ctx.bank, (19, "m", 0), ctx.obj)
    qgrad = ctx.grads["qk"]["mlp", 19][0, p].float()
    scores = torch.stack([delta * (vec @ w), delta * (qgrad @ w)])
    if dev is None:
        return scores.cpu()
    cases = {}
    for label, ids in dev.items():
        for n in [16, 128]:
            sel = ids[:n]
            for row in (0, 1):
                cases[f"{label}_{n}_{row}"] = (
                    [],
                    ctx.query if row == 0 else None,
                    (sel, v[row, sel]),
                )
            ctx.logs["neurons"](
                {
                    "world": ctx.a["world"],
                    "selection": label,
                    "budget": n,
                    "sums": scores[:, sel].sum(1).tolist(),
                    "total": scores.sum(1).tolist(),
                }
            )
    c.evaluate(ctx, "neural", cases)


def freeze(scores):
    avg = torch.stack(scores).abs().mean(0)
    gen = torch.Generator().manual_seed(8602)
    return {
        "j": avg[0].topk(128).indices.tolist(),
        "qk": avg[1].topk(128).indices.tolist(),
        "random": torch.randperm(avg.size(1), generator=gen)[:128].tolist(),
    }


def mediation(ctx):
    cases = {"query": ([], ctx.query)}
    rec = ctx.rec["q"]
    for label, idx in locations(ctx).items():
        for ls in [(19,), (20,), (21,), (22,), (19, 21, 22), (19, 20, 21, 22)]:
            key = label + "_" + "-".join(map(str, ls))
            for row in [0, 1]:
                cases[key + "_" + str(row)] = (
                    [write_edit(rec, (l, "m", 0), idx, row) for l in ls],
                    ctx.query if row == 0 else None,
                )
        for row in [0, 1]:
            cases[f"{label}_triple_{row}"] = (
                [write_edit(rec, t, idx, row) for t in c.TRIPLE],
                ctx.query if row == 0 else None,
            )
    for l in range(19, 23):
        for t in c.sites(l, l + 1):
            a = c.get(rec, t, 0, ctx.dest)
            delta = c.get(rec, t, 1, ctx.dest) - a
            estimates = torch.stack(
                [
                    torch.stack(
                        [
                            delta @ c.axis(ctx.bank, t, pair, j)
                            for pair in (ctx.obj, ctx.color)
                        ]
                    )
                    for j in range(3)
                ]
            )
            ctx.logs["omega"](
                {
                    "world": ctx.a["world"],
                    "site": c.name(t),
                    "values": estimates.tolist(),
                }
            )
    for l in range(19, 23):
        for i, pos in enumerate(ctx.dest):
            t = (l, "m", 0)
            cases[f"point_{l}_{i}"] = ([write_edit(rec, t, [pos], 0)], ctx.query)
    c.evaluate(ctx, "mediation", cases)


def opposition(ctx):
    cases = {}
    rec = ctx.rec["q"]
    p = ctx.dest
    clean_query = ctx.clean_query
    for dose in [0, 0.5, 1, 1.5]:
        q = clean_query + dose * (ctx.query - clean_query)
        for t in [c.OPP, (20, "h", 0), (20, "h", 29)]:
            orig = c.get(rec, t, 0, p)
            for name, v in [
                ("clean", orig),
                ("induced", c.get(rec, t, 1, p)),
                ("zero", orig * 0),
            ]:
                cases[f"d{dose}_{c.name(t)}_{name}"] = ([(t, p, v)], q)
        cases[f"d{dose}_free"] = ([], q)
    # Restore the original opposition head on a real alternative question.
    c.evaluate(ctx, "opposition", cases)
    from copy import copy

    natural = copy(ctx)
    natural.a, natural.b = ctx.b, ctx.a
    natural.color = ctx.color[::-1]
    natural.obj = ctx.obj[::-1]
    trials = {"clean": ([], None)}
    for t in [c.OPP, (20, "h", 0), (20, "h", 29)]:
        trials[c.name(t)] = ([write_edit(rec, t, p, 0)], None)
        trials[c.name(t) + "_zero"] = ([(t, p, c.get(rec, t, 0, p) * 0)], None)
    c.evaluate(natural, "natural", trials)
    scans = {
        "query": ([], ctx.query),
        "clamp": ([write_edit(rec, c.OPP, p, 0)], ctx.query),
        "replay": ([write_edit(rec, c.OPP, p, 1)], None),
    }
    for dose in [0.5, 1.5]:
        scans[f"query_{dose}"] = ([], clean_query + dose * (ctx.query - clean_query))
    c.evaluate(ctx, "recovery_scan", scans, generate=False, global_scan=True, batch=3)
    c.evaluate(
        natural,
        "recovery_scan",
        {"natural_reverse": ([write_edit(rec, c.Q, p, 0)], None)},
        generate=False,
        global_scan=True,
        batch=1,
    )
