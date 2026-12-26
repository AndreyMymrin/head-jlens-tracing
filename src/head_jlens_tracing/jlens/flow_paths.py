"""Branch completion, receiver subsets and opposition."""

import itertools
from copy import copy

import torch
import torch.nn.functional as F

from . import relay_core as c
from . import relay_rank as rank
from .universal import mixer


def score_missing(ctx, arm):
    p = ctx.paths[arm]
    rec = ctx.natural if arm == "q" else ctx.rec[arm]
    sign = -1 if arm == "q" else 1
    idx = ctx.dest if arm == "q" else p.src
    target = sign * (
        rec["input", 23][1, idx].float() - rec["input", 23][0, idx].float()
    )
    values = []
    for l in range(23):
        w = mixer(ctx.model.layers[l])[0].weight.detach()
        n = 16 if l % 4 == 3 else 32
        d = sign * (rec["z", l][1, idx].float() - rec["z", l][0, idx].float()).view(
            len(idx), n, -1
        )
        values.append(
            torch.einsum("phd,rhd->hpr", d, w.float().reshape(-1, n, d.size(-1)))
        )
        values.append(
            sign * (rec["mlp", l][1, idx].float() - rec["mlp", l][0, idx].float())[None]
        )
    v = torch.cat(values)
    fixed = [c.Q] if arm == "q" else rank.FIXED["k"][4:]
    missing = target - v[[c.sites(0, 23).index(t) for t in fixed]].sum(0)
    return ((v * missing).sum((1, 2)) / missing.square().sum().clamp_min(1e-8)).cpu()


def groups(ctx, orders):
    out = {}
    for arm in ("q", "k"):
        pos = ctx.paths[arm].pos
        fixed = [c.Q] if arm == "q" else rank.FIXED["k"][4:]
        extras = [t for t in orders[arm] if t not in fixed]
        for n in [0, 4, 16, 64]:
            label = arm + str(n)
            out[label] = [rank.native(ctx, arm, t) for t in fixed]
            for t in extras[:n]:
                out[label].append(
                    rank.write_edit(ctx.natural, t, pos, 0)
                    if arm == "q"
                    else rank.native(ctx, arm, t)
                )
    return out


def inputs(ctx, jobs):
    data = []
    handle = ctx.model.layers[23].input_layernorm.register_forward_pre_hook(
        lambda _, a: data.append(a[0].detach())
    )
    try:
        c.cp.forward(ctx.model, ctx.s, c.cp.sequence(ctx.a), list(jobs.values()))
    finally:
        handle.remove()
    return dict(zip(jobs, data[0], strict=True))


def paths(ctx, orders):
    jobs = groups(ctx, orders)
    p = ctx.paths["q"]
    q, k, v, gate = p.base
    inp = inputs(ctx, jobs)

    def get(x, i):
        pos = p.dest if i == 0 else p.src
        y = p.base[i].clone()
        y[:, :, pos] = p.qkv(x[None, pos], pos)[i]
        return y

    qs = {
        "clean": q,
        "natural": get(ctx.natural["input", 23][0], 0),
        "induced": get(p.x[1], 0),
    }
    ks = {"clean": k, "natural": get(ctx.paths["k"].x[1], 1)}
    for name, x in inp.items():
        a = name[0] == "q"
        (qs if a else ks)[name] = get(x, 0 if a else 1)
    cases = {}
    subsets = {}
    for (i, q1), (j, k1) in itertools.product(qs.items(), ks.items()):
        name = i + "_" + j
        z, score = p.out([q1, k1, v, gate])
        edits = rank.route_jobs(p, (z - p.z)[0])
        cases[name] = (edits, None)

        def error(x, d, y):
            a = (x - d).flatten()
            b = (y - d).flatten()
            return [
                float(a.norm()),
                float((a - b).norm()),
                float(F.cosine_similarity(a, b, dim=0)),
            ]

        logits = q1[:, :, p.dest] @ k1.transpose(-1, -2) * p.att.scaling
        mask = (
            torch.arange(k.size(2), device=k.device)
            > torch.tensor(p.dest, device=k.device)[:, None]
        )
        att = logits.masked_fill(mask, -torch.inf).softmax(-1)
        ctx.logs["routing"](
            {
                "world": ctx.a["world"],
                "mode": name,
                "q": error(q1, q, qs["natural"]),
                "k": error(k1, k, ks["natural"]),
                "qk": score[0].tolist(),
                "attention": att[0].tolist(),
            }
        )
        if i in ("clean", "natural") and j in ("clean", "natural"):
            for mask in range(8):
                subsets[f"{mask}_{name}"] = (
                    [edit for h, edit in enumerate(edits) if mask >> h & 1],
                    None,
                )
    for i in ["clean", "q0", "q4", "q16", "q64"]:
        for j in ["clean", "k0", "k4", "k16", "k64"]:
            cases[f"native_{i}_{j}"] = (jobs.get(i, []) + jobs.get(j, []), None)
    c.evaluate(ctx, "completion", cases)
    for mask in range(8):
        ts = [t for j, t in enumerate(c.TRIPLE) if mask >> j & 1]
        for label, row, q0 in [("restore", 0, ctx.query), ("replay", 1, None)]:
            subsets[f"{mask}_{label}"] = (
                [rank.write_edit(ctx.rec["q"], t, p.dest, row) for t in ts],
                q0,
            )
        allpos = list(range(p.x.size(1)))
        subsets[f"{mask}_zero"] = (
            [(t, allpos, c.get(ctx.rec["q"], t, 0, allpos) * 0) for t in ts],
            None,
        )
    c.evaluate(ctx, "subsets", subsets)


def opposition(ctx):
    candidates = [c.OPP, (27, "h", 2), (27, "h", 7), (30, "h", 15)]
    controls = [(20, "h", 0), (27, "h", 0), (30, "h", 0)]
    rec = ctx.rec["q"]
    p = ctx.dest
    delta = ctx.query.float() - ctx.clean_query.float()
    rand = torch.randn(
        delta.shape,
        device=delta.device,
        generator=torch.Generator(device=delta.device).manual_seed(ctx.a["world"]),
    )
    cases = {}
    natural = copy(ctx)
    natural.a, natural.b = ctx.b, ctx.a
    natural.obj, natural.color = ctx.obj[::-1], ctx.color[::-1]
    reverse = {"free": ([], None)}
    for label, d in [
        ("half", delta * 0.5),
        ("full", delta),
        ("high", delta * 1.5),
        ("opposite", -delta),
        ("random", rand * delta.norm() / rand.norm()),
        ("clean", delta * 0),
    ]:
        q = ctx.clean_query.float() + d
        cases[label] = ([], q)
        for group in [[t] for t in candidates + controls] + [
            candidates[1:3],
            candidates,
        ]:
            key = "-".join(map(c.name, group))
            clean = [rank.write_edit(rec, t, p, 0) for t in group]
            induced = [rank.write_edit(rec, t, p, 1) for t in group]
            zero = [(t, idx, v * 0) for t, idx, v in clean]
            for kind, edits in [("clamp", clean), ("replay", induced), ("zero", zero)]:
                cases[f"{label}_{key}_{kind}"] = (edits, q)
            reverse[key] = (clean, None)
            reverse[key + "_replay"] = (induced, None)
            reverse[key + "_zero"] = (zero, None)
    c.evaluate(ctx, "opposition", cases)
    c.evaluate(natural, "reverse", reverse)
    picks = {
        k: v
        for k, v in cases.items()
        if "_" not in k
        or (k.startswith(("full_", "half_", "random_")) and k.endswith("_clamp"))
        or (k.startswith("clean_") and k.endswith("_replay"))
    }
    c.evaluate(ctx, "scan", picks, generate=False, global_scan=True, batch=3)
    c.evaluate(
        natural, "reverse_scan", reverse, generate=False, global_scan=True, batch=3
    )
