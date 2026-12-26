"""Crossed interventions with fixed values, gate and causal mask."""

import torch

from . import relay_core as c
from . import relay_rank as rank
from .binding_path import projection


def surface(path, dq, dk, grid):
    result = {}
    q, k, v, gate = path.base
    for i, a in enumerate(grid):
        for j, b in enumerate(grid):
            z, s = path.out([q + a * dq, k + b * dk, v, gate])
            result[i, j] = (z[0] - path.z[0], s[0])
    return result


def factorial(ctx):
    qpath = ctx.paths["q"]
    kpath = ctx.paths["k"]
    _q, _k, _, _ = qpath.base
    source = kpath.pos
    dest = qpath.dest

    def transfer(p, d, index):
        result = torch.zeros_like(p.base[index])
        new = p.qkv((p.x[0, p.pos].float() + d).to(p.x)[None], p.pos)[index]
        result[:, :, p.pos] = new - p.base[index][:, :, p.pos]
        return result

    dq = transfer(qpath, qpath.delta, 0)
    dk = transfer(kpath, kpath.delta, 1)
    axis = c.axis(ctx.bank, (22, "m", 0), ctx.obj)
    jq = transfer(qpath, projection(qpath.delta, axis), 0)
    jk = transfer(kpath, projection(kpath.delta, axis), 1)
    natural = ctx.natural["input", 23][0, dest].float() - qpath.x[0, dest].float()

    def receiver_delta(arm):
        p = ctx.paths[arm]
        total = torch.zeros_like(p.delta)
        for t in rank.FOCUS[arm]:
            _base, d, grads, _pos = rank.geometry(ctx, arm, t)
            v = rank.project(d, grads["color"])
            if t[1] == "h":
                from .universal import mixer

                w = (
                    mixer(ctx.model.layers[t[0]])[0]
                    .weight.detach()
                    .float()
                    .reshape(total.size(1), -1, v.size(1))
                )
                v = v @ w[:, t[2]].T
            total[: len(v)] += v
        return transfer(p, total, 0 if arm == "q" else 1)

    cases = {}
    for label, qdelta, kdelta, grid in [
        ("induced", dq, dk, [0, 0.25, 0.5, 0.75, 1]),
        ("natural", transfer(qpath, natural, 0), dk, [0, 1]),
        ("receiver", receiver_delta("q"), receiver_delta("k"), [0, 1]),
        ("semantic", jq, jk, [0, 1]),
        ("semantic_q", jq, dk, [0, 1]),
        ("semantic_k", dq, jk, [0, 1]),
    ]:
        table = surface(qpath, qdelta, kdelta, grid)
        last = len(grid) - 1
        interaction = (
            table[last, last][1]
            - table[last, 0][1]
            - table[0, last][1]
            + table[0, 0][1]
        )
        expected = (
            qdelta[:, :, dest]
            * (kdelta[:, :, source[1]] - kdelta[:, :, source[0]]).unsqueeze(2)
        ).sum(-1)[0] * qpath.att.scaling
        if not torch.allclose(interaction, expected, atol=2e-4, rtol=1e-4):
            raise ValueError("Bilinear check failed")
        ctx.logs["interaction"](
            {
                "world": ctx.a["world"],
                "variant": label,
                "observed": interaction.tolist(),
                "error": float((interaction - expected).abs().max()),
            }
        )
        for (i, j), (z, _) in table.items():
            key = f"{label}_{i}_{j}"
            jobs = rank.route_jobs(qpath, z)
            cases[key] = (jobs, None)
            if label == "induced" and i in (0, last) and j in (0, last):
                for h, job in zip(c.HEADS, jobs):
                    cases[f"H{h}_{i}_{j}"] = ([job], None)
    for i in [0, 1]:
        for j in [0, 1]:
            writes = []
            if i:
                writes.append(rank.native(ctx, "q", c.Q))
            if j:
                writes.extend(rank.native(ctx, "k", t) for t in rank.FIXED["k"][4:])
            cases[f"upstream_{i}_{j}"] = (writes, None)
    c.evaluate(ctx, "factorial", cases)
