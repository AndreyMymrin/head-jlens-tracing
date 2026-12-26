"""Midpoint path quadrature and out-of-sample semantic transport."""

from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import relay_core as c
from . import relay_rank as rank
from .universal import mixer

TARGETS = ("object", "color", "qk")


@torch.enable_grad()
def path_grad(ctx, t, base, d, pos, steps=8):
    l, kind, h = t
    scalar = torch.tensor(
        [0.0, *((i + 0.5) / steps for i in range(steps)), 1.0], device=d.device
    )
    values = (base + scalar[:, None, None] * d).requires_grad_()

    def inject(y):
        n = 1 if kind == "m" else 16 if l % 4 == 3 else 32
        out = y.reshape(len(scalar), y.size(1), n, -1).clone()
        out[:, pos, h] = values.to(y.dtype)
        return out.reshape_as(y)

    layer = ctx.model.layers[l]
    with ExitStack() as st:
        handle = (
            layer.mlp.register_forward_hook(lambda _, a, y: inject(y))
            if kind == "m"
            else mixer(layer)[0].register_forward_pre_hook(
                lambda _, a: (inject(a[0]), *a[1:])
            )
        )
        st.callback(handle.remove)
        buf = c.tap(st, ctx.model)
        out = {}

        def save(_, args):
            out["z"] = (
                args[0][:, ctx.a["pos"]].reshape(len(scalar), 16, -1)[:, 0].float()
            )

        st.callback(
            mixer(ctx.model.layers[23])[0].register_forward_pre_hook(save).remove
        )
        x = c.cp.sequence(ctx.a).expand(len(scalar), -1)
        ctx.model.forward(x)
        targets = [
            out["z"] @ c.axis(ctx.bank, c.TRIPLE[0], pair)
            for pair in (ctx.obj, ctx.color)
        ]
        targets.append(c.qk(buf, ctx.model.layers[23].self_attn, ctx.a)[:, 0, 0])
        result = {}
        for i, v in enumerate(targets):
            g = torch.autograd.grad(v.sum(), values, retain_graph=i < 2)[0].detach()
            result[TARGETS[i]] = (g[0], g[1:-1].mean(0), v.detach())
        return result


def subspace(d, basis):
    return ((d.flatten() @ basis.T) @ basis).view_as(d)


def test(ctx, pool, dev):
    for arm, sites in rank.FOCUS.items():
        for t in sites:
            base, d, _, pos = rank.geometry(ctx, arm, t)
            gradients = path_grad(ctx, t, base, d, pos)
            direction = c.axis(ctx.bank, t, ctx.obj)
            semantic = (
                torch.stack([direction, -direction]) if arm == "k" else direction[None]
            )
            generator = torch.Generator(device=d.device).manual_seed(
                ctx.a["world"] + t[0]
            )
            rand = torch.randn(d.shape, device=d.device, generator=generator)
            vectors = {
                "j": rank.project(d, semantic),
                "random": rank.project(d, rand),
                "natural": d,
            }
            site = arm + "_" + c.name(t)
            for key, (local, avg, curve) in gradients.items():
                label = (site, key)
                if dev:
                    pool.setdefault(label, []).append(
                        (F.normalize(avg.flatten(), dim=0), set(ctx.obj))
                    )
                    continue
                inputs = pool[label]
                weights = torch.tensor(
                    [1 + len(x & set(ctx.obj)) for _, x in inputs], device=d.device
                )
                mat = torch.stack([v for v, _ in inputs]) * weights[:, None]
                basis = torch.linalg.svd(mat, full_matrices=False).Vh[:4]
                vectors["dev4_" + key] = subspace(d, basis)
                vectors["local_" + key] = rank.project(d, local)
                vectors["integral_" + key] = rank.project(d, avg)
                ctx.logs["quadrature"](
                    {
                        "world": ctx.a["world"],
                        "site": site,
                        "target": key,
                        "curve": curve.tolist(),
                        "local": float((local * d).sum()),
                        "integral": float((avg * d).sum()),
                        "actual": float(curve[-1] - curve[0]),
                    }
                )
            if dev:
                continue
            cases = {}
            for key, v in vectors.items():
                for op, z in [
                    ("project", v),
                    ("remove", d - v),
                    ("scaled", v * d.norm() / v.norm().clamp_min(1e-10)),
                    ("matched", rand * v.norm() / rand.norm()),
                ]:
                    cases[f"{site}_{key}_{op}"] = ([(t, pos, base + z)], None)
            c.evaluate(ctx, "integrated", cases)
