"""All-component screening and native activation interventions."""

import torch
import torch.nn.functional as F

from . import binding_path as bp
from . import relay_core as c
from .universal import mixer

FIXED = {
    "k": [
        (19, "h", 15),
        (22, "h", 15),
        (19, "h", 2),
        (21, "h", 18),
        (18, "m", 0),
        (22, "h", 27),
        (17, "h", 31),
        (19, "m", 0),
    ],
    "q": [
        c.Q,
        (22, "h", 15),
        (20, "h", 29),
        c.OPP,
        (19, "m", 0),
        (22, "m", 0),
        (21, "m", 0),
    ],
}
FOCUS = {"k": [(19, "h", 15), (22, "h", 27), (18, "m", 0)], "q": [c.Q, (19, "m", 0)]}


def write_edit(rec, t, pos, side=1):
    return t, pos, c.get(rec, t, side, pos)


def native(ctx, arm, t):
    return write_edit(ctx.rec[arm], t, ctx.paths[arm].pos)


def route_jobs(path, z):
    return [
        ((23, "h", h), path.dest, path.native[0, path.dest, j] + z[:, j])
        for j, h in enumerate(c.HEADS)
    ]


def rank(ctx, arm, deep):
    path = ctx.paths[arm]
    rec = ctx.rec[arm]
    keys = c.sites(0 if arm == "k" else 19, 23)
    pos = path.pos
    values = []
    features = []
    old, new = ctx.obj
    for l in range(keys[0][0], 23):
        proj, kind = mixer(ctx.model.layers[l])
        n = 16 if kind == "attention" else 32
        for k in ["h", "m"]:
            which = "z" if k == "h" else "mlp"
            raw = rec[which, l][:, pos].float()
            d = (raw[1] - raw[0]).reshape(len(pos), n if k == "h" else 1, -1)
            grad = ctx.grads["margin"][which, l][0, pos].float().reshape_as(d)
            direct = F.normalize(ctx.u[[old, new]], dim=-1)
            if k == "h":
                w = proj.weight.detach().float().reshape(-1, n, d.size(-1))
                v = torch.einsum("pnd,rnd->npr", d, w)
                direct = F.normalize(torch.einsum("cr,rnd->cnd", direct, w), dim=-1)
            else:
                v = d.transpose(0, 1)
                direct = direct[:, None]
            maps = ctx.bank[l, k][0]
            semantic = (d * (maps[new] - maps[old])).sum(-1)
            plain = (d * (direct[1] - direct[0])).sum(-1)

            def orient(t):
                return (t[0] - t[1]) / 2 if arm == "k" else t[0]

            features.append(
                torch.stack(
                    [
                        orient(semantic),
                        orient(plain),
                        v.norm(dim=(1, 2)),
                        (grad * d).sum((0, 2)),
                        d.norm(dim=(0, 2)),
                    ],
                    1,
                )
            )
            values.append(v)
    v = torch.cat(values)
    score = path.scan(v)
    matrix = torch.cat([torch.cat(features), score], 1)
    if not matrix.isfinite().all():
        raise ValueError("Invalid screening scores")
    ctx.logs["screen"](
        {
            "world": ctx.a["world"],
            "arm": arm,
            "split": ctx.a["split"],
            "values": matrix.tolist(),
            "deep": deep,
        }
    )
    if deep:
        # Fixed minibatches for the native and isolated path measurements.
        for start in range(0, len(keys), 16):
            part = keys[start : start + 16]
            z, _ = path.route(v[start : start + 16], arm)
            for mode in ["native", "path"]:
                cases = {
                    arm + "_" + mode + "_" + c.name(t): (
                        [native(ctx, arm, t)]
                        if mode == "native"
                        else route_jobs(path, z[i]),
                        None,
                    )
                    for i, t in enumerate(part)
                }
                c.evaluate(ctx, "importance", cases, generate=False, batch=16)
    return matrix.cpu()


def geometry(ctx, arm, t):
    path = ctx.paths[arm]
    rec = ctx.rec[arm]
    pos = path.pos if arm == "k" else [ctx.a["pos"]]
    base = c.get(rec, t, 0, pos)
    delta = c.get(rec, t, 1, pos) - base
    gx = {k: c.get(ctx.grads[k], t, 0, pos) for k in ("object", "color", "qk")}
    return base, delta, gx, pos


def dev_vectors(ctx, store):
    for arm, ts in FOCUS.items():
        for t in ts:
            _, _, gx, _ = geometry(ctx, arm, t)
            for k, v in gx.items():
                store.setdefault((arm, t, k), []).append(
                    F.normalize(v.flatten(), dim=0)
                )


def project(d, g):
    u = F.normalize(g.flatten(), dim=0)
    return ((d.flatten() @ u) * u).view_as(d)


def directions(ctx, means):
    for arm, ts in FOCUS.items():
        for t in ts:
            base, d, gx, pos = geometry(ctx, arm, t)
            prefix = arm + "_" + c.name(t) + "_"
            direction = c.axis(ctx.bank, t, ctx.obj)
            signed = (
                torch.stack([direction, -direction]) if arm == "k" else direction[None]
            )
            gen = torch.Generator(device=d.device).manual_seed(ctx.a["world"] + t[0])
            axes = {
                "j": signed,
                "random": torch.randn(d.shape, device=d.device, generator=gen),
                **gx,
            }
            for k in gx:
                axes["dev_" + k] = means[arm, t, k].view_as(d)
            components = {k: project(d, ax) for k, ax in axes.items()}
            two = ctx.bank[t[:2]][0, list(ctx.obj), t[2]]
            components["two"] = bp.cp.project(d, two)
            components["natural"] = d
            cases = {}
            for k, v in components.items():
                ctx.logs["geometry"](
                    {
                        "world": ctx.a["world"],
                        "site": prefix,
                        "method": k,
                        "energy": float(
                            v.square().sum() / d.square().sum().clamp_min(1e-12)
                        ),
                        "cosine": float(
                            F.cosine_similarity(
                                d.flatten(), axes.get(k, v).flatten(), dim=0
                            )
                        ),
                        "agreement": {
                            j: float(
                                F.cosine_similarity(
                                    axes.get(k, v).flatten(), ax.flatten(), dim=0
                                )
                            )
                            for j, ax in axes.items()
                        },
                    }
                )
                for label, value in [
                    ("half", v * 0.5),
                    ("unit", v),
                    ("high", v * 1.5),
                    ("remove", d - v),
                    ("equal", F.normalize(v.flatten(), dim=0).view_as(d) * d.norm()),
                ]:
                    cases[prefix + k + "_" + label] = ([(t, pos, base + value)], None)
            c.evaluate(ctx, "directions", cases)


def global_cases(ctx):
    cases = {}
    for arm, group in FIXED.items():
        for t in group:
            cases[arm + "_" + c.name(t)] = ([native(ctx, arm, t)], None)
    c.evaluate(ctx, "global", cases, generate=False, global_scan=True, batch=5)
