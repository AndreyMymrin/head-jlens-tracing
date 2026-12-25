"""Compare interpretations on the same layer, token and set of candidate heads."""

import torch

from .role_data import ROLES

METHODS = ("pooled", "same", "future", "activation", "gradient", "qk")
POSITIONS = ("query", "last")
BUDGETS = (1, 3)


def qk_change(model, pat, pos, i, j):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    q, k = apply_rotary_pos_emb(
        pat[23, "q"].transpose(1, 2), pat[23, "k"].transpose(1, 2), *pat[23, "rope"]
    )
    k = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
    scores = (
        q[:, :, pos : pos + 1].float() @ k[:, :, : pos + 1].float().transpose(-2, -1)
    ).squeeze(-2)
    dv = (scores[i] - scores[j]) * model.layers[23].self_attn.scaling
    return (dv - dv.mean(-1, keepdim=True)).abs().amax(-1)


def features(model, rec, axes, grad, pat, pos, i, j):
    """Return [16,12] for each token. Three signed concepts per lens, then three scalar controls."""
    key = 23, "h"
    change = rec[key][i].float() - rec[key][j].float()
    jac = grad[key].reshape_as(change).float()
    out = []
    for p in (pos, len(change) - 1):
        dz = change[p]
        scores = torch.einsum("hd,rchd->hrc", dz, axes[key][:, 1:]).flatten(1)
        controls = torch.stack(
            [
                dz.norm(dim=-1),
                (dz * jac[p]).sum(-1).abs(),
                qk_change(model, pat, p, i, j),
            ],
            1,
        )
        out.append(torch.cat([scores, controls], 1))
    return torch.stack(out).cpu()


def freeze(dev):
    if not dev:
        return {}
    mean = torch.stack(dev).abs().mean(0)
    return {
        name: {
            key: mean[k, :, i * 3 + 1 if i < 3 else i + 6]
            .argsort(descending=True, stable=True)
            .tolist()
            for i, key in enumerate(METHODS)
        }
        for k, name in enumerate(POSITIONS)
    }


def compare(dev, rank):
    """Fit standardized nearest centroids per head budget on the independent G/F/E controls."""
    if not dev:
        return {}
    x = torch.stack([v[1] for v in dev])
    y = torch.tensor([ROLES.index(v[0]) for v in dev])
    if len(y.unique()) != len(ROLES):
        return {}
    models = {}
    for i, pos in enumerate(POSITIONS):
        for k in (*BUDGETS, "frozen"):
            pool = (
                {m: [0, 9, 6] for m in METHODS} if k == "frozen" else rank.get(pos, {})
            )
            for label, indices in pool.items():
                cols = METHODS.index(label)
                sl = list(range(3 * cols, 3 * cols + 3)) if cols < 3 else [cols + 6]
                for variant in ("all", "single") if cols < 3 else ("single",):
                    # Single-channel lens comparison always uses the object axis.
                    use = sl if variant == "all" else [sl[len(sl) // 2]]
                    h = indices if k == "frozen" else indices[:k]
                    z = x[:, i, h][:, :, use].flatten(1)
                    centers = torch.stack([z[y == j].mean(0) for j in range(3)])
                    models[f"{pos}/{k}/{label}/{variant}"] = {
                        "position": i,
                        "heads": h,
                        "columns": use,
                        "scale": z.std(0, unbiased=False).clamp_min(1e-6).tolist(),
                        "centers": centers.tolist(),
                    }
    return models


def predict(features, models):
    result = {}
    for name, v in models.items():
        z = features[v["position"], v["heads"]][:, v["columns"]].flatten()
        dist = (
            ((z - torch.tensor(v["centers"])) / torch.tensor(v["scale"]))
            .square()
            .sum(1)
        )
        result[name] = ROLES[int(dist.argmin())]
    return result


def resets(a, rec, qu, ranks):
    yield "query", [], qu[1]
    yield "clean", [], None
    for name, p in zip(POSITIONS, [a["pos"], len(a["ids"]) - 1]):

        def block(hs, loc=p):
            return [((23, "h", h), [loc], rec[23, "h"][2, [loc], h]) for h in hs]

        for h in range(16):
            yield f"{name}/head/{h}", block([h]), qu[1]
        for method, rank in ranks.get(name, {}).items():
            for k in BUDGETS:
                yield f"{name}/{method}/{k}", block(rank[:k]), qu[1]
