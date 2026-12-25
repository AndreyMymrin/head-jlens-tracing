"""Object readout versus empirical and behavioral subspaces at the frozen L23 heads."""

import torch
from torch.nn import functional as F

from .crossed_patch import project
from .trace_edits import TRIPLE

RANK = 4
DOSES = (-1.0, 0.5, 1.0, 1.5)


def collect(natural, a):
    """One orientation per training scene. Focus fitting on assistant suffix writes."""
    z = natural[23, "h"].float()
    return (z[1] - z[0])[sorted({*a["chat"], len(a["ids"]) - 1})][
        :, [t[2] for t in TRIPLE]
    ].cpu()


def basis(samples, device):
    basis_map = {}
    for label, items in samples.items():
        if not items:
            continue
        z = torch.cat(items).transpose(0, 1).float()
        _, s, v = torch.linalg.svd(z, full_matrices=False)
        # Discard null directions even in the tiny smoke model.
        rank = min(RANK, int((s > s[:, 0:1] * 1e-5).sum(1).min()))
        if rank:
            basis_map[label] = v[:, :rank].contiguous().to(device)
    return basis_map


def onto_local(x, y):
    axis = F.normalize(y, dim=-1)
    return (axis * x).sum(-1, keepdim=True) * axis


def vectors(rec, natural, axes, grad, spaces, items, seed):
    """[position, three selected heads, head width], before output projection."""
    ids = [t[2] for t in TRIPLE]
    key = (23, "h")
    clean = rec[key][2][:, ids].float()
    d = rec[key][0][:, ids].float() - clean
    obj = axes[key][0, 2, ids]
    natural_diff = natural[key][1][:, ids].float() - natural[key][0][:, ids].float()
    gradient = grad[key].reshape_as(natural[key][0]).float()[:, ids]
    obj_proj = onto_local(d, obj)

    def group_project(w):
        return torch.stack([project(d[:, i], b) for i, b in enumerate(w)], 1)

    v = {
        "full": d,
        "object": obj_proj,
        "complement": d - obj_proj,
        "color": onto_local(d, axes[key][0, 3, ids]),
        "natural": onto_local(d, natural_diff),
        "gradient": onto_local(d, gradient),
        "object_bank": group_project(items),
    }
    for name, w in spaces.items():
        v[name] = group_project(w)
        v[name + "_rest"] = d - v[name]
    noise = torch.randn(d.shape, generator=torch.Generator().manual_seed(seed)).to(d)
    unit = F.normalize(noise, dim=-1)
    for name in ("object", "object_bank", "empirical"):
        if name in v:
            v[name + "_noise"] = unit * v[name].norm(dim=-1, keepdim=True)
    # Compare unit-energy interventions to controls at the full natural displacement norm.
    for name, u in (("object_scaled", obj_proj), ("noise_scaled", noise)):
        v[name] = F.normalize(u, dim=-1) * d.norm(dim=-1, keepdim=True)
    return clean, d, v


def probes(vectors, query, other=None):
    clean, d, vs = vectors
    remap = other is not None
    if remap:
        if other.shape != clean.shape:
            raise ValueError("Unaligned remapped positions")
        clean = other
    else:
        yield "query", [], query
        yield "sham", [], None
    positions = list(range(len(clean)))
    for name, v in vs.items():
        for alpha in DOSES if not remap else (1.0,):
            for mode in ("replay",) if remap else ("replay", "remove"):
                target = (
                    clean + alpha * v if mode == "replay" else clean + d - alpha * v
                )
                yield (
                    f"{mode}/{name}/{alpha:g}",
                    [(t, positions, target[:, i]) for i, t in enumerate(TRIPLE)],
                    None if mode == "replay" else query,
                )


def diagnostics(vectors):
    clean, d, vs = vectors

    def norm(x):
        return float(x.norm())

    return {
        k: {
            "norm": norm(v),
            "energy": norm(v) ** 2 / max(norm(d) ** 2, 1e-12),
            "applied": norm(
                (clean + v).to(torch.bfloat16).float()
                - clean.to(torch.bfloat16).float()
            ),
            "cosine": float(F.cosine_similarity(d.flatten(), v.flatten(), dim=0)),
        }
        for k, v in vs.items()
    }
