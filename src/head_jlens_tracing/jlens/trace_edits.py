"""Counterfactual interventions on frozen sites. Edits operate only during prefill."""

import torch
from torch.nn import functional as F

from . import trace_scan as scan
from .crossed_patch import project
from .query_grad import CONTROLS, DOWN
from .trace_data import CTRL, UP

TRIPLE = [(23, "h", h) for h in (0, 9, 6)]
MATCH = [(23, "h", h) for h in (2, 3, 7)]


def upstream(a, natural, axes):
    for i, t in enumerate(UP):
        x, y = natural[t[:2]][:, :, t[2]].float()
        dz = y - x
        for key, pos in a["groups"].items():
            yield f"{i}_{key}", [(t, pos, y[pos])], None
        w = axes[t[:2]][0, :, t[2]]
        for name, rows in [
            ("name", [0]),
            ("letter", [1]),
            ("object", [2]),
            ("span", [0, 1, 2]),
        ]:
            v = project(dz, w[rows])
            yield f"{i}_{name}", [(t, a["groups"]["all"], x + v)], None
        yield f"{i}_control", scan.edits([CTRL[i]], natural, 1), None


def parts(d, w, seed, natural):
    obj = project(d, w[2:3])
    rnd = torch.randn(d.shape, generator=torch.Generator().manual_seed(seed)).to(d)
    return {
        "full": d,
        "object": obj,
        "complement": d - obj,
        "letter": project(d, w[1:2]),
        "color": project(d, w[3:4]),
        "joint": project(d, w),
        "random": F.normalize(rnd, dim=-1) * obj.norm(dim=-1, keepdim=True),
        "activation": F.normalize(natural, dim=-1)
        * (F.normalize(natural, dim=-1) * d).sum(-1, keepdim=True),
    }


def subspaces(j, rec, natural, axes, query):
    groups = []
    for t in TRIPLE:
        key = t[:2]
        edited, _, base = rec[key][:3, :, t[2]].float()
        pos = list(range(len(base)))
        source, donor = natural[key][:, :, t[2]].float()
        modes = {}
        for name, change in parts(
            edited - base,
            axes[key][0, :, t[2]],
            j["source"] * 31 + t[2],
            donor - source,
        ).items():
            modes["replay_" + name] = (t, pos, base + change)
            modes["restore_" + name] = (t, pos, edited - change)
        for l, name in ((1, "same"), (2, "future")):
            change = project(edited - base, axes[key][l, 2:3, t[2]])
            modes["replay_" + name] = (t, pos, base + change)
            modes["restore_" + name] = (t, pos, edited - change)
        groups.append(modes)
    for k in groups[0]:
        for idx, which in enumerate([[0], [1], [2], [0, 1, 2]]):
            yield (
                f"{idx}_{k}",
                [groups[i][k] for i in which],
                query if k.startswith("restore") else None,
            )


def remap(first, second, axes):
    for name in ("full", "object", "rest", "color", "random"):
        patches = []
        for t in TRIPLE:
            k = t[:2]
            d = first[k][0, :, t[2]].float() - first[k][2, :, t[2]].float()
            w = axes[k][0, :, t[2]]
            base = second[k][2, :, t[2]].float()
            if d.shape != base.shape:
                raise ValueError("Remapping requires aligned prompts")
            obj = project(d, w[2:3])
            noise = torch.randn(
                d.shape, generator=torch.Generator().manual_seed(711 + t[2])
            ).to(d)
            v = {
                "full": d,
                "object": obj,
                "rest": d - obj,
                "color": project(d, w[3:4]),
                "random": F.normalize(noise, dim=-1) * obj.norm(dim=-1, keepdim=True),
            }[name]
            patches.append((t, list(range(len(d))), base + v))
        yield name, patches, None


def circuit(natural, rec, query, clean, induced, selection):
    joint = scan.edits(UP, natural, 1)
    reset = lambda sites: scan.edits(sites, rec, 2)
    yield "query", [], query
    yield "sham", [], clean
    yield "joint", joint, None
    yield "controls", scan.edits(CTRL, natural, 1), None
    yield "bypass", joint, clean
    yield "induced", [], induced
    yield "induced_reset", reset(TRIPLE), induced
    for label, group in [("triple", TRIPLE), ("control", MATCH)]:
        for mask in range(1, 8):
            sites = [t for i, t in enumerate(group) if mask & (1 << i)]
            yield f"{label}_{mask}", reset(sites), query
    bypass = [tuple(t) for t in selection["bypass"]]
    for label, sites in [
        ("six", DOWN),
        ("ctrl6", CONTROLS),
        ("three", TRIPLE),
        ("bypass6", bypass),
    ]:
        yield "joint_" + label, joint + reset(sites), None
        yield "clamp_" + label, joint + reset(sites), clean
        yield "query_" + label, reset(sites), query
        yield "replay_" + label, scan.edits(sites, rec, 0), None
    union = list(dict.fromkeys([*bypass, *TRIPLE]))
    yield "block_union", joint + reset(union), None
    yield "replay_union", scan.edits(union, rec, 3), None
    yield "bypass_replay", scan.edits(bypass, rec, 1), None
    yield (
        "bypass_replay_triple_reset",
        scan.edits([t for t in bypass if t not in TRIPLE], rec, 1) + reset(TRIPLE),
        None,
    )
    for i, t in enumerate(UP):
        yield f"leave_{i}", scan.edits([v for v in UP if v != t], natural, 1), None
    # Isolate the donor signal from every nonselected downstream write and vice versa.
    other = [t for t in scan.SITES if t not in TRIPLE]
    yield "complement_clean", reset(other), query
    yield "complement_replay", scan.edits(other, rec, 0), None
    for method, rank in selection["ranks"].items():
        for n in scan.BUDGETS:
            sites = [scan.SITES[i] for i in rank[:n]]
            yield f"top_{method}_{n}", reset(sites), query
