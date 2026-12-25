"""Frozen boundary, hidden-state suppression and position interventions."""

import torch
from torch.nn import functional as F

from . import trace_scan as scan
from .trace_data import UP
from .trace_edits import TRIPLE

L27 = [(27, "h", i) for i in (4, 10, 6)]
BOUNDARIES = {"l23": TRIPLE, "l27": TRIPLE + L27, "l29": TRIPLE + L27 + [(29, "h", 9)]}
LEGACY = [(23, "h", 0), (23, "h", 6), (27, "h", 1)]
TERMINAL = (31, "m", 0)
BOUNDARIES["all"] = BOUNDARIES["l29"] + [TERMINAL]
BOUNDARIES["terminal"] = [TERMINAL]
GROUPS = {
    "pair": [(23, "h", 14), (23, "h", 15)],
    "control": [(23, "h", 2), (23, "h", 3)],
}
PROBES = [(30, "h", 21), (27, "h", 6)]
SENDERS = [(15, "h", 1), (17, "h", 5)]
MATCH = {
    (23, "h", 0): 2,
    (23, "h", 9): 3,
    (23, "h", 6): 7,
    (27, "h", 4): 2,
    (27, "h", 10): 3,
    (27, "h", 6): 7,
    (29, "h", 9): 7,
}


def boundary(natural, rec):
    joint = scan.edits(UP, natural, 1)
    yield "joint", joint, None
    yield "clean", [], None
    for label, sites in [
        ("legacy_l27", LEGACY + L27),
        ("legacy_l29", LEGACY + L27 + [(29, "h", 9)]),
        ("legacy_all", LEGACY + L27 + [(29, "h", 9), TERMINAL]),
    ]:
        yield label + "_block", joint + scan.edits(sites, rec, 2), None
        yield label + "_replay", scan.edits(sites, rec, 3), None
    for label, sites in BOUNDARIES.items():
        # There is only one terminal MLP, so keep it constant for the all control.
        for branch, targets in [
            ("frozen", sites),
            (
                "matched",
                [(l, k, MATCH[l, k, h]) if k == "h" else TERMINAL for l, k, h in sites],
            ),
        ]:
            if branch == "matched" and label == "terminal":
                continue
            yield f"{label}_{branch}_block", joint + scan.edits(targets, rec, 2), None
            yield f"{label}_{branch}_replay", scan.edits(targets, rec, 3), None
    for key, sites in [("l27_only", L27), ("l29_only", [(29, "h", 9)])]:
        yield key + "_block", joint + scan.edits(sites, rec, 2), None
        yield key + "_replay", scan.edits(sites, rec, 3), None


def position(a, natural, qu):
    groups = a["groups"]
    yield "query_swap", [], qu[1]
    yield "sham", [], qu[0]
    for l, k, h in SENDERS:
        site = (l, k, h)
        other = (l, k, 0)
        for name in ("asked", "early", "query", "all", "other"):
            idx = groups[name]
            for mode, t in [("target", site), ("control", other)]:
                patch = [(t, idx, natural[l, k][1, idx, t[2]])]
                yield f"L{l}_{name}_{mode}", patch, None
                if mode == "target":
                    yield f"L{l}_{name}_clamp", patch, qu[0]
    joint = [
        (t, groups[key], natural[t[:2]][1, groups[key], t[2]])
        for t, key in zip(SENDERS, ("asked", "query"))
    ]
    yield "joint", joint, None
    yield "joint_clamp", joint, qu[0]


def opposition(rec, qu):
    yield "query", [], qu[1]
    yield "sham", [], qu[0]
    for name, sites in GROUPS.items():
        for i, group in enumerate([[sites[0]], [sites[1]], sites]):
            yield f"{name}_{i}_reset", scan.edits(group, rec, 2), qu[1]
            yield f"{name}_{i}_replay", scan.edits(group, rec, 0), None
        for i in range(2):
            for alpha in (0.5, 1.0, 1.5):
                t = sites[i]
                base = rec[t[:2]][2, :, t[2]].float()
                delta = rec[t[:2]][0, :, t[2]].float() - base
                change = [(t, list(range(len(base))), base + alpha * delta)]
                yield f"{name}_{i}_dose{alpha}", change, qu[1]


def probe_values(rec, natural, axes):
    """Read at two later heads along three lens axes and a lens-independent natural contrast."""
    values = []
    for l, k, h in PROBES:
        v = rec[l, k][:, -1, h].float()
        dz = v - v[-1]
        nd = natural[l, k][1, -1, h].float() - natural[l, k][0, -1, h].float()
        w = torch.cat([axes[l, k][:, 2, h], F.normalize(nd, dim=0)[None]])
        values.append(dz @ w.T)
    return torch.stack(values, 1)


def replicate(rec, qu):
    yield "query", [], qu[1]
    yield "clean", [], None
    for tag, group in [
        ("l23", TRIPLE),
        ("legacy", LEGACY),
        ("matched", [(23, "h", i) for i in (2, 3, 7)]),
        ("old_control", [(23, "h", 2), (23, "h", 7), (27, "h", 4)]),
    ]:
        for mask in range(1, 8):
            sites = [t for i, t in enumerate(group) if mask & (1 << i)]
            yield f"{tag}_{mask}_reset", scan.edits(sites, rec, 2), qu[1]
        yield tag + "_replay", scan.edits(group, rec, 0), None
