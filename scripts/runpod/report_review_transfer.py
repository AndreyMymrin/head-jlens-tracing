"""Paired estimates for the review transfer run. Requires numpy and pandas."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
design = json.loads((root / "design.json").read_bytes())
behavior = json.loads((root / "behavior.json").read_bytes())
counts = json.loads((root / "counts.json").read_bytes())
items = {(r["world"], r["rel"]): r["items"] for r in behavior["rows"]}
print(behavior["stats"])


def estimate(label, values):
    v = np.asarray(values, dtype=float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError(label)
    ci = np.quantile(
        np.random.default_rng(210000).choice(v, (5000, len(v))).mean(1), [0.025, 0.975]
    )
    print(label, len(v), round(v.mean(), 4), ci.round(4))


def read(k, n):
    d = pd.read_json(root / (k + ".jsonl"), lines=True)
    if len(d) != counts[k] or set(d.world) != set(design["test"]):
        raise ValueError(k)
    keys = ["world"] if k == "distributed" else ["world", "kind"]
    if not d.groupby(keys).size().eq(n).all():
        raise ValueError("Incomplete cells")
    bad = set(d.loc[~d.eligible, "world"])
    print(k, "excluded unstable worlds", len(bad))
    return d[~d.world.isin(bad)].copy()


for k, n in [("transfer", 12), ("interchange", 28)]:
    d = read(k, n)
    for i, label in enumerate(["source", "target", "third"]):
        d[label] = [
            r.response["L30H21_j"][1][
                design["words"].index(
                    items[r.world, r.kind][i if i == 2 else i ^ r.direction]
                )
            ]
            for r in d.itertuples()
        ]
    d["contrast"] = d.target - d.third
    if k == "transfer":
        d["region"] = "boundary"
    for region, sub in d.groupby("region"):
        for field in ("contrast", "source", "target", "third", "shift", "hit"):
            table = sub.pivot_table(
                index="world", columns=["kind", "mode"], values=field, aggfunc="mean"
            )
            if "fiction" in set(sub.kind):
                table = table.dropna()
            for kind in sorted(set(sub.kind)):
                a = table[kind]
                for mode in a:
                    estimate(
                        (region, field, kind, mode),
                        a[mode] - a["random" if k == "transfer" else "sham"],
                    )
            if k == "transfer" and "fiction" in set(sub.kind):
                diff = table.fiction - table.real
                estimate(("fiction minus real", field), diff.j_object - diff.random)

d = read("distributed", 4 * len(design["groups"]))
for alpha, sub in d.groupby("alpha"):
    for field in ("shift", "hit"):
        p = sub.pivot(index="world", columns=["fixed", "mode"], values=field).astype(
            float
        )
        effect = p.xs(True, axis=1, level=0) - p.xs(False, axis=1, level=0)
        attenuation = effect.rsub(effect.free, axis=0)
        estimate((alpha, field, "B effect"), effect.free)
        for key in (
            "anchor",
            "mlps",
            "joint",
            "without_anchor",
            "top1",
            "top4",
            "top8",
            "top16",
        ):
            estimate((alpha, field, key), attenuation[key])
            if key.startswith("top"):
                ctrl = attenuation[[f"control{key[3:]}_{j}" for j in range(3)]].mean(
                    axis=1
                )
                estimate((alpha, field, key, "vs controls"), attenuation[key] - ctrl)
        estimate(
            (alpha, field, "top8 minus sum"),
            attenuation.top8 - attenuation.filter(regex="^single_").sum(axis=1),
        )
