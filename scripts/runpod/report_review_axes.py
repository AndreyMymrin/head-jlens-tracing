"""Estimate paired effects by independent world after review_axes completes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
design = json.loads((root / "design.json").read_bytes())
counts = json.loads((root / "counts.json").read_bytes())
print(design["stats"])
print(design["groups"])
sizes = {
    "benchmark": 14,
    "positions": 49,
    "trace": 20,
    "intermediate": 7,
    "generalization": 16,
}
forms = {
    "generalization": ["remap", "paraphrase"],
    "intermediate": ["locker", "object"],
}


def estimate(label, x):
    v = np.asarray(x, float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError(label)
    limits = np.quantile(
        np.random.default_rng(230000).choice(v, (5000, len(v))).mean(1), [0.025, 0.975]
    )
    print(label, len(v), round(v.mean(), 5), limits.round(5))


for key, n in sizes.items():
    if not counts[key]:
        print("Skipped", key)
        continue
    df = pd.read_json(root / (key + ".jsonl"), lines=True)
    if len(df) != counts[key]:
        raise ValueError(key)
    if key == "positions":
        df["mode"] = df.heads.astype(str) + "/" + df.positions.astype(str)
    for form in forms.get(key, ["color"]):
        x = df[df.form == form].copy()
        expected = set(design["coverage"][form])
        if set(x.world) != expected or len(x) != len(expected) * n * (
            1 if form == "remap" else 2
        ):
            raise ValueError("Coverage " + form)
        if not len(x):
            continue
        bad = set(x.loc[~x.eligible, "world"])
        print(key, form, "excluded", sorted(bad))
        x = x[~x.world.isin(bad)].copy()
        if form == "remap":
            x["old_color"] = (
                x.raw.str.strip().str.rstrip(".!").str.casefold() == x.original_target
            )
        for field in ["hit", "shift"] + (["old_color"] if form == "remap" else []):
            table = x.pivot(
                index=["world", "direction"], columns="mode", values=field
            ).astype(float)
            if table.shape[1] != n or table.isna().any().any():
                raise ValueError("Missing cell")
            t = table.groupby(level=0).mean()
            for k in t:
                estimate((key, form, field, k), t[k])
            if key == "benchmark":
                for k in ["full", "direct", "mean", "probe", "wrong", "remainder"]:
                    estimate((field, "J minus " + k), t.j - t[k])
            if key == "trace":
                for k in (1, 4, 8):
                    controls = t[[f"ctrl{k}_{j}" for j in range(3)]].mean(axis=1)
                    estimate((field, k, "attenuation"), t.free - t[f"top{k}"])
                    estimate((field, k, "vs controls"), controls - t[f"top{k}"])
            if form == "remap" and field == "hit":
                for mode in (
                    "frozen_object",
                    "frozen_locker",
                    "frozen_j",
                    "frozen_delta",
                ):
                    old = (
                        x[x["mode"] == mode].set_index(["world", "direction"]).old_color
                    )
                    estimate((mode, "new minus old"), table[mode] - old.astype(float))
