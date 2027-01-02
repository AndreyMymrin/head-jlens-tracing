"""World-paired bootstrap for review_paths. Run with NumPy and pandas."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
design = json.loads((root / "design.json").read_bytes())
counts = json.loads((root / "counts.json").read_bytes())
print(design["stats"], design["early"])
worlds = set(design["test"])
frames = {}
for k in ("replay", "semantic", "early"):
    df = pd.read_json(root / (k + ".jsonl"), lines=True)
    if len(df) != counts[k] or set(df.world) != worlds:
        raise ValueError(k)
    if k == "early":
        df["mode"] = df.form + "/" + df["mode"]
    if df.duplicated(["world", "mode"]).any() or len(df) != df["mode"].nunique() * len(
        worlds
    ):
        raise ValueError(k + " unbalanced")
    frames[k] = df
    bad = set(df.loc[~df.eligible, "world"])
    print(k, "batch unstable", sorted(bad))


def estimate(key, s):
    v = np.asarray(s, float)
    if not np.isfinite(v).all() or not len(v):
        raise ValueError(key)
    limits = np.quantile(
        np.random.default_rng(250000).choice(v, (5000, len(v))).mean(axis=1),
        [0.025, 0.975],
    )
    print(key, len(v), round(v.mean(), 5), limits.round(5))


for k, df in frames.items():
    stable = df[~df.world.isin(df.loc[~df.eligible, "world"])]
    fields = ["hit", "shift"] + (["old", "old_shift"] if k == "early" else [])
    tables = {
        f: stable.pivot(index="world", columns="mode", values=f).astype(float)
        for f in fields
    }
    for f, v in tables.items():
        for label in v:
            estimate((k, f, label), v[label])
        if k == "replay":
            estimate((k, f, "replay minus sender"), v.replay_all - v.sender)
            estimate((k, f, "restoration loss"), v.sender - v.restore_all)
            for j in range(3):
                estimate(
                    (k, f, "replay vs control", j),
                    v.replay_all - v[f"replay_control{j}"],
                )
                estimate(
                    (k, f, "restore vs control", j),
                    v[f"restore_control{j}"] - v.restore_all,
                )
            for label in v:
                if label.startswith("replay_without_"):
                    estimate(
                        (k, f, "leave-one-out loss", label), v.replay_all - v[label]
                    )
        elif k == "semantic":
            for label in v:
                if label.endswith("_drop_color"):
                    estimate((k, f, "drop color loss", label), v.sender - v[label])
                    estimate(
                        (k, f, "vs random", label),
                        v[label.replace("_color", "_random")] - v[label],
                    )
    if k == "early":
        hits, old = tables["hit"], tables["old"]
        for col in hits:
            if col.startswith("paint/"):
                mode = col.split("/")[1]
                other = "contents/" + mode
                estimate(("new both", mode), hits[col] * hits[other])
                estimate(("new then old", mode), hits[col] * old[other])
                estimate(("old both", mode), old[col] * old[other])
