"""Validate paired coverage, summarize three-way responses and restoration effects."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
design = json.loads((root / "design.json").read_bytes())
counts = json.loads((root / "counts.json").read_bytes())
print(design["stats"])
worlds = set(design["test"])
expected = {
    "identity": 7,
    "position": 18,
    "factors": 30,
    "directions": 168,
    "bridge": 36,
    "restoration": 50,
}
frames = {}
for key, n in expected.items():
    df = pd.read_json(root / (key + ".jsonl"), lines=True)
    forms = {"original"} if key == "restoration" else {"name", "contents", "paint"}
    if (
        len(df) != counts[key]
        or len(df) != n * len(worlds) * len(forms)
        or set(df.form) != forms
        or set(df.world) != worlds
    ):
        raise ValueError(key + " coverage")
    if df.duplicated(["world", "mode", "form"]).any() or df["mode"].nunique() != n:
        raise ValueError(key + " design")
    df["l23"] = df.l23_new.map(np.mean) - df.l23_old.map(np.mean)
    bad = set(df.loc[~df.eligible, "world"])
    frames[key] = df[~df.world.isin(bad)].copy()
    print(key, "unstable", sorted(bad))
    if key == "directions":
        frames[key]["energy"] = frames[key].rho.map(np.mean)
    if key == "factors":
        print("maximum relative error", df.relative_error.max())
    fields = ["hit", "old", "correct", "shift", "old_shift", "l23"] + (
        ["energy"] if key == "directions" else []
    )
    print(frames[key].groupby(["mode", "form"])[fields].mean().round(5).to_string())


def ci(label, x):
    v = np.asarray(x, float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError(label)
    lo, hi = np.quantile(
        np.random.default_rng(260000).choice(v, (5000, len(v))).mean(1), [0.025, 0.975]
    )
    print(label, len(v), np.round([v.mean(), lo, hi], 5))


for k in ("identity", "position", "factors", "directions"):
    d = frames[k]
    for mode, sub in d.groupby("mode"):
        new = sub.pivot(index="world", columns="form", values="hit")
        old = sub.pivot(index="world", columns="form", values="old")
        for name, signature in {
            "name": "111",
            "locker": "011",
            "object": "001",
            "color": "000",
        }.items():
            match = np.logical_and.reduce(
                [
                    (new if b == "1" else old)[form].astype(bool)
                    for form, b in zip(
                        ("name", "contents", "paint"), signature, strict=True
                    )
                ]
            )
            print(k, mode, name, int(match.sum()), len(match))
for field in ("hit", "shift"):
    v = (
        frames["restoration"]
        .pivot(index="world", columns="mode", values=field)
        .astype(float)
    )
    for label in v:
        ci(("sender minus", label, field), v.sender - v[label])
    for form in ("name", "contents", "paint"):

        def table(k, form=form, field=field):
            z = frames[k]
            return (
                z[z.form == form]
                .pivot(index="world", columns="mode", values=field)
                .astype(float)
            )

        paired = table("identity").join(table("bridge"), how="inner")
        for col in table("bridge"):
            base = col if col.startswith("sham") else col.split("_")[0] + "_all"
            base = "sham" if col.startswith("sham") else base
            ci(("attenuation", form, col, field), paired[base] - paired[col])
