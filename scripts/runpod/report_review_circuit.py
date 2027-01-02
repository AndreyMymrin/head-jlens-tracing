"""Paired diagnostics for the three review experiments (local CPU)."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
design = json.loads((root / "design.json").read_text())
worlds = {r["world"]: r for r in design["test"]}
rng = np.random.default_rng(2027)
data = {}
for k, n in dict(mediation=27, dense=66, specificity=18, challenge=10).items():
    frame = pd.read_json(root / (k + ".jsonl"), lines=True, precise_float=True)
    if set(frame.world) != set(worlds) or not frame.groupby("world").size().eq(n).all():
        raise ValueError("Incomplete " + k)
    print(k, "unstable worlds", frame.loc[~frame.eligible, "world"].nunique())
    data[k] = frame
stable = sorted(
    set(worlds)
    - set.union(*(set(df.loc[~df.eligible, "world"]) for df in data.values()))
)
print("Complete stable scenes", len(stable))
boot = rng.integers(len(stable), size=(4000, len(stable)))


def ci(a):
    v = np.asarray(a, dtype=float)
    assert len(v) == len(stable) and np.isfinite(v).all()
    return np.r_[v.mean(), np.percentile(v[boot].mean(1), [2.5, 97.5])]


def report(name, v):
    print(name, ci(v).round(4))


def table(key, field, index="alpha"):
    df = data[key]
    return (
        df.pivot(index="world", columns=["mode", index], values=field)
        .loc[stable]
        .astype(float)
    )


fig, ax = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
colors = ["#18599A", "#C44913", "#737F8C"]
df = data["mediation"]
df["late"] = df.response.map(lambda r: r["L31H14"][1])
df["middle"] = df.response.map(lambda r: r["L30H21"][1])
for field in ("shift", "late", "middle", "hit"):
    t = table("mediation", field)
    for a in (1.5, -1.5):

        def delta(m):
            return t[m, a] - t[m, 0]

        effects = [
            delta(m) - delta(base)
            for m, base in [("b", "free"), ("bc", "c"), ("bq", "q")]
        ]
        print(field, a)
        report("B clamp", effects[0])
        report("interaction", effects[0] - effects[1])
        report("vs control receiver", effects[2] - effects[1])
        report(
            "control sender interaction",
            delta("p") - delta("free") - delta("pc") + delta("c"),
        )
        if field == "shift" and a > 0:
            y, lo, hi = np.stack(list(map(ci, effects))).T
            ax[0].bar(
                ["Free", "L30H21 fixed", "L30H22 fixed"],
                y,
                yerr=[y - lo, hi - y],
                color=colors,
                capsize=5,
            )
            ax[0].set(
                title="Effect of fixing L27H4 at α = 1.5",
                ylabel="Extra margin shift (logits)",
            )
t = table("challenge", "shift", "fixed")
for mode in design["doses"]:
    report(mode + " achieved damage", t[mode, True])
    report(mode + " attenuation", t[mode, True] - t[mode, False])
    print("within 2 ± 0.5", sum(abs(t[mode, True] - 2) <= 0.5))
df = data["specificity"]
for readout in ("j", "direct"):
    for idx, role in enumerate(("source", "target", "third")):
        df[role] = [
            r["L30H21_" + readout][1][design["words"].index(worlds[w]["objects"][idx])]
            for r, w in zip(df.response, df.world)
        ]
    src, dst, other = [table("specificity", k) for k in ("source", "target", "third")]
    for mode in ("j_object", "direct_object", "activation", "j_third", "j_color"):

        def contrast(t):
            return t[mode, 1] - t["random", 1]

        print(readout, mode)
        report("target vs third", contrast(dst - other))
        report("source vs third", contrast(src - other))
        report(
            "local target vs third",
            (
                (dst - other)[mode, 0.25]
                - (dst - other)[mode, -0.25]
                - (dst - other)["random", 0.25]
                + (dst - other)["random", -0.25]
            )
            / 0.5,
        )
        if mode == "j_object" and readout == "j":
            y, lo, hi = np.stack([ci(contrast(t)) for t in (src, dst, other)]).T
            ax[1].bar(
                ["Source", "Target", "Third"],
                y,
                yerr=[y - lo, hi - y],
                color=colors,
                capsize=5,
            )
            ax[1].set(
                title="Object edit at L23H0", ylabel="L30H21 J-score change vs random"
            )
t = table("dense", "hit")
for mode, col in zip(("free", "fixed", "control"), colors):
    x = np.array(design["grid"])
    y, lo, hi = np.stack([ci(t[mode, a] * 100) for a in x]).T
    ax[2].plot(x, y, label=mode, color=col)
    ax[2].fill_between(x, lo, hi, color=col, alpha=0.12)
    print(
        mode,
        "first sampled dose reaching 50%",
        next((a for a, b in zip(x, y) if b >= 50), None),
    )
report("fixed-free pp at 1.5", 100 * (t["fixed", 1.5] - t["free", 1.5]))
ax[2].legend()
ax[2].set(
    title="Alternative answer rate", ylabel="Scenes (%)", xlabel="Color edit strength"
)
for a in ax:
    a.axhline(0, color="grey", lw=0.6)
    a.spines[["top", "right"]].set_visible(False)
fig.supxlabel(f"{len(stable)} paired scenes, pointwise 95% bootstrap intervals")
fig.savefig(root.parent / (root.name + "-plots.png"), dpi=170)
