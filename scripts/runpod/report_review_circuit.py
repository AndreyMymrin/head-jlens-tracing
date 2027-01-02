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

# Checks and slide figures for the matched run.
m = data["mediation"]
for name, pos, letter in [("L27H4", 0, "b"), ("L30H21", 1, "c")]:
    print(
        "clamped",
        name,
        max(abs(y[name][pos]) for y in m[m["mode"].str.contains(letter)].response),
    )
print("zero", m[m.alpha == 0]["shift"].abs().max())
t = table("mediation", "shift")
a = t["b", 1.5] - t["free", 1.5]
b = t["bc", 1.5] - t["c", 1.5]
q = t["bq", 1.5] - t["q", 1.5]
for v in [a, b, q]:
    report("margin", v)
print(
    "ratio",
    1 - b.mean() / a.mean(),
    np.quantile(1 - b.values[boot].mean(1) / a.values[boot].mean(1), [0.025, 0.975]),
)
print("sign", sum(a > b))
d = table("dense", "hit")
print(d.loc[:, [(k, 1.5) for k in ("free", "fixed", "control")]].sum())
print((d.fixed[1.5] - d.free[1.5]).value_counts())
print("same", (d.fixed[1.5] - table("mediation", "hit")["b", 1.5]).abs().sum())
w = data["specificity"]
for i, k in enumerate(["source", "target", "third"]):
    w[k] = [
        v["L30H21_j"][1][design["words"].index(worlds[seed]["objects"][i])]
        for seed, v in zip(w.world, w.response)
    ]
x = table("specificity", "target") - table("specificity", "third")
report("J minus direct", x.j_object[1] - x.direct_object[1])
report("J minus activation", x.j_object[1] - x.activation[1])
report("J minus third steering", x.j_object[1] - x.j_third[1])
vals = []
for k in ("source", "target", "third", "shift", "hit"):
    t = table("specificity", k)
    v = t.j_object[1] - t.random[1]
    report(k, v)
    vals.append(v)
    print(k, t.j_object[1].mean(), t.random[1].mean(), t.j_color[1].mean())
print("individual", sum((vals[0] < 0) & (vals[1] > 0)))
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#17283D",
    }
)
navy, orange, grey, green = "#18599A", "#C44913", "#697789", "#008577"


def startplot():
    f, h = plt.subplots(figsize=(9.6, 5.1), layout="constrained")
    h.set_axisbelow(True)
    h.grid(axis="y", alpha=0.18)
    f.supxlabel(
        "Qwen3.5-9B     /     256 paired scenes     /     Pointwise 95% bootstrap intervals",
        fontsize=10,
    )
    return f, h


def saveplot(f, title):
    for ext in ("png", "pdf"):
        f.savefig(root.parent / (root.name + "-" + title + "." + ext), dpi=160)
    plt.close(f)


def barplot(values, labels, cols, title, ylabel, limits, key):
    f, h = startplot()
    y, lo, hi = np.stack(list(map(ci, values))).T
    h.bar(labels, y, color=cols, width=0.56, yerr=[y - lo, hi - y], capsize=5)
    h.set_ylim(*limits)
    h.set_ylabel(ylabel)
    h.set_title(title, weight="bold", pad=12)
    h.axhline(0, color=grey, lw=0.9)
    for i, m in enumerate(y):
        h.text(
            i,
            hi[i] + 0.035 if m > 0 else lo[i] - 0.035,
            f"{m:+.3f}",
            ha="center",
            va="bottom" if m > 0 else "top",
            weight="bold",
        )
    saveplot(f, key)


barplot(
    [a, b, q],
    ["No further clamp", "L30H21 fixed", "L30H22 fixed\n(control)"],
    [navy, orange, grey],
    "Effect of fixing L27H4 at color edit strength 1.5",
    "Additional margin shift (logits)",
    (0, 1.1),
    "mediation",
)
barplot(
    vals[:3],
    ["Original object", "Target object", "Third object"],
    [orange, green, grey],
    "L30H21 response to an object edit in L23H0",
    "J-score change relative to a random edit",
    (-0.7, 0.7),
    "specificity",
)
f, h = startplot()
grid = np.array(design["grid"])
for key, label, col, ls in [
    ("fixed", "L27H4 fixed", orange, "-"),
    ("free", "L27H4 free", navy, "-"),
    ("control", "Random head fixed", grey, "--"),
]:
    y, lo, hi = np.stack([ci(d[key, g] * 100) for g in grid]).T
    h.plot(
        grid,
        y,
        ls,
        color=col,
        label=label,
        lw=2.6,
        marker="o" if key != "control" else None,
        ms=4,
    )
    h.fill_between(grid, lo, hi, alpha=0.1, color=col)
h.set(
    ylim=(-2, 103),
    xlim=(0.99, 2.01),
    xticks=np.arange(1, 2.01, 0.1),
    xlabel="Color edit strength (α)",
    ylabel="Alternative answers (%)",
)
h.axhline(50, color=grey, lw=1, ls=":")
h.legend(frameon=False, loc="upper left")
h.set_title(
    "Fixing L27H4 lowers the edit strength needed to switch answers",
    weight="bold",
    pad=12,
)
saveplot(f, "dense")
