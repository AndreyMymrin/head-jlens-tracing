"""Plot complete paired scenes and exact positional comparisons, including interim looks."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = root.parent
rng = np.random.default_rng(112)
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#182B40",
        "text.color": "#182B40",
        "axes.grid": True,
        "grid.alpha": 0.18,
    }
)
blue, green, red, grey = "#225B9F", "#008577", "#BF4B1E", "#67758B"


def save(fig, name):
    fig.savefig(out / (name + ".png"), dpi=165, bbox_inches="tight")
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def ci(y):
    means = np.array(
        [y[rng.integers(len(y), size=(200, len(y)))].mean(1) for _ in range(20)]
    )
    return np.quantile(np.concatenate(means), [0.025, 0.975], axis=0)


def comp():
    df = pd.read_json(root / "curves.jsonl", lines=True)
    assert not df.duplicated(["world", "template", "alpha", "mode"]).any()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("How L27H4 changes the effect of a color edit", size=20, weight="bold")
    for j, (key, part) in enumerate(df.groupby("template")):
        included = part.groupby("world").eligible.agg(["size", "all"])
        worlds = included.index[(included["size"] == 54) & included["all"]]
        if not len(worlds):
            continue
        part = part[part.world.isin(worlds)]

        def array(field, mode):
            t = part[part["mode"] == mode].pivot(
                index="world", columns="alpha", values=field
            )
            return t.to_numpy(float)

        dose = np.sort(part.alpha.unique())
        center = list(dose).index(0)
        ix = list(dose).index(1.5)

        def shift(m):
            x = array("shift", m)
            return x - x[:, [center]]

        print(key, len(worlds), "excluded", len(included) - len(worlds))
        axes[0, j].set_title(
            f"{key.capitalize()} question   (n = {len(worlds)})".replace(
                "Paraphrase question", "Reworded question"
            )
        )
        for m, label, col, ls in [
            ("free", "Free", blue, "-"),
            ("control", "Random head fixed", grey, ":"),
            ("fixed", "L27H4 fixed", red, "-"),
        ]:
            y = array("hit", m) * 100
            ax = axes[0, j]
            lo, hi = ci(y)
            ax.fill_between(dose, lo, hi, color=col, alpha=0.11)
            ax.plot(dose, y.mean(0), ls, marker="o", ms=4, label=label, color=col, lw=2)
            ax.set(xlim=(-0.08, 2.08), ylim=(-4, 104), xticks=dose[center:])
            print(m, y[:, ix].sum() / 100, "at 1.5")
        delta = array("hit", "fixed") - array("hit", "free")
        print(
            "paired pp",
            100 * delta[:, ix].mean(),
            ci(100 * delta[:, ix]),
            "discordant",
            sum(delta[:, ix] > 0),
            sum(delta[:, ix] < 0),
        )
        ax = axes[1, j]
        for mode, label, col, ls in [
            ("fixed", "L27H4", red, "-"),
            ("query", "Query", blue, "--"),
            ("gate", "Gate", grey, ":"),
            ("both", "Query + gate", green, "-."),
        ]:
            val = shift(mode) - shift("free")
            lo, hi = ci(val)
            ax.fill_between(dose, lo, hi, color=col, alpha=0.09)
            ax.plot(
                dose, val.mean(0), ls, marker="o", ms=3, color=col, lw=2, label=label
            )
            print(mode, "margin", val[:, ix].mean(), ci(val[:, ix]))
        ax.set(xlabel="Signed color edit strength", xticks=[-2, -1, 0, 1, 2])
        ratio = (shift("fixed") - shift("free")).mean(0) / np.where(
            dose == 0, np.nan, shift("fixed").mean(0)
        )
        print("attenuation", ratio.round(3))
        print("monotone H4", sum((np.diff(array("h4", "free"), axis=1) < 0).all(1)))
    for i in range(2):
        axes[i, 0].legend(frameon=False, loc="upper left", fontsize=10)
        axes[0, i].set_xlabel("Color edit strength toward the alternative")
    axes[0, 0].set_ylabel("Alternative answers (%)")
    axes[1, 0].set_ylabel("Fixed minus free margin shift (logits)")
    fig.supxlabel(
        "Qwen3.5-9B   /   L23H0, H9 and H6   /   Shading shows pointwise 95% scene bootstrap intervals",
        fontsize=10,
    )
    save(fig, "compensation")


def omega():
    data = pd.read_json(root / "omega.jsonl", lines=True)
    agree = pd.read_json(root / "agreement.jsonl", lines=True)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12, 5), layout="constrained")
    fig.suptitle(
        "Positional О© estimates against exact derivatives", size=19, weight="bold"
    )
    for j, (band, label) in enumerate(
        [("same", "Same position"), ("future", "Future only")]
    ):
        ax = axes[j]
        ax.set_title(label)
        for k, col in zip(
            [1, 2, 4, 8, 16, 32],
            ["#9A3817", "#DA7E30", "#AC9828", green, blue, "#73449F"],
        ):
            rows = data[(data.band == band) & (data.k == k)]
            ns = []
            vals = []
            for n, g in rows.groupby("n"):
                if len(g) != 2:
                    continue
                ns.append(n)
                vals.append(100 * np.median(np.stack(g.relative)))
                if n == data.n.max():
                    print(
                        band,
                        n,
                        k,
                        "error%, p90%, cosine, rho, overlap",
                        np.round(
                            [
                                vals[-1],
                                100 * np.quantile(np.stack(g.relative), 0.9),
                                np.median(np.stack(g.cosine)),
                                g.rho.mean(),
                                g.overlap.mean(),
                            ],
                            5,
                        ),
                    )
            ax.plot(ns, vals, "o-", label=str(k), lw=2, ms=5, color=col)
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Number of fitting texts",
            xticks=ns,
            xticklabels=ns,
        )
        ax.minorticks_off()
        if j == 0:
            ax.set_ylabel("Median relative error (%)")
        if len(agree):
            v = agree[(agree.band == j) & (agree.n == data.n.max())]
            if len(v):
                r = np.stack(v.raw)
                m = np.stack(v.margins)
                print(
                    "agreement",
                    band,
                    len(v),
                    (r[:, 1:-1] == r[:, [0]]).mean(0),
                    "exact changed",
                    sum(r[:, 0] != r[:, -1]),
                    "mean abs margin error",
                    abs(m[:, 1:-1] - m[:, [0]]).mean(0),
                )
    axes[1].legend(title="Probes", frameon=False, ncol=2, fontsize=10)
    fig.supxlabel(
        "32 layers Г— 2 contrasts   /   32 positions   /   Independent coordinate reference   /   Log scales",
        fontsize=10,
    )
    save(fig, "omega-convergence")


if (root / "curves.jsonl").stat().st_size:
    comp()
if (root / "omega.jsonl").exists() and (root / "omega.jsonl").stat().st_size:
    omega()
