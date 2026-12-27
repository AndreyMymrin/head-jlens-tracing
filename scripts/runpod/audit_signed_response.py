"""Paired world-level audit for signed_response. Pass the extracted directory."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

p = Path(sys.argv[1])


def read(n):
    return json.loads((p / (n + ".json")).read_text())


f = read("frozen")
design = read("design")


def data(n):
    return pd.DataFrame(
        json.loads(s) for s in (p / (n + ".jsonl")).open(encoding="utf8")
    )


def ci(v):
    x = np.asarray(v, float)
    return np.round(
        [
            x.mean(),
            *np.percentile(
                np.random.default_rng(180000).choice(x, (10000, len(x))).mean(1),
                [2.5, 97.5],
            ),
        ],
        3,
    )


print(read("status"), (p / "commit.txt").read_text(), f["doses"])
for k, v in f["averages"].items():
    print(k, np.round(v, 3))
for k, v in f["senders"].items():
    print(k, round(v["scale"], 4), v["receivers"])
c, m, e = map(data, ["curves", "matched", "edges"])
for a in [c, m, e]:
    print(len(a), a.world.nunique(), (~a.eligible).sum(), a.columns.tolist())
    print(a[~a.eligible].groupby(["task", "world"]).size().head())

assert read("status")["status"] == "signed_response_complete"
for df, keys, total in [
    (c, ["sender", "world", "alpha", "fixed"], 88 * len(design["test"])),
    (
        m,
        ["method", "world", "alpha", "fixed"],
        2
        * len(design["test"])
        * sum(len(set(design["grid"] + [a])) for a in f["doses"].values()),
    ),
    (
        e,
        ["sender", "task", "world", "alpha", "receiver", "position", "mode"],
        24
        * len(design["edges"])
        * sum(len(v["receivers"]) for v in f["senders"].values()),
    ),
]:
    assert len(df) == total and not df.duplicated(keys).any() and df.eligible.all()
assert len(data("calibration")) == len(design["development"])


def effects(a, key):
    a = a.copy()
    for t in [
        "L27H4",
        "L26H17",
        "MLP24",
        "MLP25",
        "MLP26",
        "L30H21",
        "L23H0",
        "L23H9",
        "L23H6",
    ]:
        a[t] = a.response.map(lambda v, t=t: v[t][-1 if t == "L30H21" else 0][0])
    a["h4avg"] = a.response.map(lambda v: np.mean([r[0] for r in v["L27H4"]]))
    ix = ["world", key, "alpha"]
    u = a.pivot(index=ix, columns="fixed", values="shift")
    adj = u - u.xs(0, level="alpha").reindex(u.index.droplevel("alpha")).values
    g = a[~a.fixed].set_index(ix)
    g["free"] = adj[False]
    g["clamp"] = adj[True]
    g["protection"] = g.clamp - g.free
    return g.reset_index()


v = effects(c, "sender")
w = effects(m, "method")
for name, a in v.groupby("sender"):
    print(name)
    if name == "triple":
        print(
            a.groupby("alpha")[
                [
                    "free",
                    "clamp",
                    "protection",
                    "L27H4",
                    "h4avg",
                    "q",
                    "gate",
                    "correct",
                    "hit",
                ]
            ]
            .mean()
            .round(3)
            .to_string()
        )
    else:
        print(
            a.groupby("alpha")[["free", "protection", "L27H4"]]
            .mean()
            .round(3)
            .T.to_string()
        )
    for dose in [-1, 1]:
        b = a[a.alpha == dose]
        print(dose, ci(b.protection), ci(b.L27H4), int((dose * b.protection > 0).sum()))

p1 = w[w.primary]
for k, a in p1.groupby("method"):
    print(
        k,
        "damage",
        ci(a.clamp),
        "protection",
        ci(a.protection),
        "H4",
        ci(a.L27H4),
        "hits",
        a.hit.sum(),
        "energy",
        round(a.energy.mean(), 2),
    )
    b = p1[p1.method == "color"].set_index("world")
    u = a.set_index("world")
    ok = u.clamp.sub(2).abs() <= 0.5
    both = ok & (b.clamp.sub(2).abs() <= 0.5)
    print(
        "within",
        ok.sum(),
        both.sum(),
        "matched",
        np.round(
            [
                u.clamp[both].mean(),
                b.clamp[both].mean(),
                u.protection[both].mean(),
                b.protection[both].mean(),
            ],
            3,
        ),
        "gap",
        ci((b.protection - u.protection)[both]) if both.any() else None,
    )
    print("all", ci(b.protection - u.protection))
print(
    c[c.sender == "triple"]
    .groupby(["alpha", "fixed"])[["correct", "hit"]]
    .sum()
    .unstack()
)
g = v[v.sender == "triple"]
print("correlation", g.groupby("alpha")[["clamp", "protection"]].mean().corr())
print(
    "monotone",
    (
        g.pivot(index="world", columns="alpha", values="L27H4").diff(axis=1).iloc[:, 1:]
        < 0
    )
    .all(axis=1)
    .sum(),
)
for var in ["clamp", "protection", "L27H4"]:
    mat = g.pivot(index="world", columns="alpha", values=var)
    print(var, ci((mat[0.25] - mat[-0.25]) / 0.5), ci(mat[1] + mat[-1]))

for i, k in enumerate(["color", "object", "locker"]):
    e[k] = e.receiver_score.map(lambda v, i=i: v[i])
    e["src_" + k] = e.sender_score.map(lambda v, i=i: v[i])
idx = ["sender", "receiver", "world", "task", "mode"]
terms = ["color", "object", "locker", "shift", "src_color", "src_object"]
e0 = e.set_index(idx + ["alpha"])[terms]
der = (e0.xs(0.25, level="alpha") - e0.xs(-0.25, level="alpha")) / 0.5
a = der.xs("free", level="mode").copy()
for mode in ("clamp", "control"):
    a[mode] = der.xs(mode, level="mode")["shift"] - a["shift"]
a["vs_control"] = a.clamp - a.control
avg = a.groupby(level=["sender", "receiver", "world"]).mean()
print(avg.groupby(level=[0, 1]).mean().round(4).to_string())
print("generated", e.groupby(["sender", "mode"])[["hit", "correct"]].mean().round(4))

for (sender, receiver), s in avg.groupby(level=[0, 1]):
    if receiver == "L27H4" or sender.startswith("L23") or receiver == "L23H0":
        print(
            sender,
            receiver,
            *[ci(s[k]) for k in ["color", "object", "shift", "clamp", "vs_control"]],
        )
for name, item in f["senders"].items():
    layer = int(name.split("H")[0][1:])
    sites = ["MLP" + str(layer)]
    for l in range(layer + 1, 32):
        sites += [f"L{l}H{h}" for h in range(16 if l % 4 == 3 else 32)] + [
            "MLP" + str(l)
        ]
    scores = np.asarray(item["scores"])
    for i in (0, 1):
        r, q = np.unravel_index(np.abs(scores[:, :, i]).argmax(), scores.shape[:2])
        print(name, ["object", "color"][i], sites[r], q, round(scores[r, q, i], 3))
print(
    a.loc["L23H0_color"]
    .groupby(level=["receiver", "task"])[["color", "clamp"]]
    .mean()
    .round(3)
)

for i in [0, 1]:
    tmp = e[e.receiver == "L27H4"].copy()
    tmp["readout"] = tmp.response.map(lambda v, i=i: v["L30H21"][-1][i])
    r = tmp.pivot(
        index=["sender", "world", "task", "mode"], columns="alpha", values="readout"
    )
    r = ((r[0.25] - r[-0.25]) / 0.5).unstack("mode").groupby(level=[0, 1]).mean()
    for sender, g1 in r.groupby(level=0):
        print(
            i,
            sender,
            "free",
            ci(g1.free),
            "clamp-free",
            ci(g1.clamp - g1.free),
            "clamp-control",
            ci(g1.clamp - g1.control),
        )
tr = c[c.sender == "triple"]
a = tr[tr.alpha == 1.5].pivot(index="world", columns="fixed", values="hit")
print(
    pd.crosstab(a[False], a[True]), ci(a[True].astype(float) - a[False].astype(float))
)
for dose in [-2, -1, -0.5, 0.5, 1, 1.5, 2]:
    g1 = v[(v.sender == "triple") & (v.alpha == dose)]
    print(dose, g1.protection.mean() / g1.clamp.mean(), np.sum(g1.L27H4 * dose < 0))
for k in ["color", "natural", "other", "random", "object"]:
    g1 = w[(w.method == k) & w.primary]
    print(
        k,
        "fraction",
        g1.protection.mean() / g1.clamp.mean(),
        "median damage",
        g1.clamp.median(),
    )

for name, df in v.groupby("sender"):
    central = df[df.alpha.abs() == 0.25].pivot(
        index="world", columns="alpha", values=["L27H4", "L23H0", "L23H9", "L23H6"]
    )
    delta = central.xs(0.25, level=1, axis=1) - central.xs(-0.25, level=1, axis=1)
    den = (
        delta[["L23H0", "L23H9", "L23H6"]].sum(axis=1)
        if name == "triple"
        else delta[name]
    )
    print(
        "gain",
        name,
        "ratio of means",
        delta.L27H4.mean() / den.mean(),
        "min denominator",
        den.min(),
    )
print("per dose attenuation ratios")
for dose in sorted(set(v.alpha) - {0}):
    df = v[(v.sender == "triple") & (v.alpha == dose)]
    idx = np.random.default_rng(180000).integers(0, len(df), (10000, len(df)))
    print(
        dose,
        df.protection.mean() / df.clamp.mean(),
        np.percentile(
            df.protection.values[idx].mean(1) / df.clamp.values[idx].mean(1),
            [2.5, 97.5],
        ),
    )


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.76, bottom=0.19, wspace=0.29)
    fig.text(
        0.055,
        0.91,
        "How L27H4 responds to a color edit in L23H0, L23H9 and L23H6",
        fontsize=16,
        weight="bold",
        color="#162943",
    )
    fig.text(
        0.055,
        0.843,
        "Qwen3.5-9B   /   64 paired worlds   /   Positive doses favor the alternative color. Shading shows 95% world bootstrap intervals.",
        fontsize=10,
        color="#44596e",
    )
    blue = "#136f85"
    red = "#bf512f"
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cbd5e1")
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.axhline(0, c="#cbd5e1", lw=1)
        ax.grid(axis="y", color="#e2e8f0", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Signed dose (О±)")
        ax.set_xticks([-2, -1, 0, 1, 2])

    def plot(ax, src, key, label, color, scale=1):
        g = src.groupby("alpha")[key]
        x = np.array(sorted(g.groups))
        y, lo, hi = np.array([ci(g.get_group(k) * scale) for k in x]).T
        ax.fill_between(x, lo, hi, color=color, alpha=0.13)
        ax.plot(x, y, "o-", lw=2, ms=4, color=color, label=label)

    axes[0].set_title(
        "A    L27H4 color score change", loc="left", size=11, weight="bold"
    )
    plot(axes[0], v[v.sender == "triple"], "L27H4", "Boundary", blue)
    axes[1].set_title(
        "B    Output margin change (logits)", loc="left", size=11, weight="bold"
    )
    axes[2].set_title(
        "C    Alternative answers (%)", loc="left", size=11, weight="bold"
    )
    for fixed, label, color in [(True, "H4 clamped", red), (False, "H4 free", blue)]:
        plot(
            axes[1], v[v.sender == "triple"], "clamp" if fixed else "free", label, color
        )
        plot(axes[2], tr[tr.fixed == fixed], "hit", label, color, 100)
    for ax in axes[1:]:
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(p.parent / (p.name + "-curves.png"), dpi=160)
    plt.close(fig)


if "--plot" in sys.argv:
    figure()
