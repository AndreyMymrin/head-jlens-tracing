import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

p = Path(sys.argv[1])


def read(s):
    return json.loads((p / (s + ".json")).read_bytes())


def load(s):
    return pd.read_json(p / (s + ".jsonl"), lines=True)


def ci(x):
    x = np.asarray(x, float)
    return np.round(
        [
            x.mean(),
            *np.quantile(
                np.random.default_rng(130000).choice(x, (10000, len(x))).mean(1),
                [0.025, 0.975],
            ),
        ],
        3,
    )


x = load("dual")
x["mode"] = x["mode"].str[6:]
for k in ("shift", "hit"):
    a = x.pivot_table(
        index="mode",
        columns="task",
        values=k,
        aggfunc="mean" if k == "shift" else "sum",
    )
    print(
        a.loc[a.index.str.contains("unique_matched|j_.*_unit|natural|random")].round(2)
    )
for t, v in x.groupby("task"):
    z = v.pivot(index="world", columns="mode", values="shift")
    for method in ["j", "direct", "probe", "mean"]:
        hit = z[method + "_" + t + "_unique_matched"]
        miss = z[
            [
                method + "_" + l + "_unique_matched"
                for l in ["object", "color", "locker"]
                if l != t
            ]
        ].mean(1)
        print(t, method, ci(hit - miss), ci(hit - z["direct_" + t + "_unique_matched"]))
y = load("tokens")
print("errors", y.error.max())
g = []
for row in y.itertuples():
    for k, ids in row.groups.items():
        g.append([k, np.array(row.mass)[ids].sum(), *np.array(row.scores)[ids].sum(0)])
print(pd.DataFrame(g).groupby(0).mean().round(3))
z = load("sources")
print(z.groupby("mode").agg({"shift": "mean", "correct": "sum", "hit": "sum"}).round(2))

x = load("matched")
x["score"] = np.array(x.semantic.tolist())[:, 0, 0, 1]
d = x.pivot(index="world", columns="mode", values="shift")
for label, g in x[~x["mode"].str.contains("_")].groupby("mode"):
    k = label + "_L20H14-L27H2-L27H7"
    print(
        label,
        len(g),
        round(g.score.mean(), 2),
        round(g["shift"].mean(), 2),
        int(g.hit.sum()),
        ci((d[k] - d[label]).dropna()),
    )
b = load("backup")
for label in ["selected", "matched"]:
    z = b[b["mode"].str.startswith(label)].copy()
    z["mask"] = z["mode"].str.split("_").str[1].astype(int)
    print(
        label,
        z[z["mask"].isin([0, 63])]
        .groupby("mode")
        .agg({"shift": "mean", "correct": "sum"})
        .round(3),
    )
    for op in ["zero", "resample"]:
        a = z[z["mode"].str.contains(op + "_1")].pivot(
            index="world", columns="mask", values="shift"
        )
        print(op, "top", a.mean().nlargest(4).round(2).to_dict())
        for i in range(6):
            ids = [j for j in range(64) if not j & (1 << i)]
            print(
                i, ci((a[[j + (1 << i) for j in ids]].values - a[ids].values).mean(1))
            )
y = load("domain")
print(y.groupby(["mode", "task"])["shift"].mean().unstack().dropna().round(2))
print(y.groupby(["mode", "task"])["hit"].sum().unstack().dropna())
print(load("transport").groupby("task")[["sender", "receiver"]].first())

x = load("dual")
for t, g in x.groupby("task"):
    v = g[g["mode"].str.endswith("unique_matched") & g["mode"].str.contains("_j_")]
    for label, w in v.groupby("mode"):
        print(
            t,
            label,
            np.array([z["L30H21"] for z in w.response]).mean(0).round(2),
            int((w["shift"] > 0).sum()),
        )
    print("natural", g[g["mode"].str.endswith("natural")].hit.sum())
b = load("backup")
d = b.pivot(index="world", columns="mode", values="shift")
for key in ["selected", "matched"]:
    for mask in [1, 6, 32, 62, 63]:
        z = key + "_" + str(mask)
        print(
            z,
            ci(d[z + "_zero_1"] - d[z + "_zero_0"] - d[key + "_0_zero_1"]),
            ci(d[z + "_restore_1"] - d[key + "_0_zero_1"]),
            b[b["mode"] == z + "_zero_1"].correct.sum(),
        )
print(load("masks").iloc[:2].sites.tolist())
z = load("matched")
z["score"] = np.array(z.semantic.tolist())[:, 0, 0, 1]
g = z[z["mode"].str.fullmatch("swap[12468]")]
print("actual", len(g), ((g.score - g["mode"].str[-1].astype(int)).abs() <= 0.25).sum())
for t, g in load("domain").query("mode=='group16'").groupby("task"):
    print(t, g.correct.sum(), g.hit.sum(), g.raw.tolist()[:4])

rows = {
    a["world"]: a
    for a in read("behavior")["rows"]
    if a["rel"] == "color" and a["side"] == 0
}

total = Counter()
for x in load("tokens").itertuples():
    ids = rows[x.world]["ids"]
    for i in x.groups["other"]:
        total[ids[i]] += x.mass[i] / 48
print("other", total.most_common(5))
z = load("matched")
z["score"] = np.array(z.semantic.tolist())[:, 0, 0, 1]
for v in ["swap", "reinforce", "random", "third"]:
    g = z[z["mode"].str.fullmatch(v + "[12468]")]
    ok = g[
        (
            g.score - g["mode"].str[-1].astype(int) * (-1 if v == "reinforce" else 1)
        ).abs()
        <= 0.25
    ]
    print(v, len(ok), len(g), ok.world.nunique())
for t, df in load("dual").groupby("task"):
    a = df.pivot(index="world", columns="mode", values="shift")
    for v in ["unit", "matched"]:
        print(
            t,
            v,
            ci(
                a["L23H0_j_" + t + "_unique_" + v]
                - a["L23H0_direct_" + t + "_unique_" + v]
            ),
        )

dots = []
for x in load("tokens").itertuples():
    ids = rows[x.world]["ids"]
    idx = [i for i in x.groups["other"] if ids[i] == 13]
    assert len(idx) == 9
    dots.append(np.column_stack([np.array(x.mass)[idx], np.array(x.scores)[idx]]))
print("punctuation", np.mean(dots, axis=0).round(3))
print("example", rows[x.world]["question"], idx)
