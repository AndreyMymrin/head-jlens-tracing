"""Prospective supplementary audit. Requires numpy and pandas."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])


def read(k):
    return json.loads((root / (k + ".json")).read_bytes())


def stream(k):
    with (root / (k + ".jsonl")).open() as f:
        for line in f:
            yield json.loads(line)


def ci(x):
    x = np.array(x, float)
    return np.round(
        [
            x.mean(),
            *np.quantile(
                np.random.default_rng(112000).choice(x, (10000, len(x))).mean(1),
                [0.025, 0.975],
            ),
        ],
        3,
    )


names = read("design")["scan"]
print(read("design")["counts"], read("frozen")["selected"])


def data(k):
    def simplify(row):
        scan = row.pop("scan", None)
        if scan:
            for site in ["L27H2", "L27H7", "L30H21", "L23H0"]:
                for i, key in enumerate(["obj", "color"]):
                    row[site + key] = scan[names.index(site)][
                        -1 if site == "L30H21" else 0
                    ][i]
        return row

    x = pd.DataFrame(simplify(r) for r in stream(k))
    assert not x.duplicated(["world", "mode"]).any()
    print(k, len(x), x.world.nunique(), x.eligible.sum())
    return x


def pivot(x, k="shift"):
    return x.pivot(index="world", columns="mode", values=k)


for stage in ["completion", "controls"]:
    x = data(stage)
    d, h, c = [pivot(x, k) for k in ("shift", "hit", "correct")]

    def corners(prefix, q, k, base, d=d, h=h, c=c):
        a, b, f, g = [
            prefix + i + "_" + j
            for i, j in [(base, base), (q, base), (base, k), (q, k)]
        ]
        ok = c[a] & h[b] & h[f] & c[g]
        print(
            g,
            h[b].sum(),
            h[f].sum(),
            c[g].sum(),
            ok.sum(),
            ci(ok),
            ci(d[g]),
            ci(d[g] - d[b] - d[f] + d[a]),
        )
        return ok

    if stage == "completion":
        primary = corners("native_", "q4", "k64", "clean")
        for q, k in [
            ("natural", "natural"),
            ("q4", "k64"),
            ("q0", "k0"),
            ("q4", "k16"),
        ]:
            corners("", q, k, "clean")
            if q != "natural":
                corners("native_", q, k, "clean")
    else:
        for key in sorted({v.split("_")[0] for v in d}):
            other = corners(key + "_", "1", "1", "0")
            print("paired", ci(primary.astype(int) - other))

words = read("words")
stats = read("benchmark/behavior")["stats"]
print("gate", [(k, v["correct"]) for k, v in stats.items() if not v["passed"]])
records = []
for r in stream("decode"):
    if r["split"] != "test":
        continue
    for target in ["items", "colors"]:
        labels = r[target]
        y = words.index(labels[r["side"]])
        ids = sorted({words.index(w) for w in labels})
        row = {"world": r["world"], "family": r["family"], "side": r["side"], "target": target}
        attention = np.zeros(len(words))
        for item, mass in zip(labels, r["attention"]):
            attention[words.index(item)] += mass
        for variant in ["raw", "delta"]:
            for name, vec in r[variant].items():
                v = np.array(vec)
                row[variant + name] = int(v[y] == max(v[ids]))
                row[variant + name + "256"] = int(v.argmax() == y)
        for name, v in [("probe", np.array(r[target + "_probe"])), ("att", attention)]:
            row[name] = int(v[y] == max(v[ids]))
            row[name + "256"] = int(v.argmax() == y)
        records.append(row)
df = pd.DataFrame(records)
cols = [
    "rawj",
    "deltaj",
    "rawdirect",
    "deltadirect",
    "rawov",
    "deltaov",
    "rawrandom",
    "rawpermuted",
    "probe",
    "att",
    "rawj256",
    "deltaj256",
    "rawdirect256",
    "probe256",
]
print(df.groupby("target")[cols].mean().round(3).T)
for t, v in df.groupby("target"):
    print(
        t,
        len(v),
        v.world.nunique(),
        v.groupby("family")[
            ["rawj", "deltaj", "rawdirect", "probe", "att", "deltaj256"]
        ]
        .mean()
        .round(2)
        .to_string(),
    )
    print(
        "J-direct, J-att",
        *[ci((v.rawj - v[k]).groupby(v.world).mean()) for k in ["rawdirect", "att"]],
    )

for key in ["interchange", "parallel", "adapt0", "adapt1"]:
    x = data(key)
    cols = [
        "correct",
        "hit",
        "shift",
        "L23H0obj",
        "L23H0color",
        "L30H21obj",
        "L30H21color",
        "L27H2color",
        "L27H7color",
    ]
    print(
        x.groupby("mode")[cols].mean().round(2).to_string()
        if key in ["interchange", "parallel"]
        else x[~x["mode"].str.contains("_")]
        .groupby("mode")[cols]
        .mean()
        .round(2)
        .to_string()
    )
    d = pivot(x)
    if key == "parallel":
        for site in ["best", "random"]:
            print(site, ci(d[site + "joint"] - d.block - d[site + "alone"] + d.clean))
    if key.startswith("adapt"):
        for v in ["A", "B", "plus", "minus"]:
            print(
                v,
                [
                    (k.split("_")[1], ci(d[k] - d[v]).tolist())
                    for k in d
                    if k.startswith(v + "_")
                ],
            )

f = read("frozen")
for arm, anchor, n in [
    ("q", [[19, "h", 11]], 4),
    ("k", [[18, "m", 0], [22, "h", 27], [17, "h", 31], [19, "m", 0]], 64),
]:
    sites = anchor + [t for t in f["orders"][arm] if t not in anchor][:n]
    print("norm overlap", arm, sum(t in sites for t in f["controls"][arm]["norm"]))
x = data("interchange")
for col in ["shift", "L30H21obj", "L30H21color"]:
    d = pivot(x, col)
    for label in ["object_only", "color_only"]:
        print(col, label, ci(d[label + "matched"] - d.randommatched))
for k, v in df.groupby("target"):
    print(k, ci((v.rawj256 - v.rawdirect256).groupby(v.world).mean()))
