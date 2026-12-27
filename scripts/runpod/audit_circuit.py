"""Reproduce paired results from a completed circuit_audit directory."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

p = Path(sys.argv[1])


def read(n):
    d = pd.read_json(p / (n + ".jsonl"), lines=True)
    keys = [k for k in ["world", "task", "mode", "scope", "fill", "stage"] if k in d]
    assert not d.duplicated(keys).any()
    print(n, len(d), d.world.nunique(), (~d.eligible).sum() if "eligible" in d else "")
    return d


def ci(x):
    x = np.asarray(x, dtype=float)
    return np.round(
        [
            x.mean(),
            *np.percentile(
                np.random.default_rng(160000).choice(x, (10000, len(x))).mean(1),
                [2.5, 97.5],
            ),
        ],
        3,
    )


t, b, d, f, s = map(read, ["transfer", "mediation", "damage", "factors", "sparse"])

assert json.loads((p / "status.json").read_text())["status"] == "circuit_audit_complete"
assert [len(v) for v in (t, b, d, f, s)] == [14592, 3840, 3840, 1408, 9216]
assert all(v.eligible.all() for v in (t, b, d))
print("Max reconstruction error", f.error.max())

frozen = json.loads((p / "frozen.json").read_text())
rows = json.loads((p / "behavior.json").read_text())["rows"]
print(frozen["original"]["scale"])
t[["head", "method"]] = t["mode"].str.split("_", n=1, expand=True)


def pair_stats(g):
    a = g.pivot(index="world", columns="task", values="shift")
    return pd.Series(
        {
            "delta": a.values.mean(),
            "positive": (a > 0).all(axis=1).sum(),
            "hits": g.hit.sum(),
            "both": g.groupby("world").hit.all().sum(),
            "correct": g.correct.sum(),
            "other": (~g.hit & ~g.correct).sum(),
        }
    )


tab = t.groupby(["head", "method"])[["world", "task", "shift", "hit", "correct"]].apply(
    pair_stats
)
print(tab.loc[["group", "L23H0", "L27H4"]].round(2))


def wide(g, k="shift"):
    return g.pivot(index="world", columns="mode", values=k)


x = wide(b)
y = wide(d)
z = wide(d, "correct")


def contrast(x, k, base, suffix):
    return (x[k + suffix] - x[base + suffix]) - (x[k] - x[base])


for k in f[f.stage == "mediation"]["mode"].unique():
    if k in ["clean", "blocked"]:
        continue
    base = "clean" if k.startswith("0") else "blocked"
    q = f[(f.stage == "mediation") & (f["mode"] == k)]
    print(
        k,
        "H4",
        ci(q.semantic.map(lambda v: v["color"][0])),
        "free",
        ci(x[k] - x[base]),
        "clamp minus free",
        ci(contrast(x, k, base, "_clamp")),
        "q/g/qg",
        np.round([contrast(x, k, base, a).mean() for a in ["_q", "_gate", "_qg"]], 3),
    )
for k in f[f.stage == "damage"]["mode"].unique():
    q = f[(f.stage == "damage") & (f["mode"] == k)]
    print(
        k,
        "correct",
        z[[k, k + "_clamp", k + "_off"]].sum().tolist(),
        "shift",
        ci(y[k]),
        "clamp",
        ci(contrast(y, k, "clean", "_clamp")),
        "off",
        ci(contrast(y, k, "clean", "_off")),
        "qg",
        round(contrast(y, k, "clean", "_qg").mean(), 3),
        "H4",
        np.round(
            [
                [
                    np.mean([v[key][0] for v in q.semantic])
                    for key in ["color", "object", "locker"]
                ]
            ],
            3,
        ),
    )

bad = s.loc[~s.eligible, ["task", "world"]].drop_duplicates()
print(bad)
ss = s[~s.world.isin(bad.world)].copy()
ss[["ranker", "action", "k"]] = ss["mode"].str.split("_", expand=True)
ss["k"] = ss.k.astype(int)
print(
    ss.groupby(["task", "action", "scope", "fill", "ranker", "k"])
    .correct.sum()
    .unstack()
    .to_string()
)

for task, info in frozen.items():
    print(task, info["order"][16:32])
    print(
        "heads retained by layer",
        np.bincount([v[0] for v in info["order"][:512]], minlength=32),
    )
r = ss[ss.action == "retain"]
for k in (32, 512):
    print(k, ascii(r[r.k == k].raw.value_counts().head(6).to_dict()))
for key in ("color_erase", "color_-1", "color_1", "zero"):
    a = contrast(y, key, "clean", "_clamp")
    print(
        key,
        (a > 0).sum(),
        ci(a - contrast(y, key, "clean", "_qg")),
        ci(contrast(y, key, "clean", "_q")),
        ci(contrast(y, key, "clean", "_gate")),
    )
for name in ["L23H0", "L27H4", "L30H21"]:
    for i in [0, 1]:
        t[name + str(i)] = t.response.map(lambda v, name=name, i=i: v[name][i])
w = t.groupby(["head", "world", "method"])["shift"].mean().unstack()
print((w.j - w.random).groupby(level=0).mean().nlargest(6))
print(
    t[t["head"].isin(["L23H0", "L17H5", "L16H1", "L0H18"])]
    .groupby(["head", "method"])[
        ["shift", "L23H00", "L23H01", "L27H40", "L27H41", "L30H210", "L30H211"]
    ]
    .mean()
    .round(2)
    .to_string()
)

for k in ("L23H0", "L12H10", "L11H14", "group"):
    print(k, tab.loc[k].round(3))
    for metric in ["shift", "L30H210", "L30H211"]:
        a = t[t["head"] == k].groupby(["world", "method"])[metric].mean().unstack()
        print(
            metric,
            "j-random",
            ci(a.j - a.random),
            "object_only-random",
            ci(a.object_only - a.random),
        )
print("both max", tab.groupby("method").both.max())
for k in ["color_erase", "color_-1", "color_1", "zero"]:
    print(
        k,
        ci(
            contrast(y, k, "clean", "_clamp")
            - contrast(y, "color_random", "clean", "_clamp")
        ),
        ci(
            f[(f.stage == "damage") & (f["mode"] == k)].semantic.map(
                lambda v: v["color"][0]
            )
        ),
    )
for task in ss.task.unique():
    g = ss[
        (ss.task == task)
        & (ss.action == "remove")
        & (ss.scope == "all")
        & (ss.fill == "mean")
    ]
    for k in (32, 128):
        a = (
            g[g.k == k]
            .pivot(index="world", columns="ranker", values="correct")
            .astype(int)
        )
        print(task, k, ci(a.shuffle - a.j))
print("retain think", r.raw.str.contains("<think>").mean())
print(
    "bad world source",
    [
        (a["answer"], a["raw"])
        for a in rows
        if a["world"] == 160012 and a["rel"] == "original"
    ],
)
print("sparse top32 responses")
for task in ss.task.unique():
    g = ss[
        (ss.task == task)
        & (ss.action == "remove")
        & (ss.scope == "all")
        & (ss.fill == "mean")
        & (ss.k == 32)
    ]
    for label, q in g.groupby("ranker"):
        print(task, label, ascii(q.raw.value_counts().head(6).to_dict()))

print("control offsets", y[["clean_clamp", "clean_off"]].mean())
print(
    "legs source answers",
    ss[ss.task == "legs"].drop_duplicates("world").clean.value_counts(),
)
print("color shift sign by world")
for k in ("color_erase", "color_-1", "color_1", "zero"):
    a = f[(f.stage == "damage") & (f["mode"] == k)].semantic.map(
        lambda v: v["color"][0]
    )
    print(k, (a < 0).sum(), (a > 0).sum())
print("L30H21 responses in group")
print(t[t["head"] == "group"].groupby("method")[["L30H210", "L30H211"]].mean())
print("unfiltered sparse counts")
print(
    s[
        (s.scope == "all")
        & (s.fill == "mean")
        & s["mode"].isin(["j_remove_32", "shuffle_remove_32"])
    ]
    .groupby(["task", "mode"])
    .correct.sum()
)
