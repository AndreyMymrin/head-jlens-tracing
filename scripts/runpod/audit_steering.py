import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

p = Path(sys.argv[1])


def read(n):
    d = pd.read_json(p / (n + ".jsonl"), lines=True)
    assert not d.duplicated(["world", "task", "mode"]).any()
    print(n, len(d), "clean failures", (~d.eligible).sum())
    return d


print(json.loads((p / "design.json").read_text())["counts"])
f = json.loads((p / "frozen.json").read_text())
print(f["scale"], str(f["orders"])[:130])
s, m, b, u = map(read, ["single", "multi", "backup", "upstream"])


def report(d):
    print(
        d.groupby(["task", "mode"])
        .agg(
            delta=("shift", "mean"),
            hits=("hit", "sum"),
            correct=("correct", "sum"),
            n=("world", "size"),
        )
        .round(2)
        .to_string()
    )


report(
    s[
        s["mode"].isin(
            [
                "natural",
                "j_color_1.0",
                "j_object_1.0",
                "j_locker_1.0",
                "random0_any_1.0",
            ]
        )
    ]
)
report(b[~b["mode"].str.startswith("mix")])


def ci(x):
    x = np.asarray(x)
    rng = np.random.default_rng(150000)
    return np.round(
        [x.mean(), *np.percentile(rng.choice(x, (10000, len(x))).mean(1), [2.5, 97.5])],
        3,
    )


for task, g in s.groupby("task"):
    key = task.split("_")[1]
    df = g.pivot(index="world", columns="mode", values="shift")
    j = df[f"j_{key}_1.0"]
    print(
        task,
        "J",
        ci(j),
        "positive",
        (j > 0).sum(),
        "gain over direct",
        ci(j - df[f"direct_{key}_1.0"]),
    )
    print(
        g[g["mode"].str.contains("_" + key + "_")]
        .groupby("mode")
        .agg({"shift": "mean", "hit": "sum", "correct": "sum"})
        .round(2)
        .T.to_string()
    )
for t, g in m.groupby("task"):
    k = t.split("_")[1]
    q = g[
        g["mode"].str.match(f"((j|direct)_{k}_.*_1.0|natural_.*|random0_any_.*_1.0)$")
    ].copy()
    q["k"] = q["mode"].str.extract(r"_(\d+)(?:_|$)")[0].astype(int)
    q["method"] = (
        q["mode"].str.split("_").str[0]
        + "_"
        + q["mode"].str.split("_").str[3].fillna("")
    )
    print(t)
    print(
        q.pivot_table(
            index="method",
            columns="k",
            values=["shift", "hit", "correct"],
            aggfunc={"shift": "mean", "hit": "sum", "correct": "sum"},
        )
        .round(2)
        .to_string()
    )

x = b.pivot(index="world", columns="mode", values="shift")
for head in [4, 0, 3, 5, 9, 14]:
    print(head, ci(x[f"blocked_L27H{head}"] - x.blocked - x[f"clean_L27H{head}"]))
for bg in [0, 1]:
    base = x.blocked * bg
    print(
        "mix",
        bg,
        [
            (i, ci(x[f"mix_{bg}_{i}"] - base).tolist())
            for i in [1, 2, 3, 4, 7, 8, 11, 12, 14, 15]
        ],
    )
    g = u[u["mode"].str.startswith(str(bg) + "_")].copy()
    g["relative"] = g["shift"] - g.world.map(base)
    g["score"] = g.response.map(lambda a: a["L27H4"][1]) - g.world.map(
        b[b["mode"] == ["clean", "blocked"][bg]]
        .set_index("world")
        .response.map(lambda a: a["L27H4"][1])
    )
    v = g.groupby("mode")[["relative", "score"]].mean()
    for col in v:
        print(v.loc[v[col].abs().nlargest(3).index].round(3))
h = pd.read_json(p / "h4.jsonl", lines=True)
print(
    h.error.max(),
    np.array(h.gate_norm.tolist()).mean((0, 2)),
    np.array(h.actual.tolist()).mean((0, 2)),
)
for t, g in m.groupby("task"):
    k = t.split("_")[1]
    for n in [8, 16, 32]:
        z = g[g["mode"].str.endswith(f"_{n}_each_1.0") & g["mode"].str.startswith("j_")]
        print(
            t,
            n,
            z.groupby("mode")
            .agg({"shift": "mean", "hit": "sum", "correct": "sum"})
            .round(2)
            .values.T.tolist(),
        )
for t, k in [("color", 8), ("object", 16), ("locker", 8)]:
    q = m[m.task == "base_" + t]
    for policy in ["each", "total"]:
        z = q.pivot(index="world", columns="mode", values="shift")
        j = z[f"j_{t}_{k}_{policy}_1.0"]
        print(
            t,
            policy,
            "gain",
            ci(j - z[f"direct_{t}_{k}_{policy}_1.0"]),
            "vs one",
            ci(j - z[f"j_{t}_1_{policy}_1.0"]),
        )
    print(
        "both off-target source correct",
        q[
            (q["mode"].str.startswith("j_"))
            & q["mode"].str.endswith(f"_{k}_each_1.0")
            & ~q["mode"].str.startswith(f"j_{t}_")
        ]
        .groupby("world")
        .correct.all()
        .sum(),
    )
print("recovery", b.groupby("mode").correct.sum().filter(regex="mix_1_(1|8|11|15)$"))

print({t: o[:8] for t, o in f["orders"].items()})
v = b.pivot(index="world", columns="mode", values="correct")
print(pd.crosstab(v.blocked, v.blocked_L27H4))
print(ci(x.mix_1_15 - x.mix_1_9))
print(ci(x.mix_1_9 - x.blocked))
print(ci(x.mix_1_15 - x.blocked))
print("sign", ((x.blocked_L27H4 - x.blocked - x.clean_L27H4) > 0).sum())
for task, g in m.groupby("task"):
    k = task.split("_")[1]
    q = g[g["mode"].str.match(f"j_{k}_.*_total_1.0")]
    print(task, q.groupby("mode").hit.sum().to_dict())
