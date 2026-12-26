"""Supplementary paired diagnostics for a validated, extracted flow archive."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(p):
    def read(key):
        return json.loads((p / (key + ".json")).read_bytes())

    def load(key):
        return pd.read_json(p / (key + ".jsonl"), lines=True)

    def ci(x):
        x = np.array(x, float)
        return np.round(
            [
                x.mean(),
                *np.quantile(
                    np.random.default_rng(98500).choice(x, (10000, len(x))).mean(1),
                    [0.025, 0.975],
                ),
            ],
            3,
        )

    def grid(stage):
        x = load(stage)
        return [
            x.pivot(index="world", columns="mode", values=k)
            for k in ["shift", "hit", "correct"]
        ]

    s, h, c = grid("completion")

    def corners(q, k, prefix=""):
        a, b, d, e = [
            prefix + i + "_" + j
            for i, j in [("clean", "clean"), (q, "clean"), ("clean", k), (q, k)]
        ]
        return [
            int(h[b].sum()),
            int(h[d].sum()),
            int(c[e].sum()),
            int((c[a] & h[b] & h[d] & c[e]).sum()),
            *np.round([s[b].mean(), s[d].mean(), s[e].mean()], 2),
            *ci(s[e] - s[b] - s[d] + s[a]),
        ]

    for q in ["natural", "induced", "q0", "q4", "q16", "q64"]:
        for k in ["natural", "k0", "k4", "k16", "k64"]:
            if q == "natural" or k == "natural" or q[1:] == k[1:]:
                print(q, k, *corners(q, k))
    for n in ["0", "4", "16", "64"]:
        print("native", n, *corners("q" + n, "k" + n, "native_"))
    print("orders", [(key, v[:6]) for key, v in read("frozen")["orders"].items()])
    r = load("routing")
    for i in ["q", "k"]:
        print(
            i,
            [
                (key, np.array(v[i].tolist()).mean(0).round(2).tolist())
                for key, v in r.groupby("mode")
                if key.startswith("clean_")
                and i == "k"
                or key.endswith("_clean")
                and i == "q"
            ],
        )
    s, h, c = grid("subsets")
    for i in range(8):
        print(
            i,
            *corners("natural", "natural", str(i) + "_"),
            [
                (
                    k,
                    round(s[f"{i}_{k}"].mean(), 2),
                    int(h[f"{i}_{k}"].sum()),
                    int(c[f"{i}_{k}"].sum()),
                )
                for k in ["restore", "replay", "zero"]
            ],
        )

    b = load("binding")
    perm = list(itertools.permutations(range(3)))
    b["slot"] = [perm[i].index(j) for i, j in zip(b.perm, b.who)]
    b["cycle"] = b.perm.isin([3, 4])
    b["type"] = np.select(
        [b.slot == 0, b.slot == 2], ["original", "third"], default="second"
    )
    print(
        b.groupby(["style", "type"]).success.sum().unstack(),
        b.groupby("style").success.sum(),
    )
    print(b.groupby(["who", "slot"]).success.agg(["sum", "size"]))
    print(b.groupby(["cycle", "type"]).success.agg(["sum", "size"]))
    print(
        "all",
        b.groupby(["style", "world"]).success.all().sum(),
        "unique worlds",
        b.world.nunique(),
    )
    for label, target in [
        ("object_scores", "who"),
        ("color_scores", "slot"),
        ("attention", "slot"),
    ]:
        x = np.array(b[label].tolist())
        if label == "attention":
            x = x.transpose(0, 2, 1, 3)
        for t in (1, 2):
            ok = b[target].values == t
            print(
                label,
                t,
                "vs other",
                (x[ok, 0, :, t] > x[ok, 0, :, 3 - t]).mean(0).round(3),
                "top",
                (x[ok, 0].argmax(-1) == t).mean(0).round(3),
            )
        for sub in [b.slot == 0, b.slot != 0]:
            ok = (sub & (b.who != 0) & (b.who != b.slot)).values
            print(label, "object!=slot", ok.sum(), x[ok, 0, 0].mean(0).round(2))

    z = load("quadrature")
    for key, v in z.groupby(["site", "target"]):
        print(
            *key,
            np.round(
                [
                    v.actual.mean(),
                    (v.local - v.actual).abs().mean(),
                    (v.integral - v.actual).abs().mean(),
                ],
                3,
            ),
        )
    x = load("integrated")
    for site in z.site.unique():
        print(site)
        for method in [
            "natural",
            "j",
            "local_color",
            "integral_color",
            "dev4_color",
            "local_qk",
            "integral_qk",
            "dev4_qk",
            "integral_object",
        ]:
            line = []
            for op in ["project", "remove", "scaled", "matched"]:
                v = x[x["mode"] == site + "_" + method + "_" + op]
                line.extend([round(float(v["shift"].mean()), 2), int(v.hit.sum())])
            print(method, *line)

    s = load("sparse")
    u = s.groupby(["mode", "world"]).correct.agg(["sum", "all"]).groupby("mode").sum()
    print(u.sort_values("sum", ascending=False).head(14))
    print("max random", u.loc[u.index.str.startswith("random")].max())
    print(
        s.groupby("mode")
        .correct.sum()
        .reset_index()
        .assign(group=lambda a: a["mode"].str.split("_").str[0])
        .groupby("group")
        .correct.max()
    )
    o, h, _ = grid("opposition")
    for key in [
        "L20H14",
        "L27H2",
        "L27H7",
        "L30H15",
        "L27H2-L27H7",
        "L20H14-L27H2-L27H7-L30H15",
        "L20H0",
        "L27H0",
        "L30H0",
    ]:
        print(key)
        for op in ["half", "full", "high", "opposite", "random", "clean"]:
            name = op + "_" + key + "_"
            print(
                op,
                int(h[op].sum()),
                int(h[name + "clamp"].sum()),
                ci(o[name + "clamp"] - o[op]),
                "replay",
                round((o[name + "replay"] - o[op]).mean(), 2),
                "zero",
                round((o[name + "zero"] - o[op]).mean(), 2),
            )

    rev, _, _ = grid("reverse")
    names = read("design")["scan"]
    sites = ["L20H14", "L27H2", "L27H7", "L30H15", "L30H21", "L27H0", "L23H0"]

    def scan(label):
        rows = []
        with (p / (label + ".jsonl")).open() as stream:
            for line in stream:
                r = json.loads(line)
                if r["mode"] in [
                    "free",
                    "full",
                    "half",
                    "random",
                    "full_L27H2-L27H7_clamp",
                    "clean_L27H2-L27H7_replay",
                    "L27H2-L27H7",
                    "L27H2-L27H7_replay",
                ]:
                    rows.append(
                        [
                            r["mode"],
                            r["world"],
                            *[
                                r["scan"][names.index(k)][-1 if k == "L30H21" else 0][1]
                                for k in sites
                            ],
                        ]
                    )
        return pd.DataFrame(rows, columns=["mode", "world", *sites])

    for label in ("scan", "reverse_scan"):
        df = scan(label)
        print(df.groupby("mode")[sites].mean().round(3).to_string())
    for k in ["L20H14", "L27H2", "L27H7", "L27H2-L27H7", "L20H14-L27H2-L27H7-L30H15"]:
        print(
            k,
            "natural reverse",
            ci(rev[k] - rev.free),
            "replay",
            ci(rev[k + "_replay"] - rev.free),
        )
    s, h, c = grid("integrated")
    for t in ["q_L19H11", "k_MLP18"]:
        for k in ["color", "qk"]:
            print(
                t,
                k,
                ci(
                    s[t + "_integral_" + k + "_project"]
                    - s[t + "_local_" + k + "_project"]
                ),
            )
    v = load("integrated")
    for lab, g in v[
        v["mode"].str.startswith("q_L19H11_") & v["mode"].str.endswith("_project")
    ].groupby("mode"):
        print(lab, np.array(g.semantic.tolist())[:, 0, 0].mean(0).round(2))
    s, h, c = grid("completion")
    print("joint", ci(s.native_q64_k64), ci(s.natural_natural))
    print("small q", [(k, corners("q4", k)[3]) for k in ["k0", "k4", "k16", "k64"]])

    s, h, c = grid("completion")
    obj = np.array(b.object_scores.tolist())[:, 0].argmax(-1)
    col = np.array(b.color_scores.tolist())[:, 0].argmax(-1)
    att = np.array(b.attention.tolist())[:, :, 0].argmax(-1)
    for label, mask in [
        ("conflict", (b.slot != b.who) & (b.slot != 0) & (b.who != 0)),
        ("retained", (b.slot == 0) & (b.who != 0)),
        ("switched", b.slot != 0),
        ("obj", b.who != 0),
    ]:
        idx = mask.values
        o = obj[idx] == b.who.values[idx, None]
        t = col[idx] == b.slot.values[idx, None]
        a = att[idx] == b.slot.values[idx, None]
        print(
            label,
            idx.sum(),
            o.sum(0),
            t.sum(0),
            (o & t).sum(0),
            a.sum(0),
            b.success[idx].sum(),
        )
        if label == "conflict":
            print(b[idx].assign(joint=(o & t)[:, 0]).groupby("style").joint.sum())
            print("joint on errors", ((o & t)[:, 0] & ~b.success.values[idx]).sum())
        if label == "switched":
            print("color despite failure", t[~b.success.values[idx]].sum(0))
    for name in ["causal", "j", "qk", "circuit"]:
        print(
            name,
            u.loc[
                [
                    f"{name}_{n}_{ab}"
                    for n in [25, 50, 75, 90, 95, 99]
                    for ab in ["zero", "resample"]
                ]
            ].values.tolist(),
        )
    s, h, c = grid("completion")
    print(
        "native matrix",
        [
            [corners("q" + i, "k" + j, "native_")[3] for j in ["0", "4", "16", "64"]]
            for i in ["0", "4", "16", "64"]
        ],
    )
    print("matched max", b.groupby("style").world.unique().to_dict())
    print("total", b.success.sum())

    print("q4_k64 native", corners("q4", "k64", "native_"), ci(s.native_q4_k64))
    print("q4_k64 isolated", corners("q4", "k64"))
    for arm, n, exclude in [
        ("q", 4, [[19, "h", 11]]),
        ("k", 64, [[18, "m", 0], [22, "h", 27], [17, "h", 31], [19, "m", 0]]),
    ]:
        ts = (
            exclude + [t for t in read("frozen")["orders"][arm] if t not in exclude][:n]
        )
        print(
            arm,
            "MLPs",
            sorted(t[0] for t in ts if t[1] == "m"),
            "heads",
            sum(t[1] == "h" for t in ts),
        )
    for label in ["object_scores", "color_scores"]:
        x = np.array(b[label].tolist())[:, 0, 0]
        for key, target in [("who", b.who), ("slot", b.slot)]:
            ok = target != 0
            contrast = (x[:, 1] - x[:, 2]) * np.where(target == 1, 1, -1)
            print(label, key, contrast[ok].mean(), (contrast[ok] > 0).mean())
    for label in ["base", "order", "relation"]:
        print(label, b[b["style"] == label].groupby("world").success.sum().to_dict())
    s, h, c = grid("subsets")
    print(
        "rescue",
        (h["0_restore"] & c["7_restore"]).sum(),
        ci(s["0_restore"] - s["7_restore"]),
    )

    for name in ["object_scores", "color_scores"]:
        x = np.array(b[name].tolist())[:, 0, 0]
        results = []
        for target in (b.who, b.slot):
            ok = target != 0
            sign = (x[:, 1] - x[:, 2]) * np.where(target == 1, 1, -1)
            results.append(pd.Series(sign > 0)[ok].groupby(b.world[ok]).mean())
        print(name, "paired by seed", ci(results[0] - results[1]))
    print("counts", b.groupby("style").success.sum().to_dict())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
