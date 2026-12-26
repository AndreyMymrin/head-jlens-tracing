"""Post hoc binding diagnostics. Run with the extracted archive directory and pandas/numpy."""

import json
import pathlib
import sys

import numpy as np
import pandas as pd


def audit(p):
    def read(name):
        return json.loads((p / (name + ".json")).read_bytes())

    def load(name):
        return pd.read_json(p / (name + ".jsonl"), lines=True)

    def ci(t):
        v = t.groupby(level=0).mean().values
        return np.round(
            [
                v.mean(),
                *np.quantile(
                    np.random.default_rng(529).choice(v, size=(10000, len(v))).mean(1),
                    [0.025, 0.975],
                ),
            ],
            4,
        )

    w = load("writers")
    for k, d in w[w.split == "test"].groupby("rel"):
        names = d.names.iloc[0]
        j = np.array(d.j.tolist()).mean(0)
        q = np.array(d.all_heads.tolist()).mean(0)
        t = np.array([[v[1:] for v in y] for y in d.layers])
        l = np.array([v[0] for v in d.layers.iloc[0]])
        scores = (
            (t[:, :, :, 0] - t[:, :, :, 1]) * (1 - 2 * d.side.values[:, None, None]) / 2
            if k == "source"
            else t[:, :, :, 0]
        )
        print(k, len(j), "layer after mixer/MLP", np.c_[l, scores.mean(0)].round(3))
        f = pd.DataFrame(np.c_[j, q], index=names, columns=["j", "h0", "h9", "h6"])
        print(f.corr("spearman").round(2))
        print(
            f.loc[
                list(
                    dict.fromkeys(
                        read("selection")[k]["j"]
                        + read("selection")[k]["qk"]
                        + list(f.nlargest(4, "j").index)
                        + list(f.nlargest(4, "h0").index)
                    )
                )
            ].round(4)
        )
        print(
            "ranks",
            f.rank(ascending=False)
            .loc[read("selection")[k]["j"] + read("selection")[k]["qk"]]
            .astype(int),
        )
    r = load("routes")
    for k, t in r.groupby("mode"):
        if k.split("_", 1)[1] in (
            "full",
            "qk",
            "j",
            "remainder",
            "direct",
            "object",
            "rescaled",
            "indirect",
            "qk_matched",
            "MLP19",
            "layer19",
            "layer22",
            "qk_removed",
        ):
            a = np.array(t.qk_delta.tolist()).mean(0)
            print(k, "boundary/last", a[:, [0, -1]].T.round(3).tolist())
    e = load("effects")
    pats = load("patch")
    for kind, pre in [("source", "key"), ("D:neutral", "query")]:
        a = e[e.eligible & (e.rel == kind)].pivot(
            index=["world", "side"], columns="mode", values="shift"
        )
        b = pats[(pats.rel == kind) & ~pats.restore & pats.baseline_correct].pivot(
            index=["world", "side"], columns="mode", values="shift"
        )
        x = a.rename(columns=lambda c, prefix=pre: c.removeprefix(prefix + "_"))
        for name, v in {
            "full": x.full,
            "object": x.object,
            "rescaled": x.rescaled,
            "rem-full": x.remainder - x.full,
            "qk": x.qk,
            "qk_removed": x.qk_removed,
            "qk-j": x.qk - x.j,
            "group interaction": x.full - x.qk - x.qk_removed,
            "heads": x.full - x.H0 - x.H9 - x.H6,
            "patch qk-j": b.qk - b.j,
            "patch qk": b.qk,
            "patch j": b.j,
            **(
                {
                    "direct interaction": x.full - x.direct - x.indirect,
                    "mlp interaction": x.qk_matched - x.direct - x.MLP19,
                    "qk minus direct patch": b.qk - b.direct,
                    "native-full": x.native - x.full,
                }
                if pre == "query"
                else {
                    "value": x.value_full,
                    "kv-key": x.kv_full - x.full,
                    "patch - isolated": b.qk - x.qk,
                }
            ),
        }.items():
            print(pre, name, v.count(), ci(v.dropna()))
        for k in ["full", "object", "rescaled", "qk", "j", "qk_removed"]:
            t = r[r["mode"] == pre + "_" + k]
            print(
                k,
                round(np.mean(t.norm), 4),
                round(
                    np.median(
                        t.norm.to_numpy()
                        / r[r["mode"] == pre + "_full"].norm.to_numpy()
                    )
                    ** 2,
                    6,
                ),
            )
        d = w[(w.split == "test") & (w.rel == kind)]
        names = d.names.iloc[0]
        for h in (
            ["MLP18", "L19H15", "L22H27"]
            if pre == "key"
            else ["L19H11", "L20H14", "MLP19", "L22H15"]
        ):
            idx = names.index(h)
            for c in ("j", "qk"):
                t = pd.Series([v[idx] for v in d[c]], index=d.world)
                print(h, c, ci(t), sum(t > 0), len(t))
    print("eligible", e[~e.eligible].groupby(["world", "side"]).size())
    lex = load("lexical")
    for method in ("pooled", "direct"):
        z = lex[
            (lex.method == method) & (lex.site == "mean") & lex.rel.str.startswith("F:")
        ]
        for k, d in z.groupby("rel"):
            print(
                method,
                k,
                len(d),
                sum(d.low == d.old.str[0].str.upper())
                + sum(d.high == d.new.str[0].str.upper()),
                sum(d.low == d.old),
                sum(d.high == d.new),
            )
    print(pd.DataFrame(read("geometry")).T)
    print(
        {
            k: np.mean([t[k] for t in read("geometry").values()], 0)
            for k in read("geometry")["key"]
        }
    )
    for k, d in w[w.split == "test"].groupby("rel"):
        subj = d.names.iloc[0]
        h = subj.index("L20H14")
        print(
            k,
            "L20H14 qk",
            np.array(d.all_heads.tolist())[:, h].mean(0),
            (np.array(d.all_heads.tolist())[:, h] < 0).sum(0),
        )
        if k == "source":
            for i in [5, 6, 9, 18, 19, 22]:
                y = pd.Series(
                    [
                        (a[i][2][0] - a[i][2][1]) * (1 - 2 * b) / 2
                        for a, b in zip(d.layers, d.side)
                    ],
                    index=d.world,
                )
                print(i, ci(y), sum(y > 0))
        else:
            cols = [
                "query_full",
                "query_direct",
                "query_indirect",
                "query_layer19",
                "query_layer20",
                "query_layer21",
                "query_layer22",
                "query_qk",
                "query_L20H14",
                "query_MLP19",
            ]
            z = r[r["mode"].isin(cols)]
            for label, t in z.groupby("mode"):
                print(label, np.round(np.array(t.qk_delta.tolist()).mean(0)[0], 3))
            for mode in ["query_full", "query_qk"]:
                t = z[z["mode"] == mode]
                before = np.array(t.clean_qk.tolist())
                after = before + np.array(t.qk_delta.tolist())
                print(
                    mode,
                    "pref donor before/after",
                    (before > 0).sum(0)[:, [0, -1]],
                    (after > 0).sum(0)[:, [0, -1]],
                )
    for key in ["D:neutral", "source"]:
        z = pats[(pats.rel == key) & ~pats.restore]
        print(key, z.groupby("mode").agg({"hit": "sum", "baseline_correct": "sum"}))
        a = z.pivot(index=["world", "side"], columns="mode", values="raw")
        if "direct" in a:
            print("identical", (a["direct"] == a.j).sum(), (a["direct"] == a.qk).sum())
    sp = load("spelling")
    print(sp.groupby(["rel", "mode"]).hit.sum().unstack())
    print(
        e[
            e["mode"].isin(
                [
                    "query_full",
                    "query_j",
                    "query_qk",
                    "query_direct",
                    "query_qk_matched",
                    "query_indirect",
                    "query_remainder",
                    "query_MLP19",
                    "native",
                ]
            )
            & e.eligible
        ]
        .groupby("mode")
        .hit.sum()
    )

    for label, d in r.groupby("mode"):
        if label in (
            "key_full",
            "key_qk",
            "key_j",
            "query_full",
            "query_j",
            "query_qk",
        ):
            post = np.array(d.clean_qk.tolist()) + np.array(d.qk_delta.tolist())
            print(
                label, "donor preference boundary/final", (post > 0).sum(0)[:, [0, -1]]
            )
    print(
        pats[(~pats.restore) & pats.baseline_correct]
        .groupby(["rel", "mode"])
        .hit.agg(["sum", "size"])
    )
    print(e[e.eligible].groupby("mode").hit.agg(["sum", "size"]).to_string())


if __name__ == "__main__":
    audit(pathlib.Path(sys.argv[1]))
