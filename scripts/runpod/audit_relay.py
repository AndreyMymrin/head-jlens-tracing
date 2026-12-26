"""Paired relay diagnostics. Run with numpy and pandas on an extracted archive."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(p):
    def read(s):
        return json.loads((p / (s + ".json")).read_bytes())

    def load(s):
        return pd.read_json(p / (s + ".jsonl"), lines=True)

    def ci(v):
        x = np.asarray(v, dtype=float)
        return np.round(
            [
                x.mean(),
                *np.quantile(
                    np.random.default_rng(975).choice(x, (10000, len(x))).mean(1),
                    [0.025, 0.975],
                ),
            ],
            4,
        )

    def pivot(stage, col="shift"):
        return load(stage).pivot(index="world", columns="mode", values=col)

    f = pivot("factorial")
    h = pivot("factorial", "hit")
    c = pivot("factorial", "correct")
    for variant in ("natural", "induced", "upstream", "receiver", "semantic"):
        k = 4 if variant == "induced" else 1
        a, b, d, e = [f"{variant}_{i}_{j}" for i, j in [(0, 0), (k, 0), (0, k), (k, k)]]
        ok = h[b] & h[d]
        print(
            variant,
            "both singles",
            ok.sum(),
            "complete",
            sum(ok & c[e] & c[a]),
            "joint",
            ci(f[e] - f[a]),
            "interaction",
            ci(f[e] - f[b] - f[d] + f[a]),
            "abs",
            abs(f[e] - f[a]).mean(),
        )
    print(
        "grid",
        np.array(
            [[f[f"induced_{i}_{j}"].mean() for j in range(5)] for i in range(5)]
        ).round(2),
    )
    for arm in ("0_4", "4_0", "4_4"):
        components = ["H0", "H9", "H6"]

        def contrast(key, arm=arm):
            return f[key + "_" + arm] - f[key + "_0_0"]

        print(
            arm,
            [
                (key, int(h[key + "_" + arm].sum()), ci(contrast(key)))
                for key in components
            ],
        )
        print(
            "triple minus sum",
            ci(contrast("induced") - sum(contrast(key) for key in components)),
        )
    print("max error", load("interaction").error.max())
    for k in ["natural", "induced"]:
        a = load("interaction")
        print(k, np.array(a[a.variant == k].observed.tolist()).mean(0).round(2))
    for key in [
        "mediation",
        "opposition",
        "factorial",
        "groups",
        "directions",
        "neural",
        "natural",
    ]:
        a = load(key)
        print(
            key, len(a), a.eligible.sum(), a.clean_margin.groupby(a.world).std().mean()
        )
    m = pivot("mediation")
    hit = pivot("mediation", "hit")
    corr = pivot("mediation", "correct")
    for name in [
        "boundary_19",
        "boundary_21",
        "boundary_22",
        "boundary_19-20-21-22",
        "suffix_19-20-21-22",
        "boundary_triple",
        "last_triple",
        "suffix_triple",
    ]:
        print(
            name,
            ci(m["query"] - m[name + "_0"]),
            int((hit["query"] & corr[name + "_0"]).sum()),
            "replay",
            ci(m[name + "_1"]),
        )
    n = pivot("neural")
    for name in ["j_16", "qk_16", "j_128", "qk_128"]:
        print(name, ci(n["random_" + name.split("_")[1] + "_0"] - n[name + "_0"]))
    print(
        "overlap",
        [
            len(
                set(read("frozen")["neurons"]["j"][:k])
                & set(read("frozen")["neurons"]["qk"][:k])
            )
            for k in [16, 128]
        ],
    )
    o = pivot("opposition")
    oh = pivot("opposition", "hit")
    for dose in ["d0", "d0.5", "d1", "d1.5"]:
        b = dose + "_free"
        k = dose + "_L20H14_clean"
        print(
            dose,
            ci(o[k] - o[b]),
            "flips",
            sum(~oh[b] & oh[k]),
            sum(oh[b] & ~oh[k]),
            "zero",
            ci(o[dose + "_L20H14_zero"] - o[b]),
            "vs h29",
            ci(o[k] - o[dose + "_L20H29_clean"]),
        )
    print(
        "interaction",
        ci(
            o.d1_L20H14_induced
            - o.d1_L20H14_clean
            - o.d0_L20H14_induced
            + o.d0_L20H14_clean
        ),
    )
    print("replay", ci(o.d0_L20H14_induced - o.d0_free))
    print("natural", ci(pivot("natural").L20H14 - pivot("natural").clean))

    names = read("design")["scan"]

    def scan(k):
        by = {}
        for line in (p / (k + ".jsonl")).open():
            r = json.loads(line)
            z = np.array(r["scan"])
            by.setdefault(r["mode"], []).append(z)
        return {m: np.stack(v) for m, v in by.items()}

    states = scan("recovery_scan")
    for mode in ["query", "clamp", "replay", "query_0.5", "query_1.5"]:
        x = states[mode]
        i = names.index("L20H14")
        print(mode, "OPP", x[:, i, 0].mean(0).round(3), (x[:, i, 0] < 0).sum(0))
        if mode != "query":
            continue
        for c0 in [0, 1]:
            vals = x[:, :, :, c0].mean(0)
            for pos in [0, 4]:
                idx = np.argsort(vals[:, pos])
                idx = idx[
                    (idx > names.index("MLP19")) & (idx < names.index("MLP30") + 1)
                ]
                print(
                    c0,
                    pos,
                    [
                        (names[i], round(float(vals[i, pos]), 3))
                        for i in list(idx[:4]) + list(idx[-3:])
                    ],
                )
    del states
    for k, x in scan("global").items():
        if k not in (
            "k_L19H15",
            "k_L22H15",
            "k_MLP18",
            "k_L22H27",
            "q_L19H11",
            "q_L22H15",
        ):
            continue
        for c0 in [0, 1]:
            vals = x[:, :, :, c0].mean(0)
            idx = np.argsort(np.max(abs(vals), axis=1))
            idx = idx[(idx > names.index("MLP22")) & (idx < names.index("MLP30") + 1)]
            print(
                k,
                c0,
                [
                    (names[i], round(float(vals[i, np.argmax(abs(vals[i]))]), 3))
                    for i in idx[-3:]
                ],
            )
    g = pivot("groups")
    for k, v in read("frozen")["omega"].items():
        print(
            k,
            [round((m["query"] - g[f"{k}_{i}_0"]).mean(), 3) for i in range(6)],
            [round(g[f"{k}_{i}_1"].mean(), 3) for i in range(6)],
        )
    u = pivot("directions")
    for site in ["k_MLP18", "k_L22H27", "q_L19H11", "q_MLP19", "k_L19H15"]:

        def col(label, site=site):
            return u[site + "_" + label]

        print(
            site,
            "color-j",
            ci(col("color_unit") - col("j_unit")),
            "qk-color",
            ci(col("qk_unit") - col("color_unit")),
            "qk loss",
            ci(col("natural_unit") - col("qk_remove")),
        )
    print("J-QK", ci(n.j_128_0 - n.qk_128_0))
    print("stage", read("status"))

    d = load("directions")
    for site in ["k_MLP18", "k_L22H27", "q_L19H11", "q_MLP19", "k_L19H15"]:
        for method in ["natural", "j", "object", "color", "qk", "dev_qk"]:
            v = d[d["mode"] == site + "_" + method + "_unit"]
            print(
                site,
                method,
                np.round(
                    [
                        *np.array(v.semantic.tolist())[:, 0, 0, :].mean(0),
                        np.array(v.delta_qk.tolist())[:, 0, 0].mean(),
                        v["shift"].mean(),
                    ],
                    3,
                ),
            )
    x = load("factorial")
    for k in ["natural", "induced", "upstream"]:
        for name, t in x[x["mode"].str.startswith(k + "_")].groupby("mode"):
            if k == "induced" and name[-3:] not in ("0_0", "4_0", "0_4", "4_4"):
                continue
            print(
                name,
                np.round(np.array(t.semantic.tolist())[:, 0, 0, :].mean(0), 3),
                int(t.correct.sum()),
                int(t.hit.sum()),
            )
    print(
        "Clean clamp QK change vs baseline",
        np.array(
            load("opposition").query("mode=='d1_L20H14_clean'").delta_qk.tolist()
        ).mean(0)[:, 0],
    )
    for x in read("ranking"):
        if (
            x["route"] == "native"
            and x["absolute"]
            and x["feature"] in ("j", "h0", "grad")
        ):
            print(
                x["arm"],
                x["feature"],
                [round(v["effect"]["mean"], 3) for v in x["curve"]],
                [
                    (len(v["pairs"]), round(v.get("paired", {}).get("mean", 0), 3))
                    for v in x["curve"]
                ],
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
