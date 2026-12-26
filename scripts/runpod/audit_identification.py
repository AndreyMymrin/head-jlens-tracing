"""Post hoc audit of the identification run. Requires pandas, torch and both .pt files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(p):
    def read(k):
        return json.loads((p / (k + ".json")).read_bytes())

    def load(k):
        return pd.read_json(p / (k + ".jsonl"), lines=True)

    def ci(x):
        x = x.groupby(level=0).mean().to_numpy()
        z = np.random.default_rng(223).choice(x, size=(10000, len(x))).mean(1)
        return np.round([x.mean(), *np.quantile(z, [0.025, 0.975])], 4)

    rows = read("behavior")["rows"]
    i = load("identity")
    x = i[(i.panel == "expanded") & ~i.normalized].copy()
    x["top1"] = ((x.old_rank == 1).astype(float) + (x.new_rank == 1).astype(float)) / 2
    x["joint"] = (x.old_rank == 1) & (x.new_rank == 1)
    for k, d in x.groupby("label"):
        z = d[d.method == "pooled"]
        print(
            k,
            "old/new",
            sum(z.old_rank == 1),
            sum(z.new_rank == 1),
            "joint",
            sum(z.joint),
        )
        print(
            "initial errors",
            sum(
                pred == t[0].upper() and pred != t
                for pred, t in zip([*z.low, *z.high], [*z.old, *z.new])
            ),
        )
        for name in ("top1", "joint"):
            t = d.pivot(index=["world", "style"], columns="method", values=name).astype(
                float
            )
            print(
                k,
                name,
                "pooled",
                ci(t.pooled),
                "vs direct",
                ci(t.pooled - t.direct),
                "vs residual",
                ci(t.pooled - t.residual),
            )
        if k == "G":
            print(
                "G predictions same answer",
                sum(w == rows[2 * j]["answer"] for w, j in zip(z.low, z.pair)),
                sum(w == rows[2 * j]["answer"] for w, j in zip(z.high, z.pair)),
            )
    s = load("structure")
    s = s[(s.method == "pooled") & s.normalized].copy()
    s["score"] = [v["GFE".index(k)] for v, k in zip(s.response, s.label)]
    print(
        "role", ci((s[~s.control].set_index("world").eval("pred==label")).astype(float))
    )
    for k, d in s.groupby("label"):
        t = d.pivot(index=["world", "style"], columns="control", values="score")
        print(
            "relevant - control", k, ci(t[False] - t[True]), (t[False] > t[True]).sum()
        )
    m = load("mechanism")
    assert len(m) == 4224 and m.eligible.all()
    for flag in (False, True):
        t = m[m.restore == flag].pivot(
            index=["world", "side"], columns="mode", values="shift"
        )
        print(
            "restore",
            flag,
            "pattern-native",
            ci(t.pattern - t.native),
            "colors-native",
            ci(t.source_colors - t.native),
        )
        print(
            "joint minus sum",
            ci(
                t.native - t.H0 - t.H9 - t.H6
                if not flag
                else t.H0
                + t.H9
                + t.H6
                - t.native
                - 2
                * m[(m.restore == flag) & (m["mode"] == "native")]
                .set_index(["world", "side"])
                .query_shift
            ),
        )
    a = load("attention")
    changes = []
    for r in a.to_dict("records"):
        src, dst = [rows[2 * r["pair"] + j] for j in [r["side"], 1 - r["side"]]]
        import re

        colors = re.findall(r"The \w+ is (\w+)\.", src["question"])
        idx = r["groups"]["colors"]
        assert len(colors) == len(idx) == 3
        ptn = np.asarray(r["patterns"])[..., idx]
        vals = ptn[..., [colors.index(v["answer"]) for v in (src, dst)]]
        changes.append(vals)
    w = np.array(changes)
    print("mass [condition,head,destination,source/donor]", w.mean(0).round(4))
    print("donor increase", (w[:, 1, :, :, 1] > w[:, 0, :, :, 1]).sum(0))
    print("source decrease", (w[:, 1, :, :, 0] < w[:, 0, :, :, 0]).sum(0))
    import torch

    bank, res = torch.load(p / "maps.pt", map_location="cpu", weights_only=True)
    data = torch.load(p / "responses.pt", map_location="cpu", weights_only=True)
    plan = read("plan")
    ids = {j: i for i, j in enumerate(plan["pairs"])}
    words = plan["words"]
    print(
        "maps",
        bank.shape,
        res.shape,
        "panels same",
        set(plan["panels"]["original256"]) == set(plan["panels"]["union"]),
    )
    for k, subset in zip("GFE", [slice(0, 6), slice(6, 14), slice(14, 20)]):
        z = x[(x.method == "pooled") & (x.label == k)]
        v = data["responses"][[ids[j] for j in z.pair], 0].numpy()
        scores = v.mean(1)
        old = np.array([words.index(w) for w in z.old])
        new = np.array([words.index(w) for w in z.new])
        r = np.arange(len(z))
        assert np.all((scores <= scores[r, old, None]).sum(1) == z.old_rank)
        assert np.all((scores >= scores[r, new, None]).sum(1) == z.new_rank)
        print(
            k,
            "known category joint",
            (
                (scores[:, subset].min(1) == scores[r, old])
                & (scores[:, subset].max(1) == scores[r, new])
            ).sum(),
            "contrast positive",
            (scores[r, new] > scores[r, old]).sum(),
        )
        print(
            "joint by head",
            ((v.argmin(2) == old[:, None]) & (v.argmax(2) == new[:, None])).sum(0),
        )
        print(
            "individual hits low/high",
            (v.argmin(2) == old[:, None]).sum(0),
            (v.argmax(2) == new[:, None]).sum(0),
        )
        print(
            "mean old new answer",
            scores[r, old].mean(),
            scores[r, new].mean(),
            scores[r, [words.index(rows[2 * j]["answer"]) for j in z.pair]].mean(),
        )
    print("pooled vs same maps", (bank[0] * bank[1]).sum(-1).mean(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
