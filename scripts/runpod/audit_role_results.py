"""Paired offline checks for section 43. Bootstrap whole worlds with fixed fits."""

import json
import sys
from pathlib import Path

import numpy as np


def load(root, name):
    with (root / (name + ".jsonl")).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def ci(values):
    rng = np.random.default_rng(42)
    x = np.asarray(values)
    return np.round(
        [x.mean(), *np.quantile(rng.choice(x, (5000, len(x))).mean(1), [0.025, 0.975])],
        4,
    )


def centroid(train, y, test):
    mu = np.array([train[y == j].mean(0) for j in range(3)])
    return (((test[:, None] - mu) / train.std(0).clip(1e-6)) ** 2).sum(-1).argmin(1)


def panel(f, stage):
    rows = sorted(
        (r for r in f if r["stage"] == stage),
        key=lambda r: (r["world"], r["side"], "GFE".index(r["rel"])),
    )
    keys = [(r["world"], r["side"], r["rel"]) for r in rows]
    assert keys == [
        (w, s, k) for w in sorted({r[0] for r in keys}) for s in range(2) for k in "GFE"
    ]
    return np.array([r["features"] for r in rows]), np.tile(
        np.arange(3), len(rows) // 3
    )


def role_checks(root):
    f = load(root, "features")
    a, y = panel(f, "dev_roles")
    b, t = panel(f, "roles")
    for pos in (0, 1):
        x = a[:, pos, [0, 9, 6]]
        z = b[:, pos, [0, 9, 6]]
        pooled = centroid(
            x[:, :, :3].reshape(len(y), 9), y, z[:, :, :3].reshape(len(t), 9)
        )
        combined = centroid(
            x[:, :, 9:].reshape(len(y), 9), y, z[:, :, 9:].reshape(len(t), 9)
        )
        single = centroid(x[:, 0, :3], y, z[:, 0, :3])
        raw = z[:, :, :3].mean(1).argmax(1)
        scaled = (z[:, :, :3] / x[:, :, :3].std(0).clip(1e-6)).mean(1).argmax(1)
        print(
            "Position",
            pos,
            "mean signed G/F/E",
            z[:, :, :3].mean(1).reshape(-1, 3, 3).mean(0),
        )
        both = z[:, :, :3].reshape(-1, 2, 3, 3, 3)
        print("Reverse-direction max difference", abs(both[:, 0] - both[:, 1]).max())
        for label, pred in zip(
            ("pooled", "combined", "H0", "raw", "scaled"),
            (pooled, combined, single, raw, scaled),
        ):
            delta = (pooled == t).astype(float) - (pred == t)
            print(
                label,
                np.bincount(t * 3 + pred, minlength=9).reshape(3, 3),
                "paired gain of pooled",
                ci(delta.reshape(-1, 6).mean(1)),
            )


def effects(root, name):
    rows = {}
    for r in load(root, name):
        if r["clean_ok"]:
            rows.setdefault(r["mode"], {})[r["world"], r["side"]] = r
    keys = sorted(set.intersection(*(set(rr) for rr in rows.values())))
    assert len(keys) == 64 and len({w for w, _ in keys}) == 32

    def field(mode, k="shift"):
        return np.array([rows[mode][i][k] for i in keys])

    def paired(x):
        return ci(x.reshape(-1, 2).mean(1))

    if name == "boundary":
        for mode in rows:
            print(mode, paired(field(mode)), field(mode, "probes").mean(0)[:, 0])
        gap = field("l27_frozen_replay") - field("l23_frozen_replay")
        print(
            "increment",
            paired(gap),
            "interaction",
            paired(gap - field("l27_only_replay") + field("clean")),
        )
    elif name == "replicate":
        print(
            "H0/H9 attenuation interaction",
            paired(
                field("l23_1_reset")
                + field("l23_2_reset")
                - field("l23_3_reset")
                - field("query")
            ),
        )
    else:
        for mode in rows:
            if mode.startswith("replay/"):
                print(
                    mode,
                    field(mode, "donor_hit").sum(),
                    field(mode, "triple").mean(0)[:, 1:],
                )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    role_checks(path)
    for table in ("boundary", "replicate", "spaces"):
        effects(path, table)
