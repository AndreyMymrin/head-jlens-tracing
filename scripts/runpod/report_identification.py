"""Summarize eligible trials with world-cluster resampling and archive compact outputs."""

import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def report(root):
    if (
        json.loads((root / "status.json").read_bytes())["status"]
        != "identification_complete"
    ):
        raise ValueError("Incomplete")

    def read(name):
        with (root / (name + ".jsonl")).open() as f:
            for line in f:
                yield json.loads(line)

    groups = defaultdict(lambda: defaultdict(list))

    def add(key, r, *values):
        groups[key][r["world"]].append(values)

    for r in read("identity"):
        a, b = r["old_rank"], r["new_rank"]
        if a and b:
            add(
                (
                    "identity",
                    r["style"],
                    r["label"],
                    r["method"],
                    r["normalized"],
                    r["panel"],
                ),
                r,
                (int(a == 1) + int(b == 1)) / 2,
                (int(a <= 5) + int(b <= 5)) / 2,
                (1 / a + 1 / b) / 2,
                int(a == b == 1),
            )
    matched = {}
    for r in read("structure"):
        key = (r["style"], r["label"], r["method"], r["normalized"])
        value = r["response"]["GFE".index(r["label"])]
        add(("structure", *key, r["control"]), r, int(r["pred"] == r["label"]), value)
        k = (*key, r["world"])
        if not r["control"]:
            matched[k] = value
        elif k in matched:
            add(("relevance", *key), r, matched[k] - value)
    for r in read("mechanism"):
        if r["eligible"]:
            mode = r["mode"]
            if mode.startswith("token_"):
                continue
            add(
                ("mechanism", mode, r["restore"]),
                r,
                r["shift"],
                r["query_shift"] - r["shift"],
                int(r["hit"]),
                int(r["returned"]),
            )
            if r["switched"]:
                add(
                    ("conditional", mode, r["restore"]),
                    r,
                    int(r["hit"]),
                    int(r["returned"]),
                )
    results = []
    for key, worlds in groups.items():
        values = np.array([np.mean(v, axis=0) for v in worlds.values()])
        n = len(values)
        idx = np.random.default_rng(86300).integers(n, size=(1000, n))
        results.append(
            {
                "key": key,
                "n": n,
                "mean": values.mean(0).tolist(),
                "ci": np.quantile(values[idx].mean(1), [0.025, 0.975], axis=0).tolist(),
            }
        )
    (root / "summary.json").write_text(json.dumps(results, allow_nan=False))
    with zipfile.ZipFile(
        str(root) + "-results.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix != ".pt":
                z.write(p, p.name)
    print("Summary groups", len(results))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
