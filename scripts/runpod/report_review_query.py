"""Verify the query study without assuming identical clean answers on retries."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def audit(root):
    design = json.loads((root / "design.json").read_text())
    counts = json.loads((root / "counts.json").read_text())
    test = set(design["test"])
    dev = set(design["screen"])
    if test & (dev | set(design["dev"])) or not all(
        s["passed"] for s in design["stats"].values()
    ):
        raise ValueError("Split or gate failure")
    print("Paired gates", design["stats"])
    print("Total rows", sum(counts.values()))
    for stage, size, forms in [
        ("mediation", 66, ["base", "same"]),
        ("semantic", 7, ["base", "same"]),
        ("serial", 24, ["base", "same"]),
        ("qlens", 41, ["base", "same", "paint"]),
        ("global_test", 46, ["original", "rebind"]),
    ]:
        d = pd.read_json(root / (stage + ".jsonl"), lines=True)
        if (
            counts[stage] != len(d)
            or len(d) != len(test) * size * len(forms)
            or set(d.form) != set(forms)
            or set(d.world) != test
            or d.duplicated(["form", "world", "mode"]).any()
            or d["mode"].nunique() != size
        ):
            raise ValueError(stage + " incomplete")
        if stage == "semantic":
            for output in d.groups:
                for values in output.values():
                    if abs(sum(v[1] for v in values.values()) - 1) > 1e-4:
                        raise ValueError("Attention mass")
            print(stage, len(d), "maximum error", d.error.max())
            continue
        if not d.hit.isna().eq(d.form == "same").all():
            raise ValueError("Undefined hit")
        print(stage, len(d), "unstable", int((~d.eligible).sum()))
        z = np.stack(d.suffix)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite contrasts")
        for j, name in enumerate(design["metrics"]):
            d[name] = z[:, :, j].mean(1)
        ok = d[d.eligible]
        table = ok.groupby(["form", "mode"])[
            ["correct", "hit", "shift", *design["metrics"]]
        ].mean()
        table["n"] = ok.groupby(["form", "mode"]).size()
        print(table.round(4).to_string())
    d = pd.read_json(root / "screen.jsonl", lines=True)
    if (
        len(d) != counts["screen"]
        or set(d.world) != dev
        or d.site.nunique() != 928
        or d.duplicated(["role", "region", "site", "world"]).any()
        or len(d) != len(dev) * 928 * 6
    ):
        raise ValueError("Screen incomplete")
    print("Screen verified", len(d))
    print("Frozen candidates", json.loads((root / "frozen.json").read_text()))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
