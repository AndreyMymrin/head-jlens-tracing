"""Audit a completed prefix run and summarize paired changes by condition."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def report(root):
    design = json.loads((root / "design.json").read_text())
    counts = json.loads((root / "counts.json").read_text())
    print(design["stats"])
    for stage, n in counts.items():
        if not n:
            print("SKIPPED", stage)
            continue
        d = pd.read_json(root / (stage + ".jsonl"), lines=True)
        if len(d) != n or d.duplicated(["form", "world", "mode"]).any():
            raise ValueError(stage + " invalid rows")
        delayed = stage in ("disclosure", "continuation")
        forms, worlds = design["chosen"]["delayed" if delayed else "standard"]
        if stage in ("routing", "edges"):
            forms = ["base"]
        if set(d.form) != set(forms):
            raise ValueError(stage + " missing forms")
        for form, part in d.groupby("form"):
            sizes = part.groupby("mode").size()
            if set(part.world) != set(worlds) or not sizes.eq(len(worlds)).all():
                raise ValueError(form + " incomplete")
            tie = form in ("same", "tie")
            if not part.hit.isna().eq(tie).all():
                raise ValueError(form + " invalid hit")
            expected = {
                "edges": 46,
                "disclosure": 10,
                "continuation": 16 if tie else 20,
                "invariant": 33 if tie else 36,
            }
            if stage in expected and len(sizes) != expected[stage]:
                raise ValueError(f"{stage} {form} {len(sizes)} modes")
        print(stage, n, "unstable", int((~d.eligible).sum()))
        if "error" in d:
            print("max reconstruction error", d.error.max())
        for key in ["marker", "suffix"] if delayed else ["suffix"]:
            z = np.asarray(d[key].tolist())
            if z.shape != (n, 3, 4) or not np.isfinite(z).all():
                raise ValueError(key + " invalid readouts")
            for j, label in enumerate(design["metrics"]):
                d[key + "_" + label] = z[:, :, j].mean(axis=1)
        cols = ["correct", "hit", "shift"] + [
            k for k in d if k.startswith(("marker_", "suffix_"))
        ]
        ok = d[d.eligible]
        summary = ok.groupby(["form", "mode"])[cols].mean()
        summary["n"] = ok.groupby(["form", "mode"]).size()
        print(summary.round(4).to_string())
        if stage == "disclosure" and {"original", "rotate", "reverse"} <= set(forms):
            v = (
                ok[ok.form.isin(["original", "rotate", "reverse"])]
                .pivot(index=["world", "mode"], columns="form", values="hit")
                .dropna()
            )
            print(
                "All three mappings",
                v.all(axis=1).groupby(level=1).agg(["sum", "count"]),
            )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
