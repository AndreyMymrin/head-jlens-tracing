"""Aggregate by independent world and verify paired coverage before archiving."""

import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def report(root):
    def read(k):
        return json.loads((root / (k + ".json")).read_bytes())

    if read("status")["status"] != "binding_complete":
        raise ValueError("Run incomplete")
    jobs = read("design")["jobs"]
    groups = defaultdict(lambda: defaultdict(list))
    matched = {}

    def add(key, w, values):
        groups[key][w].append(values)

    counts = {}
    for name in ["writers", "routes", "effects", "patch", "lexical", "spelling"]:
        counts[name] = 0
        seen = set()
        with (root / (name + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                counts[name] += 1
                k, w = r["rel"], r["world"]
                seen.add((r["pair"], r["side"]))
                if name == "writers":
                    add(
                        (name, k, r["split"]),
                        w,
                        [r["error"], r["decomposition_error"], r["delta_norm"]],
                    )
                elif name == "routes":
                    add((name, k, r["mode"]), w, np.array(r["qk_delta"])[:, 0])
                elif name == "patch":
                    if r["baseline_correct"] or r["restore"]:
                        add(
                            (name, k, r["mode"], r["restore"]),
                            w,
                            [r["shift"], r["alignment"], r["hit"], r["correct"]],
                        )
                elif name == "lexical":
                    values = np.array(
                        [
                            r["old_rank"] == r["new_rank"] == 1,
                            ((r["old_rank"] == 1) + (r["new_rank"] == 1)) / 2,
                            ((r["old_rank"] <= 5) + (r["new_rank"] <= 5)) / 2,
                            (
                                (r["low"] == r["old"][0].upper())
                                + (r["high"] == r["new"][0].upper())
                            )
                            / 2,
                            r["object_score"],
                            r["initial_score"],
                        ]
                    )
                    site = (r["method"], str(r["site"]))
                    add((name, k, *site), w, values)
                    matched[k, site, w] = values
                elif r["eligible"]:
                    add(
                        (name, k, r["mode"]),
                        w,
                        [
                            r["shift"],
                            r["hit"],
                            r["correct"],
                            r["query_shift"],
                            r["query_hit"],
                        ],
                    )
        if name != "patch":
            ids = (
                jobs["dev"] + jobs["test"]
                if name == "writers"
                else jobs["lex"] + jobs["edits"]
                if name == "lexical"
                else jobs["edits"]
                if name == "spelling"
                else jobs["test"]
            )
            expected = {
                (i // 2, j)
                for i in ids
                for j in (range(1) if name in ("lexical", "spelling") else range(2))
            }
            if name == "lexical" and counts[name] != 8 * len(expected):
                raise ValueError("Expected eight lexical scores per pair")
            if expected != seen:
                raise ValueError("Missing pair in " + name)
    for (k, site, w), v in matched.items():
        for ref in (
            ["F:neutral", "F:match", "F:cross"]
            if k == "F:digits"
            else ["F:collision"]
            if k == "F:collision_digits"
            else []
        ):
            if (ref, site, w) in matched:
                add(("paired", k, ref, *site), w, v - matched[ref, site, w])
    output = []
    for key, worlds in groups.items():
        x = np.stack([np.mean(v, axis=0) for v in worlds.values()])
        idx = np.random.default_rng(92800).integers(len(x), size=(2000, len(x)))
        output.append(
            {
                "key": key,
                "n": len(x),
                "mean": x.mean(0).tolist(),
                "ci": np.quantile(x[idx].mean(1), [0.025, 0.975], axis=0).tolist(),
            }
        )
    (root / "summary.json").write_text(
        json.dumps({"counts": counts, "results": output}, allow_nan=False)
    )
    archive = Path(str(root) + "-results.zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("CRC failure")
    print("Archive verified", counts)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
