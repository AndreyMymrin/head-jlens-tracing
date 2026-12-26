"""Validate coverage, summarize intervention effects and compare held-out ranks."""

import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def summary(x):
    a = np.array(x, dtype=float)
    idx = np.random.default_rng(97400).integers(len(a), size=(2000, len(a)))
    return {
        "n": len(a),
        "mean": a.mean(0).tolist(),
        "ci": np.quantile(a[idx].mean(1), [0.025, 0.975], axis=0).tolist(),
    }


def benchmark(design, screen, truth):
    rows = []
    for arm, names in design["arms"].items():
        pref = arm + "_"
        dev = np.stack(
            [r["values"] for r in screen if r["arm"] == arm and r["split"] == "dev"]
        )
        worlds = sorted(truth)
        norms = dev[:, :, 2].mean(0)
        for route in ("native", "path"):
            effects = np.array(
                [[truth[w][pref + route + "_" + n] for n in names] for w in worlds]
            )
            for absolute in (False, True):
                target = abs(effects) if absolute else effects
                ranks = rankdata(target, axis=1)
                features = (abs(dev) if absolute else dev).mean(0)
                for j, key in enumerate(design["features"]):
                    score = features[:, j]
                    order = np.argsort(-score, kind="stable")
                    denom = ranks.std(1) * rankdata(score).std()
                    rho = (
                        (ranks - ranks.mean(1, keepdims=True))
                        * (rankdata(score) - rankdata(score).mean())
                    ).mean(1) / np.maximum(denom, 1e-10)
                    curve = []
                    for fraction in (0.01, 0.05, 0.10, 0.25):
                        count = int(np.ceil(len(names) * fraction))
                        top = order[:count]
                        used = set(top.tolist())
                        pairs = []
                        for i in top:
                            # Only heads admit same-layer, same-type matching.
                            if "H" not in names[i]:
                                continue
                            candidates = [
                                k
                                for k, n in enumerate(names)
                                if k not in used
                                and n.split("H")[0] == names[i].split("H")[0]
                            ]
                            if not candidates:
                                continue
                            match = min(
                                candidates, key=lambda k: abs(norms[i] - norms[k])
                            )
                            used.add(match)
                            pairs.append((int(i), match))
                        item = {
                            "fraction": fraction,
                            "selected": top.tolist(),
                            "effect": summary(target[:, top].mean(1)),
                            "pairs": pairs,
                        }
                        if pairs:
                            a, b = np.array(pairs).T
                            item["paired"] = summary(
                                (target[:, a] - target[:, b]).mean(1)
                            )
                        curve.append(item)
                    rows.append(
                        {
                            "arm": arm,
                            "route": route,
                            "absolute": absolute,
                            "feature": key,
                            "rho": summary(rho),
                            "curve": curve,
                        }
                    )
    return rows


def report(root):
    def read(k):
        return json.loads((root / (k + ".json")).read_bytes())

    if read("status")["status"] != "relay_complete":
        raise ValueError("Run incomplete")
    design = read("design")
    rows = read("behavior")["rows"]
    dev, test = [[rows[i]["world"] for i in design["jobs"][s]] for s in ["dev", "test"]]
    expected = {
        "screen": 2,
        "importance": 1590,
        "groups": 40,
        "geometry": 50,
        "directions": 250,
        "factorial": 61,
        "interaction": 6,
        "omega": 116,
        "neural": 12,
        "neurons": 6,
        "mediation": 91,
        "opposition": 40,
        "natural": 7,
        "recovery_scan": 6,
        "global": 15,
    }
    groups = defaultdict(list)
    truth = defaultdict(dict)
    screen = []
    counts = {}
    for key, number in expected.items():
        worlds = (
            dev + test
            if key == "screen"
            else test[:8]
            if key in ("importance", "global")
            else test[:12]
            if key in ("geometry", "directions")
            else test
        )
        seen = Counter()
        with (root / (key + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                w = r["world"]
                seen[w] += 1
                if key == "screen":
                    screen.append(r)
                elif key == "importance":
                    truth[w][r["mode"]] = r["shift"]
                elif r.get("eligible"):
                    groups[key, r["mode"]].append(
                        [r["shift"], r["hit"], r["correct"], r["delta_qk"][0][0]]
                    )
        if seen != Counter({w: number for w in worlds}):
            raise ValueError(f"{key} expected {number} per world, saw {seen}")
        counts[key] = sum(seen.values())
    stats = [
        dict(stage=k, mode=mode, **summary(vals)) for (k, mode), vals in groups.items()
    ]
    (root / "summary.json").write_text(
        json.dumps({"counts": counts, "stats": stats}, allow_nan=False)
    )
    (root / "ranking.json").write_text(
        json.dumps(benchmark(design, screen, truth), allow_nan=False)
    )
    path = Path(str(root) + "-results.zip")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise ValueError("Bad CRC")
    print("Archive verified", counts)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
