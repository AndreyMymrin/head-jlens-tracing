"""Validate the flow journals and create one portable, checked archive."""

import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def report(root):
    def read(key):
        return json.loads((root / (key + ".json")).read_bytes())

    if read("status")["status"] != "flow_complete":
        raise ValueError("Incomplete model run")
    design = read("design")
    jobs = design["jobs"]
    rows = read("behavior")["rows"]
    families = read("families")
    held = read("frozen")["sparse"]
    expected = {
        "routing": 42,
        "completion": 67,
        "subsets": 56,
        "binding": 18,
        "quadrature": 15,
        "integrated": 240,
        "ablation": 896,
        "sparse": 340,
        "opposition": 168,
        "reverse": 28,
        "scan": 42,
        "reverse_scan": 28,
    }
    result = {}
    for key, count in expected.items():
        ids = jobs["test"]
        if key in ("quadrature", "integrated"):
            ids = ids[:12]
        if key == "sparse":
            ids = held
        if key == "ablation":
            ids = jobs["dev"][:4]
        panel = {(rows[i]["world"], None) for i in ids}
        if key == "binding":
            panel = {(w, k) for k, v in families.items() for w in v["selected"]}
        seen = set()
        coverage = Counter()
        means = defaultdict(Counter)
        with (root / (key + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                world = (r["world"], r.get("style"))
                mode = r.get("mode") or (r["site"] + "_" + r["target"])
                uid = (world, mode, r.get("corner"))
                if uid in seen:
                    raise ValueError(f"Duplicate {key} {uid}")
                seen.add(uid)
                coverage[world] += 1
                name = (r.get("style") or "") + mode + "_" + str(r.get("corner", ""))
                totals = means[name]
                totals["n"] += 1
                for field in [
                    "success",
                    "hit",
                    "correct",
                    "shift",
                    "margin",
                    "actual",
                    "local",
                    "integral",
                ]:
                    if r.get(field) is not None:
                        totals[field] += r[field]
        if coverage != Counter({w: count for w in panel}):
            raise ValueError(f"Coverage mismatch {key}: {coverage}")
        result[key] = {
            k: {j: v if j == "n" else v / t["n"] for j, v in t.items()}
            for k, t in means.items()
        }
        print(key, len(seen))
    (root / "summary.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    target = Path(str(root) + "-results.zip")
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(root))
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:
            raise ValueError("Archive failed CRC")
    print("Archive verified", target)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
