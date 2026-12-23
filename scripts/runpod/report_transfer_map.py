"""Validate each planned pair before creating the portable results ZIP."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path


def report(root):
    def read(name):
        return json.loads((root / (name + ".json")).read_bytes())

    if read("status")["status"] != "transfer_map_complete":
        raise RuntimeError("Run incomplete")
    plan = read("plan")
    stats = read("behavior")["stats"]
    expected = {k: Counter() for k in ("curve", "serial", "pruning", "discovery")}
    files = ["commit.txt"]
    for rel, block in plan["plans"].items():
        if not stats[rel + "_test"]["passed"]:
            raise ValueError(f"Unqualified {rel}")
        if rel != "fresh":
            sel = read(rel + "_selection")
            if len(sel["budgets"]) != 108:
                raise ValueError("Missing mask budgets")
        for j in block["test"]:
            pair = j["pair"]
            if rel != "fresh":
                expected["pruning"][pair] = 108
            if rel in ("capital", "continent", "currency", "language"):
                expected["curve"][pair] = len(plan["alphas"]) * 5
                files.append(f"curve_{pair}.pt")
            if rel in ("capital", "continent", "currency", "language", "fresh"):
                expected["serial"][pair] = 36
            if rel in ("capital", "locker"):
                expected["discovery"][pair] = 25 * len(sel["discovery"])
                files.extend([f"tokens_{pair}.pt", rel + "_discovery.pt"])
    for f in files:
        if not (root / f).stat().st_size:
            raise ValueError(f"Empty {f}")
    for k, counts in expected.items():
        seen = set()
        actual = Counter()
        with (root / (k + ".jsonl")).open(encoding="utf-8") as src:
            for line in src:
                row = json.loads(line)
                key = tuple(
                    str(row.get(field))
                    for field in ("pair", "mode", "alpha", "ranking", "k", "sender")
                )
                if key in seen:
                    raise ValueError(f"Duplicate {k} {key}")
                seen.add(key)
                actual[row["pair"]] += 1
        print(k, sum(actual.values()), "/", sum(counts.values()))
        if actual != counts:
            raise ValueError(
                f"Incomplete {k}: {counts - actual}, extra {actual - counts}"
            )
    name = root.with_name(root.name + "-results.zip")
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for path in root.iterdir():
            if path.is_file():
                z.write(path, path.name)
    with zipfile.ZipFile(name) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
    print("Report ready", name)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
