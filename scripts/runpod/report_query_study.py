"""Validate counts, coalition masks and files before exporting the archive."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path


def report(root):
    def read(key):
        return json.loads((root / (key + ".json")).read_bytes())

    if read("status")["status"] != "query_study_complete":
        raise RuntimeError("Run incomplete")
    plan = read("plan")
    stats = read("behavior")["stats"]
    expected = {
        k: Counter()
        for k in (
            "dev",
            "replication",
            "concepts",
            "game",
            "summary",
            "upstream",
            "chain",
        )
    }
    for j in plan["dev"]:
        expected["dev"][j["source"]] = 1
    for j in plan["test"]:
        if not stats[j["rel"] + "_test"]["passed"]:
            raise ValueError("Unqualified job")
        src = j["source"]
        expected["replication"][src] = 9
        if j["world"] < 37249 and j["rel"] != "shuffle":
            expected["concepts"][src] = 10
        if j["deep"]:
            expected["game"][src] = 128
            expected["summary"][src] = 2
            if plan["dev"]:
                expected["upstream"][src] = 30
                expected["chain"][src] = 3
                if not (root / f"grad_{src}.pt").stat().st_size:
                    raise ValueError("Missing gradients")
    for k, counts in expected.items():
        seen = set()
        actual = Counter()
        with (root / (k + ".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                v = json.loads(line)
                key = (v["source"], v.get("group"), v.get("mode"))
                if key in seen:
                    raise ValueError(f"Duplicate {k} {key}")
                seen.add(key)
                actual[key[0]] += 1
        if counts != actual:
            raise ValueError(f"Counts for {k}: {counts - actual}, {actual - counts}")
        print(
            k,
            sum(actual.values()),
            "/",
            sum(counts.values()),
            "SKIPPED" if not counts else "",
        )
    name = root.with_name(root.name + "-results.zip")
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in root.iterdir():
            if f.is_file():
                z.write(f, f.name)
    with zipfile.ZipFile(name) as z:
        if z.testzip() is not None:
            raise ValueError("Archive failed CRC")
    print("Report ready", name)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
