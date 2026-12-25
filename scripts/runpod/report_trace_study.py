"""Check completeness and export a compact report plus a separate all-site archive."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import torch


def report(root):
    def read(k):
        return json.loads((root / (k + ".json")).read_bytes())

    if read("status")["status"] != "trace_study_complete":
        raise ValueError("Incomplete run")
    plan = read("plan")
    stats = read("behavior")["stats"]
    ranks = read("selection")["ranks"]
    want = {
        k: Counter()
        for k in (
            "development",
            "transfer",
            "upstream",
            "benchmark",
            "subspace",
            "remap",
            "circuit",
        )
    }
    remap = {
        (j["world"], j["side"]): j["source"] for j in plan["test"] if j["rel"] == "R"
    }
    for j in plan["dev"]:
        if j["rel"] == "D":
            want["development"][j["source"]] = 1
    for j in plan["test"]:
        if not stats[j["rel"] + "_test"]["passed"]:
            raise ValueError("Failed gate")
        i = j["source"]
        want["transfer"][i] = 2
        if j["deep"] and j["rel"] != "R":
            want["upstream"][i] = 56 if j["rel"] == "D" else 8
        if j["deep"] and j["rel"] == "C":
            want["benchmark"][i] = 1
        if j["deep"] and j["rel"] == "D":
            want["benchmark"][i] = 1
            want["subspace"][i] = 80
            want["circuit"][i] = 47 + 5 * len(ranks)
            other = remap.get((j["world"], j["side"]))
            if other is not None:
                want["remap"][other] = 5
    for k, counts in want.items():
        seen = set()
        actual = Counter()
        with (root / (k + ".jsonl")).open(encoding="utf8") as f:
            for line in f:
                v = json.loads(line)
                key = v["source"], v.get("mode")
                if key in seen:
                    raise ValueError((k, key))
                seen.add(key)
                actual[key[0]] += 1
                if k == "benchmark" and len(v["attenuation"]) != len(plan["sites"]):
                    raise ValueError("Site mismatch")
        if actual != counts:
            raise ValueError((k, actual - counts, counts - actual))
        print(k, len(seen) if seen else "SKIPPED")
    ids = []
    for path in sorted(root.glob("maps_*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=True)
        for i, x in chunk.items():
            if (
                x.shape != (2, len(plan["sites"]), 3, 4, 3)
                or not torch.isfinite(x).all()
            ):
                raise ValueError("Invalid maps")
            ids.append(i)
    if sorted(ids) != sorted(want["transfer"]):
        raise ValueError("Missing maps")
    for suffix, full in [("-results", True), ("-compact", False)]:
        target = root.with_name(root.name + suffix + ".zip")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for file in sorted(root.iterdir()):
                if file.is_file() and (full or file.suffix != ".pt"):
                    z.write(file, file.name)
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError("Bad CRC")
        print("Report ready", target)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
