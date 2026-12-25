"""Check planned Locker interventions and package the completed run."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path


def report(root):
    def read(key):
        return json.loads((root / (key + ".json")).read_bytes())

    if read("status")["status"] != "locker_study_complete":
        raise ValueError("Incomplete run")
    plan = read("plan")
    stats = read("behavior")["stats"]
    expected = {
        k: Counter()
        for k in (
            "replication",
            "concepts",
            "attention",
            "mediation",
            "development",
            "suppression",
        )
    }
    for j in plan["test"] + plan["geo"]:
        if not stats[j["rel"] + "_test"]["passed"]:
            raise ValueError("Unqualified family")
    for j in plan["dev"]:
        expected["development"][j["source"]] = 20
    for j in plan["test"]:
        src = j["source"]
        expected["replication"][src] = 7
        if j["deep"] or not j["rel"].startswith("size"):
            expected["concepts"][src] = 10
        if j["deep"]:
            if not (root / f"trace_{src}.pt").stat().st_size:
                raise ValueError("Missing trace")
            expected["attention"][src] = 11 + 2 * len(plan["chat"][src])
            if plan["dev"]:
                expected["mediation"][src] = 27
    for j in plan["geo"]:
        expected["suppression"][j["source"]] = 11
    for name, counts in expected.items():
        actual = Counter()
        seen = set()
        with (root / (name + ".jsonl")).open(encoding="utf-8") as file:
            for line in file:
                item = json.loads(line)
                key = (item["source"], item["mode"])
                if key in seen:
                    raise ValueError(f"Duplicate {name} {key}")
                seen.add(key)
                actual[key[0]] += 1
        print(name, sum(actual.values()), "/", sum(counts.values()))
        if counts != actual:
            raise ValueError(f"Invalid {name} counts")
        if not actual:
            print("SKIPPED", name, "check gate and eligible aligned pairs")
    name = root.with_name(root.name + "-results.zip")
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for path in root.iterdir():
            if path.is_file():
                z.write(path, path.name)
    with zipfile.ZipFile(name) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid ZIP")
    print("Report ready", name)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
