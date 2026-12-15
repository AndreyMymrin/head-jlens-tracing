"""Paired source-level compensation summaries."""
import json
from pathlib import Path
import random
from statistics import mean
import sys


def interval(x):
    rng = random.Random(12)
    values = sorted(sum(rng.choices(x,k=len(x)))/len(x) for _ in range(4000))
    return dict(mean=mean(x),lo=values[100],hi=values[3899],positive=sum(a>0 for a in x))


def report(root):
    design = json.loads((root/"design.json").read_bytes())
    gate = json.loads((root/"gate.json").read_bytes())
    data = {}
    for line in (root/"trials.jsonl").read_text().splitlines():
        row = json.loads(line)
        g = data.setdefault(row["dose"],{}).setdefault(row["source"],{})
        assert row["name"] not in g
        g[row["name"]] = row
    assert set(data)==set(design["doses"])
    expected = {int(i) for i,r in gate["rows"].items() if r["ok"] and r["split"]=="test"}
    result = {}
    for dose,records in sorted(data.items()):
        assert set(records)==expected
        cases = list(records.values())
        cfg = design["configs"]
        assert all(set(r)==set(cfg) for r in cases)
        stats = {k:dict(correct=sum(r[k]["correct"] for r in cases),
                        margin=mean(r[k]["margin"] for r in cases),
                        shift=mean(r[k]["local"] for r in cases)) for k in cfg}
        gaps = {}
        for k in ("E","F","G","EF","EG","FG","EFG"):
            def controls(r):
                return mean(r[f"{k}_{j}"]["local"] for j in range(5))
            gaps[k] = dict(effect=interval([r[k]["local"] for r in cases]),
                           control=mean(controls(r) for r in cases),
                           gap=interval([r[k]["local"]-controls(r) for r in cases]),
                           control_accuracy=mean(stats[f"{k}_{j}"]["correct"] for j in range(5)))
        sites = cases[0]["base"]["response"]
        response = {p:dict(zip(design["fields"],map(mean,zip(*(r["base"]["response"][p] for r in cases)))))
                    for p in sites}
        checks = {k:max(abs(r[k]["local"]) for r in cases) for k in cfg if k.endswith("earlier")}
        if dose==0:
            checks["zero_dose"] = max(abs(v["local"]) for r in cases for v in r.values())
        result[dose] = dict(n=len(cases),stats=stats,groups=gaps,response=response,checks=checks)
        print(dose,len(cases),stats["base"]["correct"],stats["EFG"]["correct"],checks)
    (root/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    report(Path(sys.argv[1]))
