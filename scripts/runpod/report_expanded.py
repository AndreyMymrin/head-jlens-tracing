"""Paired source-level report for the expanded factual experiment."""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def interval(values):
    rng = random.Random(417)
    samples = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(3000))
    return dict(n=len(values),avg=mean(values),low=samples[75],high=samples[2924],
                positive=sum(v>0 for v in values))


def report(root):
    gate = json.loads((root/"gate.json").read_bytes())
    groups = defaultdict(dict)
    for line in (root/"trials.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["stage"]!="evaluation":
            continue
        key = (t["source"],t["target"])
        assert key not in groups[t["task"]].setdefault(t["name"],{})
        groups[t["task"]][t["name"]][key] = t
    assert set(groups)=={k for k,g in gate["gates"].items() if g["eligible"]}
    out = {}
    for key,table in groups.items():
        pairs = table["clean"]
        assert all(set(values)==set(pairs) for values in table.values())
        sources = sorted({a for a,b in pairs})
        stats = out[key] = dict(pairs=len(pairs),sources=len(sources),generated={})
        for name,rows in table.items():
            kept = [all(r["kept"] for (a,b),r in rows.items() if a==i) for i in sources]
            stats["generated"][name] = dict(kept=sum(kept),hits=sum(r["flip"] for r in rows.values()))
        print(key,len(sources),len(pairs),{k:stats["generated"][k]["hits"] for k in ("top","four","res")})
        if key!="city_test":
            continue
        def compare(a,b):
            return interval([mean(table[a][p]["margin"]-table[b][p]["margin"]
                                  for p in pairs if p[0]==i) for i in sources])
        stats["effects"] = {name:compare(name,"clean") for name in table}
        stats["removed"] = {k:compare("A",k) for k in table if k.startswith("restore")}
        stats["compensation"] = {k:compare(k,k.split("_")[0]) for k in table if "_" in k and k.startswith("zero")}
        stats["null_max"] = max(abs(table["pathnull"][p]["margin"]-v["margin"]) for p,v in pairs.items())
    (root/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    report(Path(sys.argv[1]))
