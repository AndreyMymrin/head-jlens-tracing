"""Audit completeness and report country swap rates by pair split."""
import json
from pathlib import Path
import sys
import statistics


def summarize(root):
    design = json.loads((root/"design.json").read_bytes())
    configs = design["configs"]
    rows = [json.loads(line) for line in (root/"trials.jsonl").read_bytes().splitlines()]
    index = {(r["task"],r["source"],r["name"]):r for r in rows}
    if len(index)!=len(rows) or len(index)!=16*len(configs):
        raise ValueError("Missing or repeated source runs")
    summary = {}
    for task in range(2):
        for name in configs:
            split = {"development":[],"cross":[]}
            for i in range(8):
                r = index[task,i,name]
                if r["targets"]!=[j for j in range(8) if i!=j]:
                    raise ValueError("Invalid pair order")
                for j,h,k,n in zip(r["targets"],r["hits"],r["kept"],r["norm"],strict=True):
                    split["development" if i%2==j%2 else "cross"].append((h,k,n))
            def totals(values):
                hits,kept,norms = zip(*values)
                return dict(n=len(hits),hits=sum(hits),kept=sum(kept),mean_norm=statistics.mean(norms))
            entry = {key:totals(val) for key,val in split.items()}
            entry["all"] = totals(split["development"]+split["cross"])
            summary.setdefault(task,{})[name] = entry
    (root/"summary.json").write_text(json.dumps(summary,indent=2))
    print("Condition  direct/56  implicit/56  direct-cross/32  implicit-cross/32")
    for name in configs:
        print(name,*[summary[t][name][k]["hits"] for k in ("all","cross") for t in (0,1)])


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
