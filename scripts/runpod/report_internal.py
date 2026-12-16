"""Paired source-level diagnostics for internal recovery."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from statistics import mean
from report_compensation import interval


def report(root):
    design = json.loads((root/"design.json").read_bytes())
    gate = json.loads((root/"gate.json").read_bytes())
    table = defaultdict(dict)
    for line in (root/"trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["split"]=="test":
            key = r["source"],r["target"]
            assert key not in table[r["name"]]
            table[r["name"]][key] = r
    sources = [int(i) for i,r in gate["rows"].items() if r["split"]=="test" and r["ok"]]
    pairs = list(table["clean"])
    assert set(table)==set(design["configs"])
    assert all(set(v)==set(pairs) for v in table.values())
    assert all(sum(a==i for a,b in pairs)==2 for i in sources)
    def per(fn):
        return [mean(fn(p) for p in pairs if p[0]==i) for i in sources]
    out = dict(n=len(sources),pairs=len(pairs),stats={},effects={},checks={})
    for k,data in table.items():
        out["stats"][k] = dict(kept=sum(v["kept"] for v in data.values()),
            flips=sum(v["flip"] for v in data.values()),margin=mean(v["margin"] for v in data.values()),
            trajectory={name:[mean(v["trajectory"][j][f] for v in data.values()) for j in range(11)]
                        for f,name in enumerate(design["fields"])})
    for mode in ("zero","swap"):
        base = table[mode]
        def contrast(k,metric):
            def value(r):
                if metric=="margin":
                    return r["margin"]
                return -r["trajectory"][-1][design["fields"].index(metric)]
            return per(lambda p:value(table[k][p])-value(base[p]))
        for k in table:
            if k.startswith(mode+"_"):
                out["effects"][k] = {m:interval(contrast(k,m)) for m in ("margin","orth","country","capital")}
        for m in ("margin","orth","country","capital"):
            diff = contrast(mode+"_heads",m)
            ctrls = [contrast(mode+"_control"+str(j),m) for j in range(3)]
            out["effects"].setdefault(mode+"_vs_controls",{})[m] = interval(
                [a-mean(b) for a,*b in zip(diff,*ctrls)])
        out["checks"][mode] = max(abs(a-b) for k in ("restore14","delete14") for p in pairs
            for x,y in zip(base[p]["trajectory"],table[mode+"_"+k][p]["trajectory"]) for a,b in zip(x,y))
    obs = [json.loads(x) for x in (root/"components.jsonl").read_text().splitlines()]
    test = [r for r in obs if r["split"]=="test"]
    assert len(test)==len(sources)
    out["candidates"] = {}
    for mode,choice in design["selected"].items():
        by_source = [{tuple(p):v for p,v in r["values"][mode]} for r in test]
        out["candidates"][mode] = {str(tuple(p)):[mean(x) for x in zip(*(d[tuple(p)] for d in by_source))]
            for p in choice["heads"]+choice["mlps"]+sum(choice["controls"],[])}
    (root/"summary.json").write_text(json.dumps(out,allow_nan=False,indent=2))
    print("Sources, pairs, pre-L31 discrepancies",len(sources),len(pairs),out["checks"])
    for k,v in out["stats"].items():
        print(k,v["kept"],v["flips"],round(v["margin"],3))


if __name__=="__main__":
    report(Path(sys.argv[1]))
