"""Aggregate generated answers, paired margins, Shapley values and receiver scores."""
import json
import sys
from pathlib import Path
from statistics import mean
from itertools import permutations
import torch


def shapley(f):
    phi = dict.fromkeys("ABCD",0.)
    for order in permutations("ABCD"):
        group = ""
        for h in order:
            new = "".join(sorted(group+h))
            phi[h] += (f[new]-f[group])/24
            group = new
    return phi


def report(root):
    design = json.loads((root/"design.json").read_bytes())
    gate = json.loads((root/"gate.json").read_bytes())
    data = {}
    for line in (root/"trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows = data.setdefault(r["task"],{}).setdefault(r["name"],{})
        for k,j in enumerate(r["js"]):
            pair = r["i"],j
            assert pair not in rows
            rows[pair] = tuple(r[t][k] for t in ("hits","kept","margin"))
    assert set(data)=={k for k,g in gate.items() if g["eligible"]}
    result = {}
    for task,groups in data.items():
        core = task in ("implicit","explicit")
        if core:
            assert set(groups)==set(design["configs"])
        pairs = list(map(tuple,gate[task]["passed"]))
        assert all(set(rows)==set(pairs) for rows in groups.values())
        stats = {}
        for name,rows in groups.items():
            hits,kept,m = zip(*(rows[p] for p in pairs))
            stats[name] = dict(hits=sum(hits),kept=sum(kept),margin=mean(m),
                intact_sources=sum(all(row[1] for (a,b),row in rows.items() if a==i)
                    for i in {p[0] for p in pairs}))
        out = result[task] = dict(n=len(pairs),conditions=stats)
        if not core:
            continue
        masks = ["".join(h for j,h in enumerate("ABCD") if i>>j&1) for i in range(16)]
        vals = {k:stats[k or "clean"]["margin"] for k in masks}
        out["shapley"] = shapley(vals)
        out["interaction"] = {k:vals[k]-vals[""]-sum(vals[h]-vals[""] for h in k)
                              for k in masks if len(k)>=2}
        out["pruning"] = {}
        for scope in ("global","band"):
            table = out["pruning"][scope] = {}
            for pct in (1,5,10,20,30,50,75,90,100):
                cfg = design["configs"][f"{scope}_plain_0_{pct}"]
                table[pct] = dict(disabled=len(cfg["zero"]))
                for mode,metric in (("plain","intact_sources"),("swap","hits")):
                    table[pct][mode] = [stats[k][metric] for k in stats if k.startswith(
                        f"{scope}_{mode}_") and k.endswith(f"_{pct}")]
        v = torch.stack([torch.load(root/f"{task}_{i}.pt",weights_only=True) for i in range(8)])
        delta = v-v[:,:1]
        scores = delta.mean((0,2))
        out["responses"] = {}
        for j,k in enumerate(design["trace_names"]):
            out["responses"][k] = {axis+"_"+pos:dict(zip(design["columns"],scores[j,a,b].tolist()))
                for a,axis in enumerate(design["axes"]) for b,pos in enumerate(design["positions"])}
        out["checks"] = dict(restore_max=float(delta[:,design["trace_names"].index("A_restoreBC"),
            :,:,:, [design["columns"].index(h) for h in ("L23H8","L23H9")]].abs().max()),
            before_A_max=float(delta[:,1,:,:,:,:design["columns"].index("L20MLP")][:,:,:,:,1:].abs().max()))
    (root/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for k,out in result.items():
        print(k,out["n"],{n:out["conditions"][n]["hits"] for n in ("ABCD","top16","residual")})


if __name__=="__main__":
    report(Path(sys.argv[1]))
