"""Aggregate global scan tensors and freeze development rankings."""
import argparse
import json
from pathlib import Path
import torch


def site(p):
    l,k,h = p
    return f"L{l}H{h}" if k=="h" else f"L{l}MLP"


def report(root,atlas_only=False):
    torch.set_num_threads(2)
    read = lambda k:json.loads((root/(k+".json")).read_bytes())
    design,gate = read("design"),read("gate")
    rows = gate["rows"]
    sites = list(map(site,design["sites"]))
    assert len(set(sites))==928
    load = lambda name:torch.load(root/(name+".pt"),weights_only=True,map_location="cpu")
    layers = torch.tensor([l for l,k,h in design["sites"]])
    def leaders(dev,test,mask=None):
        if mask is None:
            mask = torch.ones_like(dev,dtype=torch.bool)
        idx = dev.masked_fill(~mask,-torch.inf).topk(10).indices
        return [[sites[i],round(float(dev[i]),6),round(float(test[i]),6)] for i in idx]
    if (root/"atlas_0_0.pt").exists():
        pooled = {}
        atlas = {}
        for t,task in enumerate(design["tasks"]):
            all_values = []
            errors = []
            for i,r in enumerate(rows):
                v = load(f"atlas_{i}_{t}")
                assert v.shape==(3,r["lengths"][t],5,928) and torch.isfinite(v).all()
                errors.append(float((v[0]-v[1]-v[2]).norm()/v[0].norm()))
                all_values.append(torch.stack([v.mean(1),v[:,-1]],1))
            s = torch.stack(all_values)
            pooled[task] = s
            stats = atlas[task] = dict(max_relative=max(errors),ranks={})
            for a,band in enumerate(design["bands"]):
                for b,pos in enumerate(("mean","last")):
                    for c,label in enumerate(design["atlas"]):
                        z = s[:,a,b,c]
                        stats["ranks"][f"{band}_{pos}_{label}"] = leaders(z[:20].mean(0),z[20:].mean(0))
            print(task,stats["max_relative"],stats["ranks"]["pooled_mean_country"][:3])
        torch.save(pooled,root/"atlas_means.pt")
        (root/"atlas_summary.json").write_text(json.dumps(atlas,allow_nan=False))
    if atlas_only:
        return
    results = {}
    for t,task in enumerate(design["tasks"]):
        scans = [load(f"scan_{i}_{t}") for i in gate["scan"]]
        values = torch.stack([x["delta"] for x in scans])
        top = torch.stack([x["top"] for x in scans])
        labels = torch.tensor([x["answers"] for x in scans])
        assert values.shape==(12,928,4,67) and torch.isfinite(values).all()
        before = []
        for j,k in enumerate(design["readouts"]):
            l = int(k[1:].split("H")[0])
            mask = layers>l
            if mask.any():
                before.append(float(values[:,mask,:,1+j*3:4+j*3].abs().max()))
        out = results[task] = dict(upstream_max=max(before),
            baseline_correct=sum(x["clean_top"]==x["answers"][0] for x in scans),methods={})
        for m,method in enumerate(design["methods"]):
            d = values[:,:,m,0]
            dev,test = d[:4].mean(0),d[4:].mean(0)
            ranked = leaders(dev,test)
            ids = dev.topk(10).indices
            mask = torch.tensor(["MLP" in k for k in sites])
            stats = dict(top=ranked,early=leaders(dev,test,layers<10),heads=leaders(dev,test,~mask),
                         mlps=leaders(dev,test,mask),late=leaders(dev,test,layers>24),
                         donor_hits=int((top[4:,ids,m]==labels[4:,1,None]).sum()),
                         test_top10=float(test[ids].mean()),test_all=float(test.mean()))
            for j,name in enumerate(design["readouts"]):
                if name in ("B24","B30","L20H4","L23H8","L24H30"):
                    z = values[:,:,m,1+j*3+1]
                    l = int(name[1:].split("H")[0])
                    stats[name] = leaders(z[:4].mean(0),z[4:].mean(0),layers<l)
            out["methods"][method] = stats
            print(task,method,ranked[:2],stats["test_top10"])
    (root/"scan_summary.json").write_text(json.dumps(results,allow_nan=False,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--atlas-only",action="store_true")
    args = p.parse_args()
    report(args.root,args.atlas_only)
