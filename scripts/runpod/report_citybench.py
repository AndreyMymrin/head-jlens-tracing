"""Score citybench or rerank the original scan, without a GPU."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from retrospective import brs, metrics, standard


def compare(sites,predictors,targets):
    out = {}
    for family in ("h","m"):
        idx = np.array([k==family for l,k,h in sites])
        layers = np.array([l for l,k,h in sites])[idx]
        names = np.array([f"L{l}H{h}" if k=="h" else f"L{l}MLP" for l,k,h in sites])[idx]
        for key,p in predictors.items():
            raw = p[...,idx]
            raw = brs(raw) if raw.ndim==2 else raw
            for scale in (["raw","layer"] if family=="h" else ["raw"]):
                x = raw.astype(float).copy()
                if scale=="layer":
                    for l in range(32):
                        x[layers==l] = standard(x[layers==l])
                for target,y in targets.items():
                    effect = y[:,idx].mean(0)
                    assert np.isfinite(x).all() and np.isfinite(effect).all()
                    score = metrics(x,effect,round(len(x)*.1))
                    out["/".join([family,key,scale,target])] = dict(
                        **{k:float(v) for k,v in score.items()},top=names[np.argsort(-x)[:5]].tolist())
    return out


def report(root):
    torch.set_num_threads(1)
    read = lambda k:json.loads((root/(k+".json")).read_bytes())
    load = lambda k:torch.load(root/(k+".pt"),weights_only=True,map_location="cpu")
    d,g = read("design"),read("gate")
    out = {}
    if "scan" in g:
        ids = g["scan"]
        atlas = load("atlas_means")
        p = {key:np.abs(atlas["implicit"][ids[:4],b,0,1].numpy().astype(float)).mean(0)
             for b,key in enumerate(d["bands"])}
        dev = np.array([[load(f"scan_{i}_{t}")["delta"][:,2,0].numpy() for t in range(3)]
                        for i in ids[:4]])
        targets = dict(patch=np.abs([load(f"scan_{i}_2")["delta"][:,2,0].numpy() for i in ids[4:]]))
    else:
        rows = g["rows"]
        dev_ids,test = [[int(i) for i in g["selected"] if rows[int(i)]["split"]==part]
                        for part in ("dev","test")]
        controls = [i for i in test if g["selected"][str(i)][1] is not None]
        out.update(dev=dev_ids,test=test,controls=controls)
        features = {i:load(f"features_{i}") for i in range(len(rows)) if i%3!=2}
        f = np.mean([features[i][1].numpy() for i in dev_ids],0)
        p = dict(zip(d["predictors"],f,strict=True))
        dev = np.array([[load(f"patch_{i}_{t}")[:,0,0].numpy() for t in range(3)] for i in dev_ids])
        patch = {i:load(f"patch_{i}_2").numpy()[:,:,0] for i in test}
        targets = dict(patch=np.abs([patch[i][:,0] for i in test]))
        if controls:
            targets["same"] = np.abs([patch[i][:,1] for i in controls])
            targets["specificity"] = np.maximum(0,np.array([np.abs(patch[i][:,0])
                                                    for i in controls])-targets["same"])
        out["residual"] = {}
        for part in ("dev","test"):
            for mode in ("mean","last"):
                ranks = []
                for i,(scores,_) in features.items():
                    if rows[i]["split"]!=part:
                        continue
                    a = scores.mean(2) if mode=="mean" else scores[:,:,-1]
                    c = rows[i]["country"]
                    ranks.append(1+(a>a[:,:,c,None]).sum(-1).numpy())
                r = np.stack(ranks)
                for j,name in enumerate(d["lenses"]):
                    out["residual"][f"{part}/{mode}/{name}"] = dict(
                        n=len(r),mrr=(1/r[:,j]).mean(0).tolist(),
                        recall10=(r[:,j]<=10).mean(0).tolist())
    p["BRS"] = np.abs(dev).mean(0)
    p["direct"] = p["BRS"][2]
    out["metrics"] = compare(d["sites"],p,targets)
    (root/"city_report.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    for k,v in out["metrics"].items():
        if k.endswith("/patch"):
            print(k,round(v["rho"],3),round(v["lift"],2),v["top"][0])


if __name__=="__main__":
    report(Path(sys.argv[1]))
