"""CPU-only retrospective benchmark on the global scan archive."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

LENSES = ("pooled","same","future")
METHODS = ("zero","mean","patch","semantic")
TASKS = ("lookup","explicit","implicit")


def standard(x):
    std = x.std(-1,keepdims=True)
    return (x-x.mean(-1,keepdims=True))/np.where(std>0,std,1)


def brs(x):
    z = standard(x)
    return z[...,0,:]+z[...,2,:]-z[...,1,:]


def ranked(x):
    return standard(rankdata(x,axis=-1))


def top(x,k):
    # Fractional membership for ties at either cutoff.
    cut = np.partition(x,-k,axis=-1)[...,-k,None]
    above = x>cut
    equal = x==cut
    return above+equal*((k-above.sum(-1,keepdims=True))/equal.sum(-1,keepdims=True))


def metrics(x,y,k):
    w = top(x,k)
    return dict(rho=(ranked(x)*ranked(y)).mean(-1),
                overlap=(w*top(y,k)).sum(-1)/k,
                selected=(w*y).sum(-1)/k,
                lift=(w*y).sum(-1)/k/y.mean(-1))


def predictors(a,z,t):
    # a: source x lens x position reduction x label x site
    # z: source x task x intervention x site
    out = {k:np.abs(a[:,i,0,1]).mean(0) for i,k in enumerate(LENSES)}
    for m,key in enumerate(METHODS[:3]):
        effects = np.abs(z[:,:,m]).mean(0)
        out["brs_"+key] = brs(effects)
        out["direct_"+key] = effects[t]
    for i,k in enumerate(LENSES):
        out[k+"_signed"] = a[:,i,0,1].mean(0)
        out[k+"_last"] = np.abs(a[:,i,1,1]).mean(0)
        out[k+"_city"] = np.abs(a[:,i,0,0]).mean(0)
        out[k+"_capital"] = np.abs(a[:,i,0,2]).mean(0)
    return out


def bootstrap(a,z,k,count,seed):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(0,count,100):
        size = min(count-len(draws)*100,100)
        dev = rng.integers(0,4,(size,4))
        test = rng.integers(4,12,(size,8))
        lens = np.abs(a[:4,:,0,1])[dev].mean(1)
        patch = np.abs(z[:4,:,2])[dev].mean(1)
        zero = np.abs(z[:4,:,0])[dev].mean(1)
        y = np.abs(z[4:,2,2])[test-4].mean(1)
        pred = np.concatenate((lens,brs(patch)[:,None],brs(zero)[:,None],patch[:,2:3]),1)
        draws.append(np.stack(list(metrics(pred,y[:,None],k).values()),2))
    arr = np.concatenate(draws)
    names = [*LENSES,"brs_patch","brs_zero","direct_patch"]
    def ci(x):
        return {key:np.quantile(x[:,j],[.025,.975]).tolist()
                for j,key in enumerate(("rho","overlap","selected","lift"))}
    return {name:dict(interval=ci(arr[:,j]),vs_pooled=ci(arr[:,j]-arr[:,0]),
                      vs_direct=ci(arr[:,j]-arr[:,-1])) for j,name in enumerate(names)}


def run(root,out,count=2000):
    torch.set_num_threads(1)
    read = lambda k:json.loads((root/(k+".json")).read_bytes())
    load = lambda k:torch.load(root/(k+".pt"),weights_only=True,map_location="cpu")
    d,g = read("design"),read("gate")
    assert tuple(d["tasks"])==TASKS and tuple(d["methods"])==METHODS
    assert tuple(d["bands"])==LENSES and d["atlas"][1]=="country"
    ids = g["scan"]
    assert [g["rows"][i]["split"] for i in ids]==["dev"]*4+["test"]*8
    for i in ids:
        j = g["pairs"][str(i)]
        assert g["rows"][j]["split"]==g["rows"][i]["split"]
    z = np.stack([np.stack([load(f"scan_{i}_{t}")["delta"][:,:,0].numpy()
                            for t in range(3)]) for i in ids]).transpose(0,1,3,2).astype(float)
    atlas = load("atlas_means")
    assert z.shape==(12,3,4,928) and np.isfinite(z).all()
    sites = np.array([f"L{l}H{h}" if k=="h" else f"L{l}MLP" for l,k,h in d["sites"]])
    layers = np.array([l for l,k,h in d["sites"]])
    results,detail,intervals,robust = [],[],{},{}
    for kind in ("h","m"):
        mask = np.array([k==kind for l,k,h in d["sites"]])
        layer = layers[mask]
        n = len(layer)
        assert n==(896 if kind=="h" else 32)
        k = round(.1*n)
        arr = z[...,mask]
        for t,task in enumerate(TASKS):
            a = atlas[task][ids].numpy().astype(float)[...,mask]
            assert np.isfinite(a).all()
            scores = predictors(a[:4],arr[:4],t)
            if task=="implicit":
                intervals[kind] = bootstrap(a,arr,k,count,1612)
                robust[kind] = {}
                for name in intervals[kind]:
                    vals = []
                    for j in range(12):
                        dev = [i for i in range(4) if i!=j]
                        test = [i for i in range(4,12) if i!=j]
                        pred = predictors(a[dev],arr[dev],t)[name]
                        truth = np.abs(arr[test,t,2]).mean(0)
                        vals.append(float(metrics(pred,truth,k)["rho"]))
                    robust[kind][name] = dict(leave_one_out=vals)
                    if kind=="h":
                        for sub in ("delta","attention"):
                            keep = (layer%4==3)==(sub=="attention")
                            truth = np.abs(arr[4:,t,2]).mean(0)
                            robust[kind][name][sub] = float(metrics(scores[name][keep],truth[keep],round(.1*keep.sum()))["rho"])
            for m,method in enumerate(METHODS):
                y = np.abs(arr[4:,t,m]).mean(0)
                for name,x in scores.items():
                    v = metrics(x,y,k)
                    within = None
                    if kind=="h":
                        within = float(np.mean([(ranked(x[layer==l])*ranked(y[layer==l])).mean()
                                                for l in range(32)]))
                    rec = dict(kind=kind,task=task,target=method,score=name,n=n,k=k,
                        **{key:float(value) for key,value in v.items()},within_layer=within,
                        average=float(y.mean()),oracle=float((top(y,k)*y).sum()/k))
                    for f in (.05,.2):
                        rec[f"lift{int(100*f)}"] = float(metrics(x,y,round(n*f))["lift"])
                    results.append(rec)
                if method=="patch":
                    for j,site in enumerate(sites[mask]):
                        detail.append(dict(task=task,site=site,kind=kind,effect=y[j],
                                           **{key:x[j] for key,x in scores.items()}))
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [("metrics",results),("scores",detail)]:
        with (out/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    (out/"sensitivity.json").write_text(json.dumps(robust,allow_nan=False,indent=2))
    (out/"intervals.json").write_text(json.dumps(intervals,allow_nan=False,indent=2))
    for r in results:
        if r["target"]=="patch" and r["task"]=="implicit" and r["score"] in intervals[r["kind"]]:
            print(r["kind"],r["score"],*[round(r[k],4) for k in ("rho","overlap","lift","selected")])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    run(args.root,args.out or args.root/"retrospective")
