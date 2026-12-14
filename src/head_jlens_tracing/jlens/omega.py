"""Paired exact and randomized lag estimates on the same causal graph."""
import argparse
import json
import logging
from pathlib import Path

import torch
from .fit_9b import atomic_json, REVISION
from .merlo.fit import _atomic_save

VOCAB = Path(__file__).with_name("vocabulary_256.json")
BINS = ("diag", "lag1_4", "lag5_16", "lag17plus")


def vocabulary(tok):
    doc = json.loads(VOCAB.read_bytes())
    rows = doc["rows"]
    ids = [r["token"] for r in rows]
    if doc["revision"] != REVISION or len(rows)!=256 or len(set(ids))!=256:
        raise ValueError("Invalid vocabulary")
    for row in rows:
        if tok.encode(" "+row["label"],add_special_tokens=False) != [row["token"]]:
            raise ValueError(f"Tokenizer mismatch for {row['label']}")
    return doc


def masks(n, device, dtype):
    pos = torch.arange(n,device=device)
    lag = pos[None,:]-pos[:,None]
    return torch.stack([lag==0,(lag>0)&(lag<=4),(lag>=5)&(lag<=16),lag>=17]).to(dtype)


def probes(n,seed,dtype):
    if n<32 or n & (n-1):
        raise ValueError("Use a power of two >=32")
    gen = torch.Generator().manual_seed(seed)
    signs = lambda *shape: torch.randint(2,shape,generator=gen).to(dtype)*2-1
    h = torch.ones(1,1,dtype=dtype)
    while len(h)<n:
        h = torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)])
    return {"exact":torch.eye(n,dtype=dtype),"iid":signs(n,n),
            "orthogonal":h[torch.randperm(n,generator=gen)]*signs(n)}


def contract(vjp, signs, omega, exact=False):
    # vjp[r,p,d] sums target gradients with signs[r,q].
    weights = omega @ signs.T
    return torch.einsum("bpr,rpd->bd",weights,vjp)/(omega.shape[1]*(1 if exact else len(signs)))


def compare(ref, value):
    err = (ref-value).norm()
    return dict(relative=float(err/ref.norm().clamp_min(1e-20)),absolute=float(err),
                reference_norm=float(ref.norm()),
                cosine=float(torch.nn.functional.cosine_similarity(ref,value,dim=0)))


def audit(target, sources, start, seed, repeats=1):
    """target contains one projected scalar per valid position."""
    n = len(target)
    if n!=32:
        raise ValueError("Pilot requires 32 valid positions")
    dtype = torch.float64 if target.dtype==torch.float64 else torch.float32
    omega = masks(n,"cpu",dtype)
    def backward(signs):
        grads = torch.autograd.grad(target,list(sources.values()),signs.to(target),retain_graph=True)
        return [g[0,start:start+n].detach().to(device="cpu",dtype=dtype) for g in grads]
    direct = backward(torch.ones(n))
    records, matrices = [], {}
    for trial in range(repeats):
        for method,signs in probes(n,seed+trial,dtype).items():
            if trial and method=="exact":
                continue
            responses = list(zip(*(backward(r) for r in signs)))
            for index,key in enumerate(sources):
                vjp = torch.stack(responses[index])
                if not torch.isfinite(vjp).all():
                    raise FloatingPointError("Invalid gradient")
                if method=="exact":
                    ref = contract(vjp,signs,omega,True)
                    matrices[key,"exact"] = ref
                    records.append(dict(anchor=key,method="pooled",trial=trial,budget=1,
                                        band="sum",**compare(ref.sum(0),direct[index].mean(0))))
                    continue
                for k in (1,4,8,16,n):
                    value = contract(vjp[:k],signs[:k],omega)
                    if not trial:
                        matrices[key,method,k] = value
                    for band,x,y in zip(BINS,matrices[key,"exact"],value):
                        records.append(dict(anchor=key,method=method,trial=trial,budget=k,
                                            band=band,**compare(x,y)))
    return records,matrices


def cpu_pilot(root):
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(7)
    n,d = 32,8
    rand = lambda *size: torch.randn(*size,generator=g,dtype=torch.float64)
    x = rand(1,n,d).requires_grad_()
    w,u = rand(d,d)/d**.5,rand(d)
    def forward(z):
        return (z+torch.tanh(z @ w).cumsum(1)/n**.5)[0] @ u
    records,matrices = audit(forward(x),{"residual":x},0,17,32)
    jac = torch.autograd.functional.jacobian(forward,x)[:,0]
    reference = torch.einsum("bpq,qpd->bd",masks(n,"cpu",x.dtype),jac)/n
    torch.testing.assert_close(matrices["residual","exact"],reference)
    assert max(r["relative"] for r in records if r["method"]=="pooled" or
               (r["method"]=="orthogonal" and r["budget"]==n)) < 1e-10
    return records,matrices


def gpu_pilot(model,prompts,u,root):
    from .universal import capture
    records,matrices = [],{}
    for i,ids in enumerate(prompts):
        data = capture(model,ids[:,:49])
        sources = {f"{k}{l}":v for (k,l),v in data.items() if k in ("A","B") and not (k=="B" and l==31)}
        for label in (4,9,12,18):
            logging.info("Omega text %d direction %d",i+1,label)
            y = data["B",31][0,16:48].float() @ u[label]
            rows,mats = audit(y,sources,16,101+i)
            records.extend(dict(prompt=i,direction=label,**row) for row in rows)
            matrices.update({(i,label,*k):v for k,v in mats.items()})
        del data,sources,y
    return records,matrices


def report(root, records, matrices):
    import statistics
    from collections import defaultdict
    groups = defaultdict(list)
    for r in records:
        groups[r["method"],r["budget"],r["band"]].append(r["relative"])
    summary = [dict(method=m,budget=k,band=b,median_relative=statistics.median(v),
                    max_relative=max(v),count=len(v)) for (m,k,b),v in groups.items()]
    atomic_json(root/"omega.json",records)
    atomic_json(root/"omega_summary.json",summary)
    _atomic_save(matrices,str(root/"omega.pt"))
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    root = p.parse_args().run_dir
    root.mkdir(exist_ok=False,parents=True)
    print(json.dumps(report(root,*cpu_pilot(root)),indent=2))
