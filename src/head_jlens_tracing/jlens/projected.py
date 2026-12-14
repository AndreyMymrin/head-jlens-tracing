"""Projected convergence and development-only causal readout benchmark."""
from collections import defaultdict
from contextlib import contextmanager
import json
import logging
from statistics import mean

import torch
import torch.nn.functional as F

from .universal import capture, mixer, estimate
from .fit_9b import atomic_json, digest
from .merlo.fit import _atomic_save
from ..experiments.three_hop import dataset, scene, inputs
from ..experiments.pipeline import parse
from ..datasets.boxes import COLORS

BUDGETS = (2,4,8,16,32,64,128,256,512,1000)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit_prefixes(model, prompts, u, batch, root):
    state = root/"running.pt"
    done, halves = load(state) if state.exists() else (0,[{},{}])
    for i in range(done,len(prompts)):
        sample = estimate(model,[prompts[i]],u,batch)
        half = halves[i%2]
        for k,v in sample.items():
            if k not in half:
                half[k] = v
            else:
                half[k].add_(v)
        n = i+1
        logging.info("Projected fit %d/%d",n,len(prompts))
        if n in BUDGETS:
            _atomic_save({k:(halves[0][k]+halves[1][k])/n for k in half},str(root/f"n{n}.pt"))
        if n%10==0 or n in BUDGETS:
            _atomic_save((n,halves),str(state))
    for j,h in enumerate(halves):
        _atomic_save({k:v/(len(prompts)//2) for k,v in h.items()},str(root/f"half{j}.pt"))


def geometry(a,b):
    return [dict(anchor=k,relative=float((v-b[k]).norm()/b[k].norm().clamp_min(1e-12)),
                 cosine=F.cosine_similarity(v,b[k],dim=1).tolist()) for k,v in a.items()]


def agreement(x,y):
    from scipy.stats import spearmanr
    a,b = x.argsort(descending=True),y.argsort(descending=True)
    rho = float(spearmanr(x.tolist(),y.tolist()).statistic)
    return dict(top1=int(a[0]==b[0]),top5=len(set(a[:5].tolist())&set(b[:5].tolist()))/5,
                spearman=rho if abs(rho)<=1 else None)


@torch.no_grad()
def examples(model,s,fs,labels):
    for f in fs:
        for rule in (0,1):
            values = []
            for owner in (0,1):
                ids,pos = inputs(s,f,owner,rule,False)
                data = capture(model,ids)
                values.append({k:v[0,pos].float().clone() for k,v in data.items()})
                del data
            pairs = [(labels.index(f[field][rule if field=="items" else 0]),
                      labels.index(f[field][1-rule if field=="items" else 1]))
                     for field in ("lockers","items")]
            yield values,pairs
        logging.info("Ranking family %s",f["id"])


@torch.no_grad()
def collect(model,s,fs,labels,widths):
    cases = list(examples(model,s,fs,labels))
    layers = []
    for i,block in enumerate(model.layers):
        proj,kind = mixer(block)
        width = widths[kind]
        z = torch.stack([torch.stack([v["z",i] for v in vs]) for vs,_ in cases])
        z = z.reshape(*z.shape[:-1],-1,width)
        writes = torch.einsum("mhk,cophk->cophm",proj.weight.float().reshape(model.d_model,-1,width),z)
        mlp = torch.stack([torch.stack([v["B",i]-v["A",i] for v in vs]) for vs,_ in cases])
        layers.append((kind,writes.cpu(),mlp.cpu(),(z[:,1]-z[:,0]).norm(dim=-1).mean(0).cpu()))
    return layers,torch.tensor([pairs for _,pairs in cases])


def contrasts(values,pairs):
    # Cases x owners x positions x components x labels.
    delta = values[:,1]-values[:,0]
    idx = torch.arange(len(delta))
    return torch.stack([(delta[idx,:,:,p[:,1]]-delta[idx,:,:,p[:,0]]).mean(0)
                        for p in pairs.unbind(1)])


@torch.no_grad()
def scores(cache,matrices,u,mode="linear",eps=None):
    layers,pairs = cache
    result = defaultdict(list)
    for i,(kind,w,m,norm) in enumerate(layers):
        if mode=="norm":
            h = norm.expand(2,-1,-1)
        else:
            x = w.to(u.device)
            if mode=="normalized":
                y = x @ matrices["A",i].to(u.device).T
                v = (y @ u.T)*torch.rsqrt(y.square().mean(-1,keepdim=True)+eps)
            else:
                g = u if mode=="direct" else matrices["A",i].to(u.device)
                v = x @ g.T
            h = contrasts(v.cpu(),pairs)
        result[kind].append(h)
        result["heads"].append(h)
        if mode=="linear":
            g = matrices["B",i].to(u.device) if i<len(layers)-1 else u
            result["mlp"].append(contrasts((m.to(u.device) @ g.T).cpu().unsqueeze(-2),pairs))
    return {k:torch.cat(v,-1) for k,v in result.items()}


def stability(a,b):
    return [dict(group=k,concept=c,position=p,**agreement(x[i,j],b[k][i,j]))
            for k,x in a.items() for i,c in enumerate(("locker","item"))
            for j,p in enumerate(("subject","boundary"))]


def convergence(model,s,root,prompts,u,meta,widths,batch):
    fit_prefixes(model,prompts,u,batch,root)
    cache = collect(model,s,dataset()["development"][2:10],meta["labels"],widths)
    final = load(root/"n1000.pt")
    ref = scores(cache,final,u)
    previous = None
    for n in BUDGETS:
        current = load(root/f"n{n}.pt")
        ranks = scores(cache,current,u)
        row = dict(n=n,vs_final=geometry(current,final),ranking=stability(ranks,ref),
                   scores={k:x.tolist() for k,x in ranks.items()})
        if previous is not None:
            row.update(vs_previous=geometry(current,previous),ranking_previous=stability(ranks,prev_scores))
        atomic_json(root/f"stability_{n}.json",row)
        previous,prev_scores = current,ranks
        logging.info("Stability n=%d",n)
    a,b = [load(root/f"half{i}.pt") for i in range(2)]
    atomic_json(root/"split_half.json",dict(geometry=geometry(a,b),
                ranking=stability(scores(cache,a,u),scores(cache,b,u))))
    atomic_json(root/"artifacts.json",{p.name:digest(p) for p in root.glob("*.pt")})


@contextmanager
def edit(proj,pos,sl,donor):
    def hook(_,args):
        if args[0].shape[1]<=pos:
            return
        x = args[0].clone()
        x[:,pos,sl] = donor
        return (x,*args[1:])
    handle = proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()

def select(methods,sites,k):
    selected = {}
    for method,values in methods.items():
        order = values.flatten().argsort(descending=True).tolist()
        unique = []
        for idx in order:
            layer,head = sites[idx%len(sites)]
            if layer<=27 and (layer,head) not in [x[:2] for x in unique]:
                unique.append((layer,head,idx//len(sites)))
            if len(unique)==k:
                break
        selected[method] = unique
    return selected


def check_run(path,protocol,stage,n):
    other = json.loads((path/"protocol.json").read_bytes())
    if json.loads((path/"status.json").read_bytes())["status"]!=stage+"_complete":
        raise ValueError(f"Incomplete input {path}")
    if any(other[k]!=protocol[k] for k in ("revision","widths","corpus_sha256")):
        raise ValueError("Artifact protocol mismatch")
    if other["tokens"][other["preflight_count"]:]!=protocol["tokens"][protocol["preflight_count"]:][:n]:
        raise ValueError("Fit token IDs differ")


@torch.no_grad()
def causal(model,s,args,u,meta,widths,protocol):
    from ..experiments.replication import forms
    root = args.run_dir
    check_run(args.full_run,protocol,"comparison",2)
    check_run(args.vjp_run,protocol,"convergence",1000)
    hashes = json.loads((args.vjp_run/"artifacts.json").read_bytes())
    if hashes["n1000.pt"]!=digest(args.vjp_run/"n1000.pt"):
        raise ValueError("Projected artifact checksum mismatch")
    for folder in (args.full_run,args.vjp_run):
        if json.loads((folder/"concepts.json").read_bytes())!=meta or not torch.equal(load(folder/"directions.pt"),u.cpu()):
            raise ValueError("Different concept directions")
    full = load(args.full_run/"full.pt")
    linear = {k:(u @ v.to(u.device)).cpu() for k,v in full.items()}
    long = load(args.vjp_run/"n1000.pt")
    fs = dataset()["development"]
    cache = collect(model,s,fs[2:10],meta["labels"],widths)
    methods = {}
    for name,lens,mode in [("linear2",linear,"linear"),("normalized2",full,"normalized"),
                           ("vjp1000",long,"linear"),("direct",None,"direct"),("norm",None,"norm")]:
        methods[name] = scores(cache,lens,u,mode,s.model.model.norm.eps)["heads"][0]
    sites = [(i,h) for i,block in enumerate(model.layers) for h in range(
        mixer(block)[0].in_features//widths[mixer(block)[1]])]
    methods["random"] = torch.rand(len(sites),generator=torch.Generator().manual_seed(73)).repeat(2,1)
    methods["random"][1] = torch.rand(len(sites),generator=torch.Generator().manual_seed(74))
    selected = select(methods,sites,args.top_k)
    atomic_json(root/"selection.json",dict(selected=selected,sites=sites,
                scores={k:v.tolist() for k,v in methods.items()},selection=[f["id"] for f in fs[2:10]],
                evaluation=[f["id"] for f in fs[10:10+args.families]]))
    del cache,full,linear
    candidates = sorted(set(x for group in selected.values() for x in group))
    labels = meta["labels"]
    probe = long["B",28].to(u.device)
    items = root/"items"
    items.mkdir(exist_ok=True)
    records = []
    for j,f in enumerate(fs[10:10+args.families]):
        for rule in (0,1):
            path = items/f"{j}-{rule}.json"
            if not path.exists():
                prompts = [inputs(s,f,o,rule,False) for o in (0,1)]
                colors = [scene(f,o,rule,False)[1] for o in (0,1)]
                def measure(owner):
                    ids,pos = prompts[owner]
                    data = capture(model,ids)
                    logits = s.model.lm_head(s.model.model.norm(data["B",31][0,-1])).float()
                    margin = [float(logits[forms(s,ids,c)].logsumexp(0)) for c in colors]
                    readout = data["B",28][0,pos].float() @ probe.T
                    def diff(field,swap):
                        a,b = [labels.index(f[field][o^swap]) for o in (0,1)]
                        return (readout[:,b]-readout[:,a]).tolist()
                    answer = s.answer(ids)
                    return dict(raw=answer,color=margin[1]-margin[0],
                                locker=diff("lockers",0),item=diff("items",rule)),data
                clean,donors = [],[]
                for o in (0,1):
                    result,data = measure(o)
                    clean.append(result)
                    donors.append({i:data["z",i][0,prompts[o][1]].clone() for i in range(28)})
                    del data
                rows = []
                for o in (0,1):
                    sign = 1-2*o
                    for i,h,p in candidates:
                        proj,kind = mixer(model.layers[i])
                        width = widths[kind]
                        sl = slice(h*width,(h+1)*width)
                        with edit(proj,prompts[o][1][p],sl,donors[1-o][i][p,sl]):
                            changed,_ = measure(o)
                        rows.append(dict(family=f["id"],owner=o,rule=rule,site=[i,h,p],
                            clean=clean[o],donor=clean[1-o],patched=changed,expected=colors[o],
                            alternative=colors[1-o],pair_correct=all(parse(r["raw"],COLORS)==c
                                for r,c in zip(clean,colors)),
                            switched=parse(clean[o]["raw"],COLORS)==colors[o] and
                                     parse(changed["raw"],COLORS)==colors[1-o],
                            color_delta=sign*(changed["color"]-clean[o]["color"]),
                            **{field+"_"+pos:sign*(changed[field][q]-clean[o][field][q])
                               for field in ("locker","item") for q,pos in enumerate(("subject","boundary"))}))
                atomic_json(path,rows)
            records.extend(json.loads(path.read_bytes()))
            logging.info("Causal family %d/%d rule %d",j+1,args.families,rule)
    summary = []
    for method,group in selected.items():
        for rank,site in enumerate(group,1):
            for subset in ("all","correct_pairs"):
                rows = [r for r in records if tuple(r["site"])==site and
                        (subset=="all" or r["pair_correct"])]
                metrics = ("color_delta","switched","locker_subject","locker_boundary","item_subject","item_boundary")
                summary.append(dict(method=method,rank=rank,site=site,subset=subset,n=len(rows),
                    **{k:mean(r[k] for r in rows) if rows else None for k in metrics}))
    atomic_json(root/"summary.json",summary)
    # Pool equally across ranks within each family, then across families.
    aggregate = []
    for method,group in selected.items():
        for subset in ("all","correct_pairs"):
            grouped = defaultdict(list)
            for r in records:
                if tuple(r["site"]) in group and (subset=="all" or r["pair_correct"]):
                    grouped[r["family"]].append(r)
            family_means = {f:{k:mean(r[k] for r in rows) for k in metrics}
                            for f,rows in grouped.items()}
            aggregate.append(dict(method=method,subset=subset,families=len(grouped),
                family_means=family_means,means={k:mean(v[k] for v in family_means.values())
                for k in metrics} if grouped else {}))
    atomic_json(root/"by_method.json",aggregate)
