"""Cooperation, isolated residual routes and country-driven receiver discovery."""
from collections import defaultdict
from contextlib import ExitStack
import json
import logging
import random

import torch
import torch.nn.functional as F

from .crossed import journal
from .crossed_patch import align, axes_for, endpoints, forward, labels, margin, project, sequence
from .crossed_response import changes, contrast, GROUPS, pooled_response
from .fit_9b import atomic_json, digest
from .global_scan import components, mixer
from .serial import A, B, C, last


def interaction(m):
    return m[1:-2:2] - m[:-2:2] - (m[-1]-m[-2])


def select_sites(scores, sites, seed=2212):
    # Both signs, with a same-kind control from the nearest available layer.
    rng = random.Random(seed)
    chosen = {}
    for method, values in scores.items():
        rank = sorted(values, key=values.get)
        if not rank:
            raise ValueError(method)
        for t in rank[:5]+rank[-5:]:
            chosen.setdefault(t, []).append(method)
    controls = {}
    for t in list(chosen):
        pool = [s for s in sites if s not in chosen and s[1] == t[1]]
        if pool:
            dist = min(abs(s[0]-t[0]) for s in pool)
            controls[t] = rng.choice([s for s in pool if abs(s[0]-t[0]) == dist])
    return [dict(site=t, methods=methods, control=controls.get(t)) for t,methods in chosen.items()]


def union(panel):
    return sorted({t for r in panel for t in (r["site"],r["control"]) if t is not None})


def replace(t, z):
    return [(t, [-1], z)]


def country_edit(clean, sent, axes):
    b = last(clean, B)
    return replace(B, b+project(last(sent,B)-b, axes[1]))


def residual_write(model, site, diff):
    l,k,h = site
    if k == "m":
        return diff
    w = mixer(model.layers[l])[0].weight
    width = diff.shape[-1]
    return F.linear(diff, w[:,h*width:(h+1)*width].float())


def route(model, s, x, target, delta):
    # Only the receiver sees the extra residual write. No upstream module is edited.
    block = model.layers[target[0]]
    if target[1] == "m":
        norm = block.post_attention_layernorm
        names = ["full","sham"]
    else:
        norm = block.input_layernorm
        names = ["full","q","k","v","gate","sham"]
    def add(_, args):
        z = args[0].clone()
        z[:-1] = (z[:-1].float()+delta).to(z)
        return (z, *args[1:])
    def isolate(key):
        def hook(_, args, out):
            # Qwen3.5 packs query and output gate together per head.
            y = out.clone()
            if key == "q":
                v = y.view(*y.shape[:-1],16,2,-1)
                v[1,...,1,:] = v[-1,...,1,:]
                v[2:4] = v[-1:].clone()
                v[4,...,0,:] = v[-1,...,0,:]
            else:
                for i in range(1,5):
                    if names[i] != key:
                        y[i] = y[-1]
            return y
        return hook
    with ExitStack() as stack:
        stack.callback(norm.register_forward_pre_hook(add).remove)
        if target[1] == "h":
            for key in "qkv":
                module = getattr(block.self_attn, key+"_proj")
                stack.callback(module.register_forward_hook(isolate(key)).remove)
        _,_,data = forward(model,s,x,[[]]*len(names),[target[:2]])
    return dict(zip(names,last(data,target).split(1)))


def paths(model,s,x,clean,sent,patch,inject,axes,ids,write):
    variants = []
    for name,src,dst in [("A_B",A,B),("A_C",A,C),("B_C",B,C)]:
        if src == A:
            delta = patch[0][2].float()-clean[A[:2]][0,:,A[2]].float()
        else:
            delta = inject[0][2]-last(clean,B)
        extra = residual_write(model,src,delta)
        if src == B:
            extra = F.pad(extra,(0,0,x.size(1)-1,0))
        for mode,z in route(model,s,x,dst,extra).items():
            variants.append((name+"_"+mode,replace(dst,z)))
            if dst == B and mode == "full":
                signal = residual_write(model,B,z-last(clean,B))
                v = route(model,s,x,C,F.pad(signal,(0,0,x.size(1)-1,0)))
                variants.append(("A_B_C",replace(C,v["full"])))
    variants += [("A",patch),("A_stop_B",patch+replace(B,last(clean,B))),
                 ("B_country",inject),("B_full",replace(B,last(sent,B)))]
    country_write = extra
    for l in range(23,32):
        if l == 26:
            continue
        t = (l,"m",0)
        z = route(model,s,x,t,country_write)["full"]
        variants.append((f"B_MLP{l}",replace(t,z)))
    logits,_,data = forward(model,s,x,[v for _,v in variants]+[[]],{B[:2],C[:2]})
    m = margin(logits,ids)
    for i,(name,_) in enumerate(variants):
        row = dict(path=name,delta=float(m[i]-m[-1]))
        for t,key in [(B,"B"),(C,"C")]:
            z = last(data,t)
            g = F.normalize(axes[t],dim=-1)
            change = z[i]-z[-1]
            row[key] = ((g[:,1]-g[:,0])@change).tolist()
            row[key+"_norm"] = float(change.norm())
        write(row)


def cooperate(model,s,x,clean,sent,donor,order,inject,sites,batch,ids,write):
    for start in range(0,len(sites),batch):
        chunk = sites[start:start+batch]
        pack = []
        for t in chunk:
            key,h = t[:2],t[2]
            # Earlier and parallel sites cannot respond to A. Use aligned donor values.
            value = (donor[key][0,order,h] if key <= A[:2] else sent[key][0,:,h])
            edit = [(t,list(range(len(order))),value)]
            pack.extend([edit+replace(B,last(clean,B)), edit+inject])
        pred,_,_ = forward(model,s,x,pack+[replace(B,last(clean,B)),inject])
        m = margin(pred,ids)
        for i,(t,v) in enumerate(zip(chunk,interaction(m).tolist())):
            write(dict(site=t,interaction=v,control=float(m[-2]),country_margin=float(m[-1]),
                       partner=float(m[2*i]),joint=float(m[2*i+1])))


def receivers(model,s,x,clean,inject,bank,idx,sites,groups,ids,selected,batch,write):
    pred,_,rec = forward(model,s,x,[inject,[]],bank)
    orig = {k:v[1:] for k,v in rec.items()}
    new = {k:v[:1] for k,v in rec.items()}
    delta = changes(orig,new,contrast(bank,idx))
    if delta[:,:, [t[:2]<=B[:2] and t!=B for t in sites]].abs().max()>1e-5:
        raise ValueError("Upstream leak")
    pooled = pooled_response(delta,groups)[0]
    norms = torch.cat([(new[k]-orig[k]).float().norm(dim=-1) for k in bank],2)
    raw = pooled_response(norms,groups)[0]
    if selected:
        for start in range(0,len(selected),batch):
            chunk = selected[start:start+batch]
            pack = []
            for t in chunk:
                pos = list(range(x.size(1)))
                pack.extend([inject+[(t,pos,orig[t[:2]][0,:,t[2]])],
                             inject+replace(t,last(orig,t))])
            logits,_,_ = forward(model,s,x,pack+[inject,[]])
            m = margin(logits,ids)
            for i,t in enumerate(chunk):
                write(dict(site=t,delta=float(m[-2]-m[-1]),all_removed=float(m[-2]-m[i*2]),
                           final_removed=float(m[-2]-m[i*2+1])))
    return dict(response=pooled.cpu(), norm=raw.cpu(), delta=float(margin(pred,ids).diff().neg().item()))


@torch.no_grad()
def run(model,s,args,root,status):
    base = args.panel_run
    def read(name):
        return json.loads((base/(name+".json")).read_bytes())
    if read("status")["status"]!="crossed_complete" or read("protocol")["revision"]!=json.loads(
            (root/"protocol.json").read_bytes())["revision"]:
        raise ValueError("Wrong reference")
    jobs = read("design")["primary"]
    rows = read("gate")["rows"]
    words = read("words")["words"]
    path = base/"crossed_maps.pt"
    data = torch.load(path,weights_only=True,map_location="cpu")
    bank = {(l,k):data[l,k].cuda() for l in range(32) for k in ("h","m")}
    del data
    sites = components(bank)
    candidates = [t for t in sites if t not in (A,B)]
    downstream = [t for t in sites if t[:2]>B[:2]]
    atomic_json(root/"design.json",dict(jobs=jobs,rows=rows,sites=sites,groups=GROUPS,
        maps=digest(path),batch=args.edit_batch,bands=["pooled","same","future"],
        labels=["city","country","answer"]))
    scores = defaultdict(float)
    responses = []
    observed = set()
    with journal(root,"cooperation") as cw, journal(root,"paths") as pw, journal(root,"restore") as rw:
        for split in ("dev","test"):
            status(split)
            panel = [j for j in jobs if j["split"]==split]
            if not panel or observed.intersection(j["country"] for j in panel):
                raise ValueError("Invalid split")
            observed.update(j["country"] for j in panel)
            for n,j in enumerate(panel,1):
                a,b = rows[j["source"]],rows[j["donor"]]
                if not (a["ok"] and b["ok"] and a["split"]==b["split"]==split):
                    raise ValueError("Ungated pair")
                ids,rival = endpoints(s.tok,a,j["target"],rows)
                if rival!=j["target"]:
                    logging.info("Skip shared first token %s",j["country"])
                    continue
                x = sequence(a)
                idx = [words.index(w) for w in labels(a,b,j["target"])]
                axes = {t:axes_for(bank,idx,t) for t in (B,C)}
                order = align(a,b)
                if min(order)<0:
                    raise ValueError("Unaligned position")
                _,_,clean = forward(model,s,x,[[]],bank)
                _,_,donor = forward(model,s,sequence(b),[[]],bank)
                patch = [(A,list(range(len(order))),donor[A[:2]][0,order,A[2]])]
                _,_,sent = forward(model,s,x,[patch],bank)
                inject = country_edit(clean,sent,axes[B])
                paths(model,s,x,clean,sent,patch,inject,axes,ids,lambda v:pw(dict(**j,**v)))
                result = receivers(model,s,x,clean,inject,bank,idx,sites,a["groups"],ids,
                                   [] if split=="dev" else frozen_r,args.edit_batch,
                                   lambda v:rw(dict(**j,**v)))
                torch.save(result,root/f"response_{j['source']}.pt")
                if split=="dev":
                    responses.append(result)
                def save(v):
                    if split=="dev":
                        scores[v["site"]] += v["interaction"]
                    cw(dict(**j,**v))
                cooperate(model,s,x,clean,sent,donor,order,inject,
                          candidates if split=="dev" else frozen_d,args.edit_batch,ids,save)
                logging.info("%s %d/%d done",split,n,len(panel))
            if split=="dev":
                if len(responses)<10:
                    raise ValueError("Insufficient dev")
                d = select_sites({"interaction":scores},candidates)
                means = torch.stack([r["response"] for r in responses]).mean(0)
                raw = torch.stack([r["norm"] for r in responses]).mean(0)
                metrics = {"norm":raw.max(0).values}
                for i,band in enumerate(("pooled","same","future")):
                    for k,label in [(1,"country"),(2,"answer")]:
                        v = means[:,:,i,k]
                        metrics[band+"_"+label] = v.gather(0,v.abs().argmax(0,keepdim=True))[0]
                r = select_sites({key:{t:float(v[i]) for i,t in enumerate(sites) if t in downstream}
                                  for key,v in metrics.items()},downstream)
                frozen_d,frozen_r = union(d),union(r)
                atomic_json(root/"selection.json",dict(partners=d,receivers=r))
                logging.info("Frozen %d partners and %d receivers including controls",len(frozen_d),len(frozen_r))
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
