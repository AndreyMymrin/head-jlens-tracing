"""Specificity, graded perturbations and projected compensation blocking."""
import json
import logging
import random
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from .cooperate import (A,B,C,align,atomic_json,digest,endpoints,forward,journal,last,
                        margin,project,replace,residual_write,sequence)
from .crossed_data import correct
from .value_audit import OPP,CTRL,capture,conditions

ALPHAS = (-2,-1,-.5,0,.25,.5,1,1.5,2,3)
SITES = [B,*OPP,C,*CTRL]
GROUPS = [[OPP[1]],[OPP[2]],OPP[1:],OPP[:1],OPP,CTRL[1:],CTRL]
NEAR = ["nation","state","geography","government","money","cash","bank","region","map","city"]
MODES = ["full","country","answer","remainder","sham"]+[f"random{i}" for i in range(5)]


def panel(base):
    def read(name):
        return json.loads((base/(name+".json")).read_bytes())
    gate=read("gate")
    jobs=list(read("design")["primary"])
    used=set()
    for j in gate["jobs"]:
        key=(j["country"],j["rel"],j["tag"])
        if j["order"]!="relation_first" or j["tag"] not in ("changed","same") or j["rel"]=="capital":
            continue
        if key not in used:
            used.add(key)
            jobs.append(j)
    return gate["rows"],jobs


def pair_terms(a,b):
    pairs={"city":[a["city"],b["city"]],"country":[a["country"],b["country"]]}
    for k in ("capital","currency","continent"):
        pairs[k]=[r["answers"].get(k) for r in (a,b)]
    return pairs


def readout(delta,axes,words,pairs):
    # Score the same unit-length change on every axis. Keep the norm separately.
    scores=F.normalize(axes.float(),dim=-1)@F.normalize(delta.flatten().float(),dim=0)
    vals=scores.tolist()
    result={}
    for k,(src,dst) in pairs.items():
        if src in words and dst in words:
            i,j=words.index(src),words.index(dst)
            result[k]=[vals[i],vals[j],vals[j]-vals[i]]
    return dict(norm=float(delta.norm()),pairs=result,scores=vals)


def variants(diff,country,answer,seed):
    dc=project(diff,country)
    out=dict(full=diff,country=dc,answer=project(diff,answer),
             remainder=diff-dc,sham=torch.zeros_like(diff))
    rng=torch.Generator().manual_seed(seed)
    for i in range(5):
        v=torch.randn(diff.shape,generator=rng).to(diff)
        out[f"random{i}"]=F.normalize(v,dim=-1)*dc.norm()
    return out


def block(model,s,x,ids,j,axes,idx,states,edits,write):
    for i,(name,edit) in enumerate(edits.items()):
        moves={}
        for t in OPP+CTRL:
            z=last(states,t)
            moves[t]=variants(z[-1:]-z[i:i+1],axes[t][idx[:2]],axes[t][idx[2:]],
                              2312+j["source"]*1000+t[0]*32+t[2]+(100 if t[1]=="m" else 0))
        for group in GROUPS:
            pack=[]
            sizes=[]
            for mode in MODES:
                v=list(edit)
                size=0.
                for t in group:
                    change=moves[t][mode]
                    v+=replace(t,last(states,t)[i:i+1]+change)
                    size+=float(change.square().sum())
                sizes.append(size**.5)
                pack.append(v)
            pred,_,_=forward(model,s,x,pack+[edit]*4+[[]]*4)
            m=margin(pred,ids)
            for k,mode in enumerate(MODES):
                write(dict(**j,edit=name,sites=group,mode=mode,norm=sizes[k],
                           edited=float(m[10]),clean=float(m[-1]),restored=float(m[k]),
                           removed=float(m[10]-m[k]),paired=float(m[4]-m[k]),
                           duplicate=float(m[10]-m[13])))


def process(model,s,axes,words,rows,j,spec,dose,restore):
    a,b=rows[j["source"]],rows[j["donor"]]
    if not (a["ok"] and b["ok"] and a["split"]==b["split"]==j["split"]):
        raise ValueError("Invalid pair")
    x=sequence(a)
    order=align(a,b)
    if min(order)<0:
        raise ValueError("Missing position")
    pairs=pair_terms(a,b)
    idx=[words.index(w) for w in pairs["country"]+pairs[j["rel"]]]
    keys={t[:2] for t in SITES+[A]}
    _,_,clean=forward(model,s,x,[[]]*18,keys)
    _,_,donor=forward(model,s,sequence(b),[[]]*18,keys)
    y=donor[A[:2]][0,order,A[2]]
    patch=[(A,list(range(len(order))),y)]
    delta=residual_write(model,A,y.float()-clean[A[:2]][0,:,A[2]].float())
    _,_,parts,routes,check,_=capture(model,s,x,delta)
    z=last(clean,B)[:1]
    interventions=[patch,replace(B,z+routes["full"]),replace(B,z+routes["v"]),replace(B,z)]
    _,_,data=forward(model,s,x,interventions+[[]]*14,keys)
    for i,name in enumerate(("sender","direct","value","sham")):
        for t in SITES[:5]:
            value=last(data,t)
            spec(dict(**j,route=name,site=t,**readout(value[i]-value[-1],axes[t],words,pairs)))
    for i,v in enumerate(parts):
        spec(dict(**j,route="token",site=B,index=i,**readout(v,axes[B],words,pairs)))
    if j["rel"]!="capital":
        return
    ids,rival=endpoints(s.tok,a,j["target"],rows)
    if rival!=j["target"]:
        logging.info("Specificity only for shared initial token %s",j["country"])
        return
    z=last(data,B)[-1:]
    opts=conditions(z,last(data,B)[:1],last(donor,B)[:1],axes[B][idx[:2]],2312+j["source"])
    dc=opts["country"]-z
    pack=[replace(B,z+alpha*dc) for alpha in ALPHAS]
    pack+=[replace(B,z+alpha*(opts["noise"]-z)) for alpha in (-2,-1,1,2,3)]
    pred,raw,record=forward(model,s,x,pack+[[],[],[]],keys,generate=True)
    m=margin(pred,ids)
    for i,alpha in enumerate((*ALPHAS,-2,-1,1,2,3)):
        responses=[]
        for t in SITES:
            v=last(record,t)
            scores=F.normalize(axes[t][idx],dim=-1)@(v[i]-v[-1])
            responses.append(scores.tolist())
        dose(dict(**j,alpha=alpha,kind="country" if i<len(ALPHAS) else "noise",
                  scores=responses,step_norm=float(dc.norm()),delta=float(m[i]-m[-1]),
                  sham=float(m[-2]-m[-1]),raw=raw[i],baseline=raw[-1],
                  clean_ok=correct(raw[-1],a["answer"]),source_hit=correct(raw[i],a["answer"]),
                  target_hit=correct(raw[i],b["answer"])))
    edits={k:replace(B,opts[k]) for k in ("country","swap","remove","zero","noise","sham")}
    _,_,states=forward(model,s,x,list(edits.values())+[[]]*(18-len(edits)),keys)
    block(model,s,x,ids,j,axes,idx,states,edits,restore)


@torch.no_grad()
def run(model,s,args,root,status):
    base=args.panel_run
    def read(name):
        return json.loads((base/(name+".json")).read_bytes())
    if read("status")["status"]!="crossed_complete" or read("protocol")["revision"]!=json.loads(
            (root/"protocol.json").read_bytes())["revision"]:
        raise ValueError("Invalid reference")
    rows,jobs=panel(base)
    words=read("words")["words"]
    path=base/"crossed_maps.pt"
    data=torch.load(path,map_location="cpu",weights_only=True)
    axes={t:data[t[:2]][0,:,t[2]].float().cuda() for t in SITES}
    del data
    distractors=random.Random(2312).sample(words[-95:],32)
    atomic_json(root/"design.json",dict(rows=rows,jobs=jobs,words=words,neighbors=NEAR,
        random=distractors,sites=SITES,groups=GROUPS,alphas=ALPHAS,modes=MODES,
        score_order=["country_src","country_dst","answer_src","answer_dst"],maps=digest(path)))
    with ExitStack() as stack:
        writers=[stack.enter_context(journal(root,k)) for k in ("specificity","dose","blocking")]
        for split in ("dev","test"):
            status(split)
            sample=[j for j in jobs if j["split"]==split]
            for i,j in enumerate(sample,1):
                process(model,s,axes,words,rows,j,*writers)
                logging.info("%s %d/%d done",split,i,len(sample))
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
