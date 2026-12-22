"""Content, matched displacements, signed gate doses and circuit transfer."""
from contextlib import ExitStack
import json
import logging

import torch

from . import mechanism as m, sparse_gate as sg, transport_data
from .global_scan import components

SITES=sg.SITES


def load(p,key):
    return json.loads((p/(key+".json")).read_bytes())


def subsets(groups,winners):
    top=groups["top"]
    mask=winners[top]
    if int(mask.sum())!=29:
        raise ValueError("Frozen country winners changed")
    result=dict(content=top[mask],other=top[~mask])
    for name,pool in groups.items():
        if name!="top":
            result[name+"_29"]=pool[mask]
            result[name+"_99"]=pool[~mask]
    return result


def scale(v,target,limit=8):
    factor=float(target.norm()/v.norm().clamp_min(1e-12))
    return v*min(factor,limit),factor


def axes(bank,words,a,b):
    idx=[words.index(r[k]) for k in ("country","answer") for r in (a,b)]
    return idx,{t:m.axis(bank,t,idx) for t in SITES}


def study(model,s,j,a,b,bank,words,groups,writers,cross=False):
    path,dose,activation=writers
    idx,g=axes(bank,words,a,b)
    ids,rival=m.endpoints(s.tok,a,b["answer"],[a,b])
    if rival!=b["answer"]:
        raise ValueError("Shared answer prefix")
    x=m.sequence(a)
    _,_,clean=m.forward(model,s,x,[[]],sg.KEYS)
    z=m.last(clean,m.B)
    remove=m.replace(m.B,z-m.project(z,g[m.B][:2]))
    axis=g[m.B][0]
    src=(z@axis)*axis
    doses=() if cross else sg.DOSES
    edits=[[],remove]+[m.replace(m.B,z-alpha*src) for alpha in doses]
    _,cache=m.tap(model,s,x,edits+[[]]*(m.SIZE-len(edits)),sg.KEYS)
    w=model.layers[23].mlp.down_proj.weight.float()
    top=groups["top"]
    acts=cache["neurons"]
    inputs=cache["input"]
    u,v=inputs[:2]
    all_dv=(acts[1]-acts[0])@w.T
    changes={k:w[:,i]@(acts[1,i]-acts[0,i]) for k,i in groups.items()}
    changes["all"]=all_dv
    cases=[]
    def add(name,mode,vec,raw_scale=1.):
        if mode=="alone":
            inp,edit=u+vec,[]
        else:
            inp,edit=(v-vec if mode=="exclude" else v-all_dv+vec),remove
        gate=m.gate_value(model,inp[None])[0]
        cases.append((dict(group=name,mode=mode,norm=float(vec.norm()),factor=raw_scale,
                           capped=raw_scale>8),edit,gate))
    for mode,edit,gate in [("natural",remove,None),("clean",[],None),
                           ("sham",[],m.gate_value(model,u[None])[0])]:
        cases.append((dict(group="base",mode=mode),edit,gate))
    changes["zero"]=torch.zeros_like(all_dv)
    for k,dv in changes.items():
        for mode in ("exclude","replay","alone"):
            add(k,mode,dv)
        if not cross and k in ("activation","change","gradient","weight","random0","random1","random2"):
            for label,p,q in [("up",dv,changes["top"]),("down",changes["top"],dv)]:
                vec,factor=scale(p,q)
                for mode in ("exclude","replay"):
                    add(k+"_"+label,mode,vec,factor)
    m.evaluate(model,s,x,a,b,ids,j,cases,path,g)
    # Exact signed channel contributions to the MLP residual projection.
    readout=m.unit(bank[m.M[:2]][:,idx,0])@w[:,top]
    for i in range(1,len(edits)):
        delta=readout*(acts[i,top]-acts[0,top])
        activation(dict(**j,pooled_delta=delta[0].tolist(),alpha=None if i==1 else doses[i-2],
                        clean=acts[0,top].tolist(),edited=acts[i,top].tolist(),
                        readout=readout.tolist() if i==1 else None))
    if cross:
        return
    cases=[]
    for i,alpha in enumerate(doses,2):
        change=acts[i]-acts[0]
        whole=w@change
        sparse=w[:,top]@change[top]
        gates=m.gate_value(model,torch.stack([inputs[i],inputs[i]-sparse,
                                               inputs[i]-whole,inputs[i]-whole+sparse]))
        for mode,gate in zip(("natural","recompute","exclude","no_m","replay"),[None,*gates]):
            cases.append((dict(mode=mode,alpha=alpha),edits[i],gate))
    m.evaluate(model,s,x,a,b,ids,j,cases,dose,g)


def contrast(bank,idx,left,right):
    out={}
    for key in bank:
        g=m.unit(bank[key][0,idx[:2]])
        dz=right[key][0,-1].float()-left[key][0,-1].float()
        for h,v in enumerate(((g[1]-g[0])*dz).sum(-1).tolist()):
            out[(*key,h)]=v
    return out


def rediscover(model,s,rows,jobs,bank,words,writer,record):
    sites=components(bank)
    cache=[]
    for j in jobs:
        if j["split"]!="dev":
            continue
        a,b=rows[j["source"]],rows[j["donor"]]
        idx,_=axes(bank,words,a,b)
        x=m.sequence(a)
        _,_,left=m.forward(model,s,x,[[]],bank)
        _,_,right=m.forward(model,s,m.sequence(b),[[]],bank)
        cache.append((idx,x,left,contrast(bank,idx,left,right)))
    scores={t:sum(row[3][t] for row in cache)/len(cache) for t in sites}
    # Rank terminal components as well, but require a later layer for mediation.
    sender=max((t for t in sites if t[0]<31),key=scores.get)
    def patch(left,idx):
        z=m.last(left,sender)
        return m.replace(sender,z-m.project(z,m.axis(bank,sender,idx[:2])))
    effects=[]
    for idx,x,left,_ in cache:
        _,_,edited=m.forward(model,s,x,[patch(left,idx)],bank)
        effects.append(contrast(bank,idx,left,edited))
    candidates={t:sum(row[t] for row in effects)/len(effects) for t in sites if t[0]>sender[0]}
    receiver=min(candidates,key=candidates.get)
    record(dict(rel=jobs[0]["rel"],sender=sender,receiver=receiver,
                ranking=[[t,scores[t],candidates.get(t)] for t in sites]))
    del cache
    for j in jobs:
        if j["split"]!="test":
            continue
        a,b=rows[j["source"]],rows[j["donor"]]
        idx,g=axes(bank,words,a,b)
        ids,_=m.endpoints(s.tok,a,b["answer"],[a,b])
        x=m.sequence(a)
        _,_,left=m.forward(model,s,x,[[]],bank)
        edit=patch(left,idx)
        restore=edit+m.replace(receiver,m.last(left,receiver))
        logits,raw,data=m.forward(model,s,x,[edit,restore]+[[]]*16,{sender[:2],receiver[:2]},True)
        values=m.margin(logits,ids)
        change=m.last(data,receiver)[0]-m.last(data,receiver)[-1]
        writer(dict(**j,sender=sender,receiver=receiver,raw=raw[:2],baseline=raw[-1],
                    delta=(values[:2]-values[-1]).tolist(),
                    response=(m.axis(bank,receiver,idx)@change).tolist()))

def run(model,s,prompts,widths,args,root,status):
    base=args.panel_run
    ref=base.parent/"sparse_gate-9b-20261222T211748Z"
    for p,label in [(base,"crossed"),(ref,"sparse_gate")]:
        if (load(p,"status")["status"]!=label+"_complete" or
                load(p,"protocol")["revision"]!=load(root,"protocol")["revision"]):
            raise ValueError("Reference mismatch")
    design=load(ref,"design")
    words=load(ref,"atlas")["words"]
    countries={r["country"] for r in design["old"]}
    winner=torch.load(ref/"atlas.pt",map_location="cpu",weights_only=True)["pooled"].abs().argmax(1)
    groups={k:torch.tensor(v) for k,v in load(ref,"groups")["groups"].items()}
    groups.update(subsets(groups,torch.tensor([words[i] in countries for i in winner.tolist()])))
    m.atomic_json(root/"groups.json",{k:v.tolist() for k,v in groups.items()})
    m.atomic_json(root/"design.json",design)
    status("behavior")
    rows,jobs=transport_data.prepare(s,root)
    new=design["new"]
    old=design["old"]
    original=[j for j in design["panel"] if j["split"]=="test" and
              s.tok.encode(old[j["source"]]["answer"],add_special_tokens=False)[0]!=
              s.tok.encode(j["target"],add_special_tokens=False)[0]]
    if len(original)!=39 or len(new["jobs"])!=45:
        raise ValueError("Unexpected panel size")
    status("fit")
    vocab=sorted({r[k] for pool,js in [(new["rows"],new["jobs"]),(rows,jobs)]
                  for j in js for r in (pool[j["source"]],pool[j["donor"]]) for k in ("country","answer")})
    m.atomic_json(root/"vocabulary.json",dict(words=vocab))
    W=s.model.lm_head.weight.detach()
    u=torch.stack([W[s.tok.encode(" "+word,add_special_tokens=False)].float().mean(0)
                   for word in vocab])*(1+s.model.model.norm.weight.detach().float())
    data=m.fit_chunk(model,prompts,u,widths,8)
    bank={k:v.cuda() for k,v in data.items()}
    del data
    with ExitStack() as stack, torch.no_grad():
        def log(name):
            return stack.enter_context(m.journal(root,name))
        path,dose,act=log("path"),log("dose"),log("activation")
        frozen,transfer,rank=log("frozen"),log("rediscovered"),log("ranking")
        small={k:groups[k] for k in ("top","content","other","random0")}
        status("transfer")
        for family in sorted({j["rel"] for j in jobs}):
            panel=[j for j in jobs if j["rel"]==family]
            rediscover(model,s,rows,panel,bank,vocab,transfer,rank)
            for j in panel:
                if j["split"]=="test":
                    study(model,s,j,rows[j["source"]],rows[j["donor"]],bank,vocab,small,
                          (frozen,None,act),True)
            logging.info("Transfer %s complete",family)
        for label,pool,panel in [("independent",new["rows"],new["jobs"]),("original",old,original)]:
            status(label)
            if label=="original":
                data=torch.load(base/"crossed_maps.pt",map_location="cpu",weights_only=True)
                bank={k:data[k].cuda() for k in sg.KEYS}
                del data
                vocab=words
            for i,j in enumerate(panel,1):
                study(model,s,j,pool[j["source"]],pool[j["donor"]],bank,vocab,groups,(path,dose,act))
                logging.info("%s %d/%d done",label,i,len(panel))
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
