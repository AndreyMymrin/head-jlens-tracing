"""Gate mediation, state readouts, matched perturbations, distributed edits and neurons."""
from contextlib import ExitStack
import json
import logging


import torch
import torch.nn.functional as F

from .recovery import (B,H,J,M,KEYS,SIZE,observe,history,project,last,replace,forward,
                       sequence,endpoints,margin,correct,journal,atomic_json,fit_chunk)


KS=(1,2,4,8,16,32,64)
NS=(1,8,32,128,512,2048)
HEADS=(H,J)


def normalize(x):
    return x*torch.rsqrt(x.square().sum(-1,keepdim=True)+1e-6)


def update(state,parts):
    q,k,v,g,b,z=parts
    k=normalize(k)
    past=state*g.exp()[...,None,None]
    error=(v-(past*k.unsqueeze(-1)).sum(-2))*b.unsqueeze(-1)
    return past+k.unsqueeze(-1)*error.unsqueeze(-2)


def read(state,parts,weight,eps):
    q=normalize(parts[0])/parts[0].size(-1)**.5
    y=(update(state,parts)*q.unsqueeze(-1)).sum(-2)
    return y*torch.rsqrt(y.square().mean(-1,keepdim=True)+eps)*weight*F.silu(parts[-1])


def unit(x):
    return F.normalize(x,dim=-1)


def noise(x,seed):
    return unit(torch.randn(x.shape,generator=torch.Generator().manual_seed(seed)).to(x))


def state_axes(state,parts,weight,eps,axes):
    # Per-head gradients of the final projected readout, conditional on current inputs.
    with torch.enable_grad():
        x=state.detach().requires_grad_()
        y=read(x,parts,weight,eps)
        gradients=torch.stack([torch.autograd.grad((y*a).sum(),x,retain_graph=True)[0]
                               for a in axes],1)
    direction=unit(gradients[:,0].flatten(1)).reshape_as(state)
    step=state.flatten(1).norm(dim=1).clamp_min(.01)*.0001
    d=step[:,None,None]*direction
    fd=((read(state+d,parts,weight,eps)-read(state-d,parts,weight,eps))*axes[0]).sum(-1)/(2*step)
    return gradients,fd,gradients[:,0].flatten(1).norm(dim=1)


def state_moves(state,grad,seed):
    x=state.flatten(1)
    country,answer=[],[]
    for z,g in zip(x,grad):
        country.append(project(z,g[:2].flatten(1)))
        answer.append(project(z,g[2:].flatten(1)))
    dc=torch.stack(country)
    n=dc.norm(dim=-1,keepdim=True)
    moves=dict(native=x,remove=x-dc,only=dc,answer=x-unit(torch.stack(answer))*n,empty=x*0)
    for i in range(3):
        moves[f"random{i}"]=x-noise(x,seed+i)*n
    return {k:v.reshape_as(state) for k,v in moves.items()}


def matched(z,g,other,seed):
    a,b=unit(g)
    src=-(z@a)*a
    p=unit(noise(z,seed)-project(noise(z,seed),g))
    coeff=z@torch.linalg.pinv(unit(g))
    swap=(coeff.flip(-1)-coeff)@unit(g)
    n=src.norm()
    tangent=unit(b-(b@unit(z).T).reshape(1,1)*unit(z))
    cos=1-.5*(n/z.norm().clamp_min(1e-8))**2
    rot=(cos-1)*z+torch.sqrt((1-cos*cos).clamp_min(0))*z.norm()*tangent
    return dict(remove=src,addition=b[None]*n,swap=unit(swap)*n,orthogonal=p*n,
                unrelated=-unit((z@other)*other)*n,semantic=other[None]*n,rotation=rot,
                random=noise(z,seed+1)*n,sham=z*0)


def tap(model,s,x,pack,keys):
    with ExitStack() as stack:
        out={}
        def save(key):
            def hook(_,args):
                out[key]=args[0][:,-1].float().clone()
            return hook
        for key,module in [("neurons",model.layers[23].mlp.down_proj),
                           ("input",model.layers[24].input_layernorm)]:
            stack.callback(module.register_forward_pre_hook(save(key)).remove)
        _,_,data=forward(model,s,x,pack,keys)
    return data,out


def gate_forward(model,s,x,jobs,gates,generate):
    layer=model.layers[24].linear_attn
    seen=[]
    def change(_,args,y):
        if seen:
            return y
        z=y.clone().reshape(len(jobs),x.size(1),32,-1)
        for i,v in gates.items():
            z[i,-1,[23,30]]=v.to(z)
        seen.append(z[:,-1,[23,30]].float().clone())
        return z.reshape_as(y)
    with ExitStack() as stack:
        stack.callback(layer.in_proj_z.register_forward_hook(change).remove)
        pred,raw,data=forward(model,s,x,jobs,KEYS,generate=generate)
    return pred,raw,data,seen[0]


def gate_value(model,x):
    block=model.layers[24]
    w=block.linear_attn.in_proj_z.weight
    h=block.input_layernorm(x.to(w))
    return block.linear_attn.in_proj_z(h).reshape(-1,32,128)[:,[23,30]].float()


def neuron_rank(model,cache):
    # Absolute first-order per-neuron contribution along the observed gate change.
    norm=model.layers[24].input_layernorm
    w=model.layers[24].linear_attn.in_proj_z.weight.view(32,128,-1)[[23,30]].flatten(0,1).float()
    with torch.enable_grad():
        x=cache["input"][:2].detach().requires_grad_()
        y=F.linear(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+norm.eps)*(1+norm.weight.float()),w)
        grad=torch.autograd.grad(y[1]@unit((y[1]-y[0]).detach()),x)[0][1]
    weight=model.layers[23].mlp.down_proj.weight
    return (grad.to(weight)@weight).float()*(cache["neurons"][1]-cache["neurons"][0])


def head_scores(clean,donor,bank,i,j):
    scores={}
    for l in range(24):
        key=(l,"h")
        change=(donor[key][0,-1]-clean[key][0,-1]).float()
        g=unit(bank[key][0,[i,j]].float())
        for h,v in enumerate(((g[1]-g[0])*change).sum(-1).tolist()):
            scores[l,"h",h]=v
    return scores


def axis(bank,t,idx):
    return unit(bank[t[:2]][0,idx,t[2]].float())


def head_edits(clean,donor,bank,idx,rank):
    full,semantic=[],[]
    for t in rank[:64]:
        z=last(clean,t)[:1]
        y=last(donor,t)[:1]
        full+=replace(t,y)
        semantic+=replace(t,z+project(y-z,axis(bank,t,idx[:2])))
    return full,semantic


def hit(raw,answer):
    key=raw.strip().lower().replace(",","").replace(".","")
    return correct(raw,answer) or (answer=="Washington" and key=="washington dc")


def evaluate(model,s,x,a,b,ids,j,cases,writer,g,generate=True):
    for start in range(0,len(cases),16):
        chunk=cases[start:start+16]
        jobs=[v for _,v,_ in chunk]+[[]]*(SIZE-len(chunk))
        gates={i:z for i,(_,_,z) in enumerate(chunk) if z is not None}
        logits,raw,data,actual=gate_forward(model,s,x,jobs,gates,generate)
        m=margin(logits,ids)
        for i,(meta,_,_) in enumerate(chunk):
            row=dict(**j,**meta,delta=float(m[i]-m[-1]),clean=float(m[-1]),
                     sham=float(m[-2]-m[-1]),gate_norm=(actual[i]-actual[-1]).norm(dim=-1).tolist(),
                     scores=[(g[t]@(last(data,t)[i]-last(data,t)[-1])).tolist() for t in (B,M,H,J)])
            if generate:
                row.update(raw=raw[i],baseline=raw[-1],clean_ok=hit(raw[-1],a["answer"]),
                           source_hit=hit(raw[i],a["answer"]),target_hit=hit(raw[i],b["answer"]))
            writer(row)


def analyze(model,s,x,a,b,j,ids,bank,idx,clean,donor,rank,nrank,other,writers):
    mediation,state_out,conflict,group,neurons,detail=writers
    g={t:axis(bank,t,idx) for t in (B,M,H,J)}
    z=last(clean,B)[:1]
    remove=replace(B,z-project(z,g[B][:2]))
    base,cache=tap(model,s,x,[[],remove]+[[]]*16,KEYS)
    mlp=last(base,M)
    dm=mlp[1]-mlp[0]
    reset=replace(M,mlp[:1])
    rem=replace(M,mlp[:1]+project(dm,g[M][:2]))
    clean_gate,edited_gate=gate_value(model,cache["input"][:2])
    only=gate_value(model,cache["input"][:1]+dm)[0]
    no_m=gate_value(model,cache["input"][1:2]-dm)[0]
    cases=[("natural",remove,None),("mlp",remove+reset,None),("gate",remove,clean_gate),
           ("both",remove+reset,clean_gate),("reinject",remove+reset,edited_gate),
           ("remainder",remove+rem,None),("without_mlp_to_gate",remove,no_m),
           ("only_mlp_to_gate",[],only),("gate_only",[],edited_gate),("sham",[],clean_gate)]
    evaluate(model,s,x,a,b,ids,j,[(dict(mode=k),v,r) for k,v,r in cases],mediation,g)

    full,semantic=head_edits(clean,donor,bank,idx,rank)
    pack=[[],remove]+[semantic[:k] for k in KS]+[[]]*9
    rec,parts=observe(model,s,x,pack)
    norm=model.layers[24].linear_attn.norm
    weight=norm.weight.float()
    eps=norm.variance_epsilon
    past=history(parts)[0]
    axes=torch.stack([g[H],g[J]],dim=1)
    def inputs(i):
        return [v[i,-1].float() for v in parts]
    grad,fd,exact=state_axes(past,inputs(1),weight,eps,axes)
    moves=state_moves(past,grad,2312+j["source"])
    def replay(i,st):
        y=read(st,inputs(i),weight,eps)
        return replace(H,y[:1])+replace(J,y[1:])
    path=[]
    memory=torch.zeros_like(past)
    for pos in range(x.size(1)-1):
        memory=update(memory,[v[0,pos].float() for v in parts])
        path.append((grad*memory[:,None]).sum((-1,-2)).tolist())
    y=read(past,inputs(1),weight,eps)
    ref=torch.stack([last(rec,t)[1] for t in HEADS])
    detail(dict(**j,fd=fd.tolist(),analytic=exact.tolist(),trajectory=path,
                history_error=float((memory-past).norm()),history_norm=float(past.norm()),
                reconstruction=(y-ref).norm(dim=-1).tolist(),reference=ref.norm(dim=-1).tolist(),
                neuron_scores=neuron_rank(model,cache).tolist()))
    cases=[(dict(mode=k,condition=label),pack[i]+replay(i,v),None)
           for i,label in enumerate(("clean","remove")) for k,v in moves.items()]
    evaluate(model,s,x,a,b,ids,j,cases,state_out,g)
    perturb=matched(z,g[B][:2],axis(bank,B,[other])[0],2312+j["source"])
    cases=[]
    for mode,d in perturb.items():
        v=replace(B,z+d)
        for block,gate in [(False,None),(True,clean_gate)]:
            cases.append((dict(mode=mode,blocked=block,norm=float(d.norm()),
                               actual=float(((z+d).bfloat16().float()-z).norm())),v,gate))
    evaluate(model,s,x,a,b,ids,j,cases,conflict,g)
    cases=[]
    for i,k in enumerate(KS,2):
        v=semantic[:k]
        for mode,edit,gate in [("full",full[:k],None),("country",v,None),("mlp",v+reset,None),
                              ("gate",v,clean_gate),("state",v+replay(i,moves["remove"]),None),
                              ("state_random",v+replay(i,moves["random0"]),None),
                              ("state_sham",v+replay(i,past),None)]:
            cases.append((dict(mode=mode,k=k),edit,gate))
    evaluate(model,s,x,a,b,ids,j,cases,group,g)
    cases=[]
    permutation=torch.randperm(len(nrank),generator=torch.Generator().manual_seed(2312+j["source"]))
    for label,order in [("dev",nrank),("random",permutation)]:
        for n in NS:
            chosen=order[:n].to(x.device)
            changes=cache["neurons"][1]-cache["neurons"][0]
            w=model.layers[23].mlp.down_proj.weight
            dv=w[:,chosen].float()@changes[chosen]
            for mode,v in [("restore",remove+replace(M,mlp[1:2]-dv)),
                           ("replay",remove+replace(M,mlp[:1]+dv))]:
                cases.append((dict(selection=label,n=n,mode=mode),v,None))
    evaluate(model,s,x,a,b,ids,j,cases,neurons,g)


def run(model,s,prompts,widths,args,root,status):
    base=args.panel_run
    prev=base.parent/"recovery-9b-20261222T195752Z"
    def load(p,k):
        return json.loads((p/(k+".json")).read_bytes())
    for p,expected in [(prev,"recovery_complete"),(base,"crossed_complete")]:
        if load(p,"status")["status"]!=expected or load(p,"protocol")["revision"]!=load(root,"protocol")["revision"]:
            raise ValueError("Reference mismatch")
    old=load(base,"gate")["rows"]
    panel=load(base,"design")["primary"]
    new=load(prev,"independent")
    atomic_json(root/"design.json",dict(old=old,panel=panel,new=new,ks=KS,ns=NS,
                sites=[B,M,H,J],scores=["country_source","country_donor","answer_source","answer_donor"]))
    names=["mediation","state","conflict","distributed","neurons","audit"]
    with ExitStack() as stack:
        writers=[stack.enter_context(journal(root,k)) for k in names]
        for split in ("dev","test","replication"):
            status(split)
            if split=="dev":
                words=load(base,"words")["words"]
                data=torch.load(base/"crossed_maps.pt",map_location="cpu",weights_only=True)
                bank={k:v.cuda() for k,v in data.items() if isinstance(k,tuple) and k[0]<=24}
                del data
                hs=[]
                ns=[]
            if split=="replication":
                words=load(prev,"design")["words"]
                W=s.model.lm_head.weight.detach()
                u=torch.stack([W[s.tok.encode(" "+w,add_special_tokens=False)].float().mean(0)
                               for w in words])*(1+s.model.model.norm.weight.detach().float())
                data=fit_chunk(model,prompts,u,widths,8)
                bank={k:v.cuda() for k,v in data.items() if k[0]<=24}
                del data
            keys=KEYS|{(l,"h") for l in range(24)}
            rows=new["rows"] if split=="replication" else old
            jobs=new["jobs"] if split=="replication" else [j for j in panel if j["split"]==split]
            with torch.no_grad():
                for step,j in enumerate(jobs,1):
                    a,b=rows[j["source"]],rows[j["donor"]]
                    if not a["ok"] or not b["ok"] or a["split"]!=b["split"]:
                        raise ValueError("Invalid pair")
                    ids,rival=endpoints(s.tok,a,b["answer"],rows)
                    if rival!=b["answer"]:
                        continue
                    idx=[words.index(w) for w in [a["country"],b["country"],a["answer"],b["answer"]]]
                    x=sequence(a)
                    _,_,clean=forward(model,s,x,[[]],keys)
                    _,_,donor=forward(model,s,sequence(b),[[]],keys)
                    if split=="dev":
                        hs.append(head_scores(clean,donor,bank,*idx[:2]))
                        z=last(clean,B)
                        remove=replace(B,z-project(z,axis(bank,B,idx[:2])))
                        _,cache=tap(model,s,x,[[],remove],KEYS)
                        ns.append(neuron_rank(model,cache).abs().cpu())
                    else:
                        other=next(i for i,w in enumerate(words) if i not in idx and
                                   w in {r["country"] for r in rows})
                        analyze(model,s,x,a,b,j,ids,bank,idx,clean,donor,rank,nrank,other,writers)
                    logging.info("%s %d/%d done",split,step,len(jobs))
            if split=="dev":
                scores={t:sum(r[t] for r in hs)/len(hs) for t in hs[0]}
                rank=sorted(scores,key=scores.get,reverse=True)
                importance=torch.stack(ns).mean(0)
                nrank=importance.argsort(descending=True)
                atomic_json(root/"selection.json",dict(heads=rank,scores=[scores[t] for t in rank],
                            neurons=nrank.tolist(),importance=importance.tolist()))
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
