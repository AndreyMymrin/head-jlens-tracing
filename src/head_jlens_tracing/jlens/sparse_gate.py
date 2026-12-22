"""Signed dose, restricted neuron readouts and isolated MLP-to-gate paths."""
from collections import defaultdict
from contextlib import ExitStack
import json
import logging

import torch

from . import mechanism as m

DOSES=(-2,-1.5,-1,-.5,-.25,0,.25,.5,.75,1,1.5,2)
SITES=(m.B,m.M,m.H,m.J)
KEYS={t[:2] for t in SITES}


def pursuit(scores,gram,steps=25):
    """Greedy nonnegative matching pursuit on unit atoms and unit inputs."""
    residual=scores.clone()
    share=scores.new_zeros(len(scores))
    for _ in range(steps):
        val,i=residual.max(1)
        val=val.clamp_min(0)
        share+=val.square()
        residual-=val[:,None]*gram[i]
    return share


def atlas(root,w,axes,words,chosen):
    gen=torch.Generator().manual_seed(2313)
    random=torch.randn(2048,w.size(0),generator=gen).to(w)
    vectors=m.unit(torch.cat([w.T,random]))
    summary={}
    store={}
    for name,a in zip(("pooled","same","future"),axes):
        a=m.unit(a)
        gram=a@a.T
        score=vectors@a.T
        store[name]=score[:w.size(1)].half().cpu()
        for sign in (1,-1):
            share=torch.cat([pursuit(sign*v,gram) for v in score.split(1024)])
            if not share.isfinite().all() or share.max()>1.001:
                raise ValueError("Invalid pursuit")
            values=share[:w.size(1)]
            lo,hi=share[w.size(1):].quantile(w.new_tensor([.01,.99]))
            mask=torch.ones(len(values),dtype=torch.bool,device=w.device)
            mask[chosen]=False
            label=f"{name}_{sign}"
            store[label]=share.cpu()
            summary[label]=dict(random_bounds=[float(lo),float(hi)],
                selected=float(values[chosen].mean()),others=float(values[mask].mean()),
                selected_high=float((values[chosen]>hi).float().mean()),
                others_high=float((values[mask]>hi).float().mean()))
        logging.info("Neuron lens %s complete",name)
    torch.save(store,root/"atlas.pt")
    m.atomic_json(root/"atlas.json",dict(words=words,summary=summary,channels=w.size(1)))


def controls(features,selected):
    """Nearest scalar matches without replacement, excluding the selected channels."""
    result={"top":selected}
    for key,v in features.items():
        dist=(v[selected,None]-v[None]).abs()
        dist[:,selected]=torch.inf
        ids=[]
        for row in dist:
            i=int(row.argmin())
            ids.append(i)
            dist[:,i]=torch.inf
        result[key]=torch.tensor(ids)
    rest=torch.ones(len(v),dtype=torch.bool)
    rest[selected]=False
    pool=torch.where(rest)[0]
    for i in range(3):
        result[f"random{i}"]=pool[torch.randperm(len(pool),
            generator=torch.Generator().manual_seed(2313+i))[:len(selected)]]
    return result


def feature(model,cache):
    norm=model.layers[24].input_layernorm
    w=model.layers[24].linear_attn.in_proj_z.weight.view(32,128,-1)[[23,30]].flatten(0,1).float()
    with torch.enable_grad():
        x=cache["input"][:2].detach().requires_grad_()
        y=m.F.linear(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+norm.eps)*(1+norm.weight.float()),w)
        grad=torch.autograd.grad(y[1]@m.unit((y[1]-y[0]).detach()),x)[0][1]
    weight=model.layers[23].mlp.down_proj.weight
    a=cache["neurons"]
    return torch.stack([a[0].abs(),(a[1]-a[0]).abs(),(grad.to(weight)@weight).float().abs()]).cpu()


def directions(z,y,g,seed):
    a=m.unit(g)[0]
    source=-(z@a)*a
    noise=m.noise(z,seed)
    return dict(source=source,natural=y-z,country=m.project(y-z,g),
                orthogonal=m.unit(noise-m.project(noise,g))*source.norm())


def sweep(model,s,x,j,ids,z,y,g,chosen,write):
    for mode,direction in directions(z,y,g[m.B][:2],2313+j["source"]).items():
        jobs=[m.replace(m.B,z+alpha*direction) for alpha in DOSES]+[[]]*(m.SIZE-len(DOSES))
        acts=[]
        def save(_,args):
            acts.append(args[0][:,-1,chosen].float().clone())
        hook=model.layers[23].mlp.down_proj.register_forward_pre_hook(save)
        try:
            logits,_,data,gate=m.gate_forward(model,s,x,jobs,{},False)
        finally:
            hook.remove()
        margin=m.margin(logits,ids)
        gate_axis=m.unit((gate[DOSES.index(1)]-gate[-1]).flatten())
        for i,alpha in enumerate(DOSES):
            dz=m.last(data,m.B)[i]-m.last(data,m.B)[-1]
            dg=gate[i]-gate[-1]
            write(dict(**j,mode=mode,alpha=alpha,norm=float(dz.norm()),
                delta=float(margin[i]-margin[-1]),clean=float(margin[-1]),
                sham=float(margin[-2]-margin[-1]),gate=float(dg.flatten()@gate_axis),
                gate_norm=dg.norm(dim=-1).tolist(),neurons=(acts[0][i]-acts[0][-1]).tolist(),
                scores=[(g[t]@(m.last(data,t)[i]-m.last(data,t)[-1])).tolist() for t in SITES]))


def paths(model,s,x,a,b,j,ids,g,remove,cache,groups,write):
    w=model.layers[23].mlp.down_proj.weight.float()
    u,v=cache["input"][:2]
    changes=cache["neurons"][1]-cache["neurons"][0]
    hidden=w@changes
    clean,edited=m.gate_value(model,cache["input"][:2])
    cases=[(dict(group="base",mode=k),job,gate) for k,job,gate in [
        ("clean",[],None),("sham",[],clean),("natural",remove,None),
        ("no_m",remove,m.gate_value(model,(v-hidden)[None])[0]),
        ("clamp",remove,clean),("recompute",remove,edited)]]
    for name,ids_n in [("all",None),*groups.items()]:
        dv=hidden if ids_n is None else w[:,ids_n]@changes[ids_n]
        # Hold the residual and recurrent computation fixed except for the gate branch.
        minus,plus,isolated=m.gate_value(model,torch.stack([v-dv,v-hidden+dv,u+dv]))
        for k,job,gate in [("exclude",remove,minus),("replay",remove,plus),("alone",[],isolated)]:
            cases.append((dict(group=name,mode=k,norm=float(dv.norm())),job,gate))
    m.evaluate(model,s,x,a,b,ids,j,cases,write,g)

def design(x):
    return {"linear":x[:,None],"piecewise":torch.stack([x,x.abs()],1),
            "cubic":torch.stack([x,x.square(),x**3],1)}


def fit_report(root):
    groups=defaultdict(list)
    for line in (root/"dose.jsonl").read_text().splitlines():
        r=json.loads(line)
        b,m0,h,j=[a[1]-a[0] for a in r["scores"]]
        groups[r["mode"],r["split"],r["rel"]].append(
            [r["alpha"],b,m0,h,j,(h+j)/2,r["gate"],r["delta"]])
    report={}
    for (mode,split,rel),values in groups.items():
        if split=="dev":
            continue
        train=torch.tensor(groups[mode,"dev","capital"],dtype=torch.float64)
        test=torch.tensor(values,dtype=torch.float64)
        key=f"{mode}_{split}_{rel}"
        report[key]={}
        for name,mat in design(train[:,0]).items():
            X=design(test[:,0])[name]
            for sample,mask in [("all",train[:,0].abs()<=2),("small",train[:,0].abs()<=.5)]:
                if sample=="small" and name!="linear":
                    continue
                beta=torch.linalg.lstsq(mat[mask],train[mask,1:]).solution
                err=X@beta-test[:,1:]
                report[key][name+"_"+sample]=dict(beta=beta.tolist(),
                    rmse=err.square().mean(0).sqrt().tolist(),
                    large_rmse=err[test[:,0].abs()>=1].square().mean(0).sqrt().tolist())
    m.atomic_json(root/"fits.json",dict(outputs=["B","M","H","J","mean_HJ","gate","margin"],fits=report))


def run(model,s,prompts,widths,args,root,status):
    base=args.panel_run
    prev=base.parent/"recovery-9b-20261222T195752Z"
    ref=base.parent/"mechanism-9b-20261222T205034Z"
    def load(p,k):
        return json.loads((p/(k+".json")).read_bytes())
    for p,label in [(base,"crossed"),(prev,"recovery"),(ref,"mechanism")]:
        if (load(p,"status")["status"]!=label+"_complete" or
                load(p,"protocol")["revision"]!=load(root,"protocol")["revision"]):
            raise ValueError("Reference mismatch")
    old=load(base,"gate")["rows"]
    panel=load(base,"design")["primary"]
    new=load(prev,"independent")
    chosen=torch.tensor(load(ref,"selection")["neurons"][:128])
    w=model.layers[23].mlp.down_proj.weight.detach().float()
    if len(set(chosen.tolist()))!=128 or w.size(1)!=12288:
        raise ValueError("Unexpected ranking")
    words=load(base,"words")["words"]
    data=torch.load(base/"crossed_maps.pt",map_location="cpu",weights_only=True)
    bank={k:data[k].cuda() for k in KEYS}
    del data
    status("atlas")
    with torch.no_grad():
        atlas(root,w,bank[m.M[:2]][:,:,0],words,chosen)
    m.atomic_json(root/"design.json",dict(old=old,panel=panel,new=new,doses=DOSES,sites=SITES,
        scores=["country_source","country_donor","answer_source","answer_donor"]))
    feats=[]
    with ExitStack() as stack:
        dose=stack.enter_context(m.journal(root,"dose"))
        path=stack.enter_context(m.journal(root,"path"))
        for split in ("dev","test","replication"):
            status(split)
            if split=="replication":
                words=load(prev,"design")["words"]
                W=s.model.lm_head.weight.detach()
                u=torch.stack([W[s.tok.encode(" "+word,add_special_tokens=False)].float().mean(0)
                               for word in words])*(1+s.model.model.norm.weight.detach().float())
                data=m.fit_chunk(model,prompts,u,widths,8)
                bank={k:data[k].cuda() for k in KEYS}
                del data
            rows=new["rows"] if split=="replication" else old
            jobs=new["jobs"] if split=="replication" else [j for j in panel if j["split"]==split]
            with torch.no_grad():
                for step,j in enumerate(jobs,1):
                    a,b=rows[j["source"]],rows[j["donor"]]
                    if not a["ok"] or not b["ok"] or a["split"]!=b["split"]:
                        raise ValueError("Invalid pair")
                    ids,rival=m.endpoints(s.tok,a,b["answer"],rows)
                    if rival!=b["answer"]:
                        continue
                    idx=[words.index(q) for q in [a["country"],b["country"],a["answer"],b["answer"]]]
                    g={t:m.axis(bank,t,idx) for t in SITES}
                    x=m.sequence(a)
                    _,_,clean=m.forward(model,s,x,[[]],KEYS)
                    _,_,donor=m.forward(model,s,m.sequence(b),[[]],KEYS)
                    z,y=m.last(clean,m.B),m.last(donor,m.B)
                    remove=m.replace(m.B,z-m.project(z,g[m.B][:2]))
                    _,cache=m.tap(model,s,x,[[],remove]+[[]]*16,KEYS)
                    sweep(model,s,x,j,ids,z,y,g,chosen,dose)
                    if split=="dev":
                        feats.append(feature(model,cache))
                    else:
                        paths(model,s,x,a,b,j,ids,g,remove,cache,groups,path)
                    logging.info("%s %d/%d done",split,step,len(jobs))
            if split=="dev":
                features=dict(zip(("activation","change","gradient"),torch.stack(feats).mean(0)))
                features["weight"]=w.norm(dim=0).cpu()
                groups=controls(features,chosen)
                m.atomic_json(root/"groups.json",dict(groups={k:v.tolist() for k,v in groups.items()},
                    features={k:v.tolist() for k,v in features.items()},n=len(feats)))
    fit_report(root)
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
