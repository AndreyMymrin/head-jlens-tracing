"""Token-resolved value routes, opposition and downstream cooperation."""
from collections import defaultdict
from contextlib import ExitStack
import json
import logging
import torch
import torch.nn.functional as F

from .cooperate import (A,B,align,axes_for,components,digest,endpoints,forward,journal,labels,last,
                        margin,project,replace,residual_write,select_sites,sequence,union,atomic_json)
from .crossed_data import correct

OPP = [(23,"m",0),(24,"h",23),(24,"h",30)]
CTRL = [(24,"m",0),(24,"h",26),(24,"h",2)]
N = 16


def chunks(items,n=N):
    for i in range(0,len(items),n):
        part = items[i:i+n]
        yield part,[v for _,v in part]+[[] for _ in range(n-len(part))]


def decompose(q,k,v,gate,scale):
    scores = (k*q[:,None]).sum(-1)*scale
    w = scores.softmax(-1)
    g = gate.sigmoid()
    def read(i,j,h):
        return (w[i]@v[j])*g[h]
    base = read(0,0,0)
    parts = w[0,:,None]*(v[1]-v[0])*g[0]
    routes = dict(full=read(1,1,1),v=read(0,1,0),no_v=read(1,0,1),
                  qk=read(1,0,0),gate=read(0,0,1),sham=base)
    return scores,w,parts,{key:z-base for key,z in routes.items()}


def capture(model,s,x,delta):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    block = model.layers[23]
    att = block.self_attn
    data = {}
    def before(_,args):
        z=args[0].clone()
        z[1]=(z[1].float()+delta).to(z)
        return (z,*args[1:])
    def rope(_,args,kwargs):
        data["rope"]=kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
    def save(key):
        def hook(_,args,out):
            data[key]=out.clone()
        return hook
    with ExitStack() as stack:
        stack.callback(block.input_layernorm.register_forward_pre_hook(before).remove)
        stack.callback(att.register_forward_pre_hook(rope,with_kwargs=True).remove)
        for key in ("q_norm","k_norm","v_proj","q_proj"):
            stack.callback(getattr(att,key).register_forward_hook(save(key)).remove)
        _,_,rec=forward(model,s,x,[[],[]],[B[:2]])
    q,k=apply_rotary_pos_emb(data["q_norm"].transpose(1,2),data["k_norm"].transpose(1,2),*data["rope"])
    h=B[2]
    kv=h*k.size(1)//q.size(1)
    v=data["v_proj"].reshape(2,x.size(1),k.size(1),-1)[:,:,kv].float()
    gate=data["q_proj"].reshape(2,x.size(1),q.size(1),2,-1)[:,-1,h,1].float()
    args=(q[:,h,-1].float(),k[:,kv].float(),v,gate)
    scores,w,parts,routes=decompose(*args,att.scaling)
    low=decompose(*(t.bfloat16() for t in args),att.scaling)[-1]
    real=last(rec,B)
    err=lambda z:float((z-routes["full"]).norm())
    audit=dict(native_error=err(real[1]-real[0]),bf16_error=err(low["full"].float()),
               full_norm=float(routes["full"].norm()),sum_error=float((parts.sum(0)-routes["v"]).norm()))
    if audit["sum_error"]>1e-4*(1+float(routes["v"].norm())):
        raise ValueError("Value reconstruction failed")
    return scores,w,parts,routes,audit,v


def contrast(g):
    a,b=F.normalize(g,dim=-1)
    return b-a


def value_jobs(model,s,x,a,delta,z,axis):
    scores,w,parts,routes,audit,v=capture(model,s,x,delta)
    sem=parts@contrast(axis)
    jobs=[(dict(mode=k),replace(B,z+d)) for k,d in routes.items()]
    for i in range(len(parts)):
        meta=dict(index=i,token=s.tok.decode([a["ids"][i]]),
                  groups=[k for k,p in a["groups"].items() if i in p],
                  qk=float(scores[0,i]),attention=float(w[0,i]),value=float(v[0,i].norm()),
                  dv=float((v[1,i]-v[0,i]).norm()),semantic=float(sem[i]))
        for mode,d in [("only",parts[i]),("leave_out",routes["v"]-parts[i])]:
            jobs.append((dict(meta,mode=mode),replace(B,z+d)))
    for key,metric in dict(semantic=sem.abs(),attention=w[0],value=v[0].norm(dim=-1)).items():
        for n in (1,3):
            idx=metric.topk(n).indices
            d=parts[idx].sum(0)
            for mode,u in [("top",d),("exclude",routes["v"]-d)]:
                jobs.append((dict(mode=f"{mode}_{key}_{n}",indices=idx.tolist()),replace(B,z+u)))
    return jobs,audit


def reset_group(clean,group):
    return [edit for t in group for edit in replace(t,last(clean,t))]


def evaluate(model,s,x,ids,a,j,jobs,write,generate=False):
    for part,pack in chunks(jobs):
        pred,raw,rec=forward(model,s,x,pack+[[],[]],[B[:2]],generate=generate)
        m=margin(pred,ids)
        if not torch.isfinite(m).all():
            raise ValueError("Nonfinite margin")
        for i,(meta,_) in enumerate(part):
            r=dict(**j,**meta,delta=float(m[i]-m[-1]),clean=float(m[-1]),sham=float(m[-2]-m[-1]))
            if generate:
                r.update(raw=raw[i],baseline=raw[-1],clean_ok=correct(raw[-1],a["answer"]),
                         source_hit=correct(raw[i],a["answer"]),target_hit=correct(raw[i],j["target"]))
            write(r)


def conditions(z,sent,donor,axis,seed):
    g=F.normalize(axis,dim=-1)
    coeff=z@torch.linalg.pinv(g)
    d=project(sent-z,g)
    noise=torch.randn(z.shape,generator=torch.Generator().manual_seed(seed)).to(z)
    return dict(country=z+d,swap=z+(coeff.flip(-1)-coeff)@g,remove=z-project(z,g),
                full=donor,zero=torch.zeros_like(z),noise=z+F.normalize(noise,dim=-1)*d.norm(),
                sham=z)


def opposition(model,s,x,ids,j,edits,bank,idx,write):
    sites=OPP+CTRL
    keys={t[:2] for t in sites}
    items=list(edits.items())
    _,pack=next(chunks(items))
    _,_,data=forward(model,s,x,pack+[[],[]],keys)
    variants=[]
    for i,(mode,edit) in enumerate(items):
        for group in [[t] for t in sites]+[OPP,CTRL,OPP[1:]]:
            reset=[]
            responses=[]
            for t in group:
                z=last(data,t)
                reset+=replace(t,z[-1:])
                g=F.normalize(axes_for(bank,idx,t)[1:],dim=-1)
                responses.append(((g@(z[i]-z[-1]))).tolist())
            variants.append((dict(mode=mode,sites=group,response=responses),edit+reset))
    for part,pack in chunks(variants,8):
        bases=[edits[r["mode"]] for r,_ in part]+[[]]*(8-len(part))
        pred,_,_=forward(model,s,x,pack+bases+[[],[]])
        m=margin(pred,ids)
        for i,(meta,_) in enumerate(part):
            write(dict(**j,**meta,removed=float(m[i+8]-m[i]),delta=float(m[i+8]-m[-1]),
                       sham=float(m[-2]-m[-1])))


def scan(model,s,x,ids,j,clean,sent,inject,groups,write):
    reset=replace(B,last(clean,B))
    items=[]
    for group in groups:
        changes=[(t,list(range(x.size(1))),sent[t[:2]][0,:,t[2]]) for t in group]
        items.append((group,changes))
    for part,pack in chunks(items,8):
        jobs=[v+u for v in pack for u in (reset,inject)]
        pred,_,_=forward(model,s,x,jobs+[reset,inject])
        m=margin(pred,ids)
        for i,(group,_) in enumerate(part):
            write(dict(**j,sites=group,baseline=float(m[-1]-m[-2]),
                       joint=float(m[2*i+1]-m[2*i]),
                       interaction=float(m[2*i+1]-m[2*i]-m[-1]+m[-2])))


@torch.no_grad()
def run(model,s,args,root,status):
    base=args.panel_run
    def read(name):
        return json.loads((base/(name+".json")).read_bytes())
    if read("status")["status"]!="crossed_complete" or read("protocol")["revision"]!=json.loads(
            (root/"protocol.json").read_bytes())["revision"]:
        raise ValueError("Invalid reference")
    path=base/"crossed_maps.pt"
    data=torch.load(path,map_location="cpu",weights_only=True)
    bank={(l,k):data[l,k].cuda() for l in range(32) for k in ("h","m")}
    del data
    words=read("words")["words"]
    rows=read("gate")["rows"]
    panel=read("design")["primary"]
    sites=[t for t in components(bank) if t[:2]>A[:2] and t!=B]
    atomic_json(root/"design.json",dict(rows=rows,panel=panel,sites=sites,maps=digest(path),
                                      batch=N+2,opposition=OPP,control=CTRL))
    scores=defaultdict(float)
    with ExitStack() as stack:
        val,gen,opp,coop,audit=[stack.enter_context(journal(root,k)) for k in
            ("values","generation","opposition","partners","audit")]
        for split in ("dev","test"):
            status(split)
            jobs=[r for r in panel if r["split"]==split]
            for n,j in enumerate(jobs,1):
                a,b=rows[j["source"]],rows[j["donor"]]
                if not (a["ok"] and b["ok"] and a["split"]==b["split"]==split):
                    raise ValueError("Invalid gate")
                ids,rival=endpoints(s.tok,a,j["target"],rows)
                if rival!=j["target"]:
                    logging.info("Skipped %s",j["country"])
                    continue
                x=sequence(a)
                idx=[words.index(w) for w in labels(a,b,j["target"])]
                axis=axes_for(bank,idx,B)[1]
                order=align(a,b)
                if min(order)<0:
                    raise ValueError("Alignment")
                _,_,clean=forward(model,s,x,[[]],bank)
                _,_,donor=forward(model,s,sequence(b),[[]],bank)
                y=donor[A[:2]][0,order,A[2]]
                patch=[(A,list(range(len(order))),y)]
                _,_,sent=forward(model,s,x,[patch],bank)
                delta=residual_write(model,A,y.float()-clean[A[:2]][0,:,A[2]].float())
                z=last(clean,B)
                items,check=value_jobs(model,s,x,a,delta,z,axis)
                audit(dict(**j,**check))
                evaluate(model,s,x,ids,a,j,items,val)
                edits={k:replace(B,v) for k,v in conditions(z,last(sent,B),last(donor,B),axis,
                                                            2212+j["source"]).items()}
                opposition(model,s,x,ids,j,edits,bank,idx,opp)
                rev=dict(j,source=b["id"],donor=a["id"],target=a["answer"],country=b["country"])
                swap=conditions(last(donor,B),z,z,axis.flip(0),0)["swap"]
                opposition(model,s,sequence(b),ids[::-1],rev,{"reverse_swap":replace(B,swap)},bank,idx,opp)
                trials=items[:6]+[(dict(mode="B_"+k),v) for k,v in edits.items()]
                for group,key in [(OPP,"opp"),(CTRL,"ctrl")]:
                    trials.append((dict(mode="reset_"+key),edits["country"]+
                                   reset_group(clean,group)))
                trials.append((dict(mode="sender"),patch))
                evaluate(model,s,x,ids,a,j,trials,gen,True)
                def save(r):
                    if split=="dev":
                        scores[r["sites"][0]]+=r["interaction"]
                    coop(r)
                scan(model,s,x,ids,j,clean,sent,edits["country"],
                     [[t] for t in sites] if split=="dev" else frozen,save)
                logging.info("%s %d/%d done",split,n,len(jobs))
            if split=="dev":
                if not scores:
                    raise ValueError("Empty development panel")
                selected=select_sites({"interaction":scores},sites)
                frozen=[[t] for t in union(selected)]
                for side in [selected[:5],selected[-5:]]:
                    for size in (2,5):
                        subset=side[:size] if side==selected[:5] else side[-size:]
                        frozen.append([r["site"] for r in subset])
                        frozen.append(sorted({r["control"] for r in subset if r["control"]}))
                atomic_json(root/"selection.json",dict(selected=selected,groups=frozen))
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
