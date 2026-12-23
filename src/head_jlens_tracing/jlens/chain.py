"""Frozen serial paths, clean local derivatives and matched sender edits."""
from contextlib import ExitStack
import json
import logging

import torch

from . import chain_data, mechanism as m
from .universal import capture, mixer

B,M,H,J=m.B,m.M,m.H,m.J
R=(29,"h",23)
L=(23,"h",0)
SITES=(B,M,H,J,R,L,(28,"h",12),(30,"h",20),(31,"h",12),(29,"h",9),(30,"h",25))
KEYS={t[:2] for t in SITES}
PAIRS={"class":(SITES[9],SITES[10]),"legs":(SITES[7],SITES[8]),"locker":(L,SITES[6])}


def pooled(model,s,prompts,widths,words):
    W=s.model.lm_head.weight.detach()
    u=torch.stack([W[s.tok.encode(" "+word,add_special_tokens=False)].float().mean(0)
                   for word in words])*(1+s.model.model.norm.weight.detach().float())
    keys=sorted(KEYS)
    acc=u.new_zeros(len(keys),len(u),u.size(1))
    for n,x in enumerate(prompts):
        data=capture(model,x[:,:49].expand(8,-1))
        target=data["B",31][:,16:48].float()
        src=[data["A" if k=="h" else "B",l] for l,k in keys]
        for i in range(0,len(words),8):
            part=u[i:i+8]
            seed=torch.zeros_like(target)
            seed[:len(part)]=part[:,None]
            grads=torch.autograd.grad(target,src,seed,retain_graph=i+8<len(words))
            for j,g in enumerate(grads):
                acc[j,i:i+8]+=g[:len(part),16:48].float().mean(1)/len(prompts)
        del data,target,src
        logging.info("Pooled VJP %d/%d",n+1,len(prompts))
    result={}
    for (l,k),a in zip(keys,acc):
        proj,kind=mixer(model.layers[l])
        z=(a@proj.weight.detach().float()).reshape(len(words),-1,widths[kind]) if k=="h" else a[:,None]
        if not z.isfinite().all():
            raise ValueError("Invalid maps")
        result[l,k]=m.unit(z)
    return result


def control(model,x,axes):
    # Derivative through every route from the final L23 channel to each L24 readout.
    with torch.enable_grad():
        data=capture(model,x,True)
        a=data["neurons",23]
        z=data["z",24][0,-1].reshape(32,-1).float()
        out=[]
        for t in (H,J):
            score=z[t[2]]@(axes[t][1]-axes[t][0])
            out.append(torch.autograd.grad(score,a,retain_graph=t==H)[0][0,-1].detach().float())
    return torch.stack(out)


def quadrants(content,grad,n=64):
    # Extreme marginal ranks, fixed size, per prompt.
    def ranks(v):
        return v.abs().argsort(stable=True).argsort().float()/len(v)
    c,k=ranks(content),ranks(grad)
    out={}
    for name,u,v in [("both",c,k),("content",c,1-k),("control",1-c,k),("low",1-c,1-k)]:
        out[name]=torch.minimum(u,v).topk(n).indices
    if len(torch.cat(list(out.values())).unique())!=4*n:
        raise ValueError("Overlapping quadrants")
    return out


def likelihood(logits,answers):
    # Interleaved source and donor teacher-forced continuations, without EOS.
    lp=logits.float().log_softmax(-1)
    result=[]
    for i,answer in enumerate(answers):
        result.append(lp[i::2,range(len(answer)),answer].sum(1))
    return torch.stack(result,1)


def evaluate(model,s,x,answers,axes,cases,j,write):
    pos=x.size(1)-1
    length=max(map(len,answers))
    seq=[a[:-1]+[s.tok.eos_token_id]*(length-len(a)) for a in answers]
    for start in range(0,len(cases),12):
        batch=cases[start:start+12]+[("clean",{},None)]*2
        n=len(batch)
        ids=torch.cat([x.expand(2*n,-1),x.new_tensor(seq).repeat(n,1)],1)
        seen={}
        def before(key):
            def hook(_,args):
                raw=args[0]
                z=raw.clone().reshape(n,2,raw.size(1),16 if key[0]%4==3 else 32,-1)
                for i,(_,edits,_) in enumerate(batch):
                    for t,v in edits.items():
                        if t[:2]==key:
                            z[i,:,slice(0,pos+1) if v.ndim==2 else pos,t[2]]=v.to(z)
                for t in SITES:
                    if t[:2]==key:
                        seen[t]=z[:,0,pos,t[2]].float().clone()
                return (z.reshape_as(raw),*args[1:])
            return hook
        def mlp(_,args,y):
            z=y.clone().reshape(n,2,y.size(1),-1)
            for i,(_,edits,_) in enumerate(batch):
                if M in edits:
                    z[i,:,pos]=edits[M].to(z)
            seen[M]=z[:,0,pos].float().clone()
            return z.reshape_as(y)
        def gate(_,args,y):
            z=y.clone().reshape(n,2,y.size(1),32,-1)
            for i,(_,_,v) in enumerate(batch):
                if v is not None:
                    for h,value in v.items():
                        z[i,:,pos,h]=value.to(z)
            return z.reshape_as(y)
        with ExitStack() as stack:
            for l,k in KEYS | {t[:2] for _,e,_ in batch for t in e}:
                if k=="h":
                    handle=mixer(model.layers[l])[0].register_forward_pre_hook(before((l,k)))
                else:
                    handle=model.layers[l].mlp.register_forward_hook(mlp)
                stack.callback(handle.remove)
            stack.callback(model.layers[24].linear_attn.in_proj_z.register_forward_hook(gate).remove)
            logits=s.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                           logits_to_keep=length).logits
        ll=likelihood(logits,answers)
        ratio=ll[:,1]-ll[:,0]
        margin=logits[::2,0,answers[1][0]].float()-logits[::2,0,answers[0][0]].float()
        scores=torch.stack([(seen[t]-seen[t][-1])@axes[t].T for t in SITES],1)
        for i,(name,_,_) in enumerate(batch[:-2]):
            write(dict(**j,mode=name,delta=float(ratio[i]-ratio[-1]),ll=ll[i].tolist(),
                       clean=ll[-1].tolist(),margin=float(margin[i]-margin[-1]),
                       sham=float(ratio[-2]-ratio[-1]),scores=scores[i].tolist()))

def matched(z,g,amount):
    direction=g[1]-g[0]
    return z+amount*direction/direction.square().sum().clamp_min(1e-8)


def trial(model,s,a,b,j,words,bank,top,writers):
    write,detail=writers
    idx=[words.index(r[k]) for k in ("country","answer") for r in (a,b)]
    axes={t:bank[t[:2]][idx,t[2]] for t in SITES}
    x=m.sequence(a)
    answers=[s.tok.encode(r["answer"],add_special_tokens=False) for r in (a,b)]
    _,_,base=m.forward(model,s,x,[[]],KEYS)
    z={t:m.last(base,t)[0] for t in SITES}
    remove=z[B]-m.project(z[B],axes[B][:2])
    sender,receiver=PAIRS.get(j["rel"],(J,R))
    sources=list(dict.fromkeys([B,L,sender]))
    calibrated={t:matched(z[t],axes[t],1.) for t in sources}
    pack=[[],m.replace(B,remove)]+[m.replace(t,v) for t,v in calibrated.items()]
    rec,cache=m.tap(model,s,x,pack+[[]]*(m.SIZE-len(pack)),KEYS)
    clean={t:m.last(rec,t)[0] for t in SITES}
    w=model.layers[23].mlp.down_proj.weight.float()
    u,v=cache["input"][:2]
    act=cache["neurons"]
    da=act[1]-act[0]
    dm=w@da
    dv=w[:,top]@da[top]
    g0,g1,no,only=m.gate_value(model,torch.stack([u,v,v-dm,v-dm+dv]))
    def gates(value,heads=(23,30)):
        return {h:value[i] for i,h in enumerate((23,30)) if h in heads}
    cases=[]
    def add(name,edits,gate=None):
        cases.append((name,edits,gate))
    rdata=rec[R[:2]][:2,-1].float()
    norms=(rdata[1]-rdata[0]).norm(dim=-1)
    ctrl=int((norms-norms[R[2]]).abs().masked_fill(torch.arange(32,device=x.device)==R[2],torch.inf).argmin())
    ct=(29,"h",ctrl)
    restore={R:clean[R]}
    other={ct:rdata[0,ctrl]}
    natural={B:remove}
    reset=m.last(rec,M)[1]-dv
    for name,e,gate in [("native",natural,None),("reset128",{**natural,M:reset},None),
                        ("no_m",natural,gates(no)),("replay",natural,gates(only)),
                        ("only23",natural,gates(torch.stack([only[0],no[1]]))),
                        ("only30",natural,gates(torch.stack([no[0],only[1]]))),
                        ("restore23",{**natural,H:clean[H]},None),
                        ("restore30",{**natural,J:clean[J]},None),
                        ("restore_both",{**natural,H:clean[H],J:clean[J]},None)]:
        add(name,e,gate)
        add(name+"_R",{**e,**restore},gate)
        add(name+"_ctrl",{**e,**other},gate)
    for name,heads in [("23",(23,)),("30",(30,)),("both",(23,30))]:
        add("gate_reset"+name,natural,gates(g0,heads))
        add("gate_inject"+name,{},gates(g1,heads))
        add("ablate"+name,{t:torch.zeros_like(z[t]) for t in (H,J) if t[2] in heads})
    add("recompute",natural,gates(g1))
    add("clean_recompute",{},gates(g0))
    # Forward replay of the sender-induced sparse MLP change on the clean background.
    for name,gate in [("serial0",gates(g0)),("serial128",gates(m.gate_value(model,(u+dv)[None])[0]))]:
        add(name,{},gate)
        add(name+"_R",restore,gate)
        add(name+"_30",{J:clean[J]},gate)
    for i,t in enumerate(sources,2):
        label=f"sender{t[0]}h{t[2]}"
        e={t:calibrated[t]}
        add(label,e)
        if t[0]<24:
            shift=w[:,top]@(act[i,top]-act[0,top])
            gate=m.gate_value(model,(cache["input"][i]-shift)[None])[0]
            add(label+"_exclude",e,gates(gate))
            add(label+"_freeze",e,gates(g0))
        add(label+"_receiver",{**e,receiver:clean[receiver]})
    add("sender_native",{sender:z[sender]-m.project(z[sender],axes[sender][:2])})
    grad=control(model,x,axes)
    content=(axes[M][1]-axes[M][0])@w
    k=grad.mean(0)
    groups=quadrants(content,k)
    for label,channels in groups.items():
        vec=w[:,channels]@da[channels]
        add(label+"_restore",{**natural,M:m.last(rec,M)[1]-vec})
        add(label+"_replay",{**natural,M:clean[M]+vec})
        add(label+"_gate",natural,gates(m.gate_value(model,(v-dm+vec)[None])[0]))
    add("reset_all",{**natural,M:clean[M]})
    add("clean",{})
    # Directional derivative check in the joint control direction.
    step=w@m.unit(k)
    for sign in (-1,1):
        add("fd"+str(sign),{M:clean[M]+sign*.25*step})
    detail(dict(**j,ctrl=ctrl,sender=sender,receiver=receiver,expected=len(cases),
                fd_expected=float(k.norm()),channels={name:ids.tolist() for name,ids in groups.items()},
                pred={name:dict(content=float(content[ids]@da[ids]),control=float(k[ids]@da[ids]))
                      for name,ids in groups.items()}))
    evaluate(model,s,x,answers,axes,cases,j,write)
    return torch.stack([content,grad[0],grad[1],da]).cpu()


def run(model,s,prompts,widths,args,root,status):
    ref=args.panel_run.parent/"transport-9b-20261222T214234Z"
    def load(p,k):
        return json.loads((p/(k+".json")).read_bytes())
    if load(ref,"status")["status"]!="transport_complete" or load(ref,"protocol")["revision"]!=load(root,"protocol")["revision"]:
        raise ValueError("Reference mismatch")
    top=torch.tensor(load(ref,"groups")["top"],device="cuda")
    if len(top.unique())!=128:
        raise ValueError("Invalid frozen set")
    status("behavior")
    rows,jobs=chain_data.prepare(s,root)
    words=sorted({rows[j[p]][k] for j in jobs for p in ("source","donor") for k in ("country","answer")})
    m.atomic_json(root/"design.json",dict(sites=SITES,top=top.tolist(),words=words,
        scores=["source_intermediate","donor_intermediate","source_answer","donor_answer"]))
    if not jobs:
        raise ValueError("No qualified families")
    status("fit")
    bank=pooled(model,s,prompts,widths,words)
    status("tracing")
    vectors=[]
    with torch.no_grad(),m.journal(root,"effects") as write,m.journal(root,"channels") as detail:
        for i,j in enumerate(jobs,1):
            vectors.append(trial(model,s,rows[j["source"]],rows[j["donor"]],j,words,bank,top,(write,detail)))
            logging.info("Trace %d/%d %s pair %d",i,len(jobs),j["rel"],j["pair"])
    torch.save(torch.stack(vectors),root/"derivatives.pt")
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
