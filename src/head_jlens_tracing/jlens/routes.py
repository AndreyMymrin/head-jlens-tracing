"""Cross-position sender tracing, global response and frozen complement tests."""
from collections import defaultdict
from contextlib import ExitStack
import json
import logging
import random

import torch

from . import chain, chain_data, mechanism as m, value_audit as va
from .crossed_fit import fit_chunk
from .factual import TOP
from .universal import capture, mixer

A,B,H,J=va.A,m.B,m.H,m.J
SEND=(A,B,chain.L,H,J)
K=(16,32,64,128,256,448,672)
KEYS=[(l,k) for l in range(32) for k in ("h","m")]
HEADS=[(l,h) for l in range(32) for h in range(16 if l%4==3 else 32)]
SITES=[(*key,h) for key in KEYS for h in range(1 if key[1]=="m" else 16 if key[0]%4==3 else 32)]
GROUPS=("subject","relation","question","chat","boundary")


def positions(s,r):
    text,_=chain_data.encode_prompt(s.tok,r["question"],s.style)
    tok=s.tok(text,add_special_tokens=s.style=="completion",return_offsets_mapping=True)
    if tok.input_ids!=r["ids"]:
        raise ValueError("Token mismatch")
    q=r["question"]
    start=text.index(q)
    if r["rel"]=="locker":
        # Names also occur in the facts. Use the last queried name.
        subject=max(("Alice","Bob","Eve","Frank"),key=q.rfind)
        relation="color"
    elif r["rel"]=="legs":
        subject=q.split("does the " if "does the " in q else "legs of the ",1)[1].split(" have?")[0].split(". Reply")[0]
        relation="legs"
    elif r["rel"]=="class":
        subject=q.split(" the ")[-1].split(" warm-")[0] if "includes" in q else q.split("containing the ")[-1].split(" warm-")[0]
        if "Consider" in q:
            subject=q.split(" of a ")[-1].split(".")[0]
        relation="class"
    else:
        subject=q.split("containing ")[1].removeprefix("the city of ").split(".")[0]
        relation="capital" if r["rel"]=="fresh" else r["rel"]
    bounds=[]
    for word in (subject,relation):
        left=start+(q.index(word) if word=="legs" else q.rindex(word))
        bounds.append((left,left+len(word)))
    groups={k:[] for k in GROUPS}
    for i,(l,h) in enumerate(tok.offset_mapping):
        if i==len(r["ids"])-1:
            groups["boundary"].append(i)
        elif l>=start+len(q):
            groups["chat"].append(i)
        elif h>start:
            name=next((k for k,(a,b) in zip(GROUPS,bounds) if l<b and h>a),"question")
            groups[name].append(i)
    return groups


def mapped(a,b):
    ids=list(range(len(a["ids"])))
    for key,src in a["groups"].items():
        dst=b["groups"][key]
        for j,i in enumerate(src):
            ids[i]=dst[((j+1)*len(dst)-1)//len(src)] if dst else -1
    return [min(i,len(b["ids"])-1) for i in ids]


def ranking(semantic,attribution):
    primary=[HEADS[i] for i in semantic.argsort(descending=True).tolist()]
    frozen=TOP+[t for t in primary if t not in TOP]
    result=dict(frozen=frozen,semantic=primary,attribution=[HEADS[i] for i in attribution.argsort(descending=True).tolist()])
    for seed in range(3):
        rng=random.Random(2316+seed)
        layers={l:[t for t in HEADS if t[0]==l] for l in range(32)}
        for v in layers.values():
            rng.shuffle(v)
        result["random"+str(seed)]=[layers[l].pop() for l,h in frozen]
    return result


def masks(rank):
    order=torch.tensor([HEADS.index(t) for t in rank]).argsort()
    return [order<k for k in K]+[order>=16]


def prune(model,s,x,a,b,ranks,j,write):
    cases=[(label,k,v) for label,rank in ranks.items()
           for k,v in zip((*K,"delete16"),masks(rank))]
    prune_cases(model,s,x,a,b,cases,j,write)


def prune_cases(model,s,x,a,b,cases,j,write):
    for start in range(0,len(cases),12):
        batch=cases[start:start+12]+[("clean",896,torch.ones(896,dtype=torch.bool))]
        mask=torch.stack([v for _,_,v in batch]).to(x.device)
        seen=set()
        def bind(l,part):
            def hook(_,args):
                if l in seen:
                    return
                seen.add(l)
                z=args[0]
                out=z.reshape(len(batch),z.size(1),part.size(1),-1)*part[:,None,:,None]
                return (out.reshape_as(z),*args[1:])
            return hook
        with ExitStack() as stack:
            offset=0
            for l,block in enumerate(model.layers):
                n=16 if l%4==3 else 32
                stack.callback(mixer(block)[0].register_forward_pre_hook(bind(l,mask[:,offset:offset+n])).remove)
                offset+=n
            _,raw,_=m.forward(model,s,x,[[]]*len(batch),generate=True)
        for i,(label,k,_) in enumerate(batch):
            write(dict(**j,ranking=label,k=k,raw=raw[i],correct=chain_data.hit(raw[i],a),
                       donor_hit=chain_data.hit(raw[i],b),baseline=raw[-1],clean_ok=chain_data.hit(raw[-1],a)))


def z(data,t):
    return data[t[:2]][0,:,t[2]].float()


def upstream(model,s,x,a,b,j,clean,delta,axes,top,write):
    diff=delta[A]
    edits=[("full",diff),("country",m.project(diff,axes[A][:2])),
           ("random",m.noise(diff.flatten(),301+j["pair"]).reshape_as(diff)*diff.norm())]
    _,_,_,routes,audit,_=va.capture(model,s,x,va.residual_write(model,A,diff))
    cases=[]
    jobs=[[]]+[[(A,list(range(len(v))),z(clean,A)+v)] for _,v in edits]+[m.replace(B,z(clean,B)[-1:]+routes["v"])]
    rec,cache=m.tap(model,s,x,jobs+[[]]*(18-len(jobs)),chain.KEYS)
    w=model.layers[23].mlp.down_proj.weight.float()
    for i,name in enumerate(["full","country","random","value"],1):
        base={A:z(clean,A)+edits[i-1][1]} if i<4 else {B:z(clean,B)[-1]+routes["v"]}
        dv=w[:,top]@(cache["neurons"][i,top]-cache["neurons"][0,top])
        for mode,reset in [("native",{}),("B",{B:z(clean,B)[-1]}),
                           ("mlp",{m.M:m.last(rec,m.M)[i]-dv}),
                           ("H",{H:z(clean,H)[-1]}),("J",{J:z(clean,J)[-1]}),
                           ("HJ",{t:z(clean,t)[-1] for t in [H,J]})]:
            cases.append((name+"_"+mode,{**base,**reset},None))
    answers=[s.tok.encode(r["answer"],add_special_tokens=False) for r in (a,b)]
    chain.evaluate(model,s,x,answers,axes,cases,dict(**j,audit=audit),write)

def evaluate(model,s,x,answers,cases,j,write):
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
                return (z.reshape_as(raw),*args[1:])
            return hook
        def mlp(_,args,y,key):
            z=y.clone().reshape(n,2,y.size(1),-1)
            for i,(_,edits,_) in enumerate(batch):
                for t,v in edits.items():
                    if t[:2]==key:
                        z[i,:,pos]=v.to(z)

            return z.reshape_as(y)
        with ExitStack() as stack:
            for l,k in {t[:2] for _,e,_ in batch for t in e}:
                if k=="h":
                    handle=mixer(model.layers[l])[0].register_forward_pre_hook(before((l,k)))
                else:
                    handle=model.layers[l].mlp.register_forward_hook(lambda a,b,y,key=(l,k):mlp(a,b,y,key))
                stack.callback(handle.remove)
            logits=s.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                           logits_to_keep=length).logits
        ll=chain.likelihood(logits,answers)
        ratio=ll[:,1]-ll[:,0]
        margin=logits[::2,0,answers[1][0]].float()-logits[::2,0,answers[0][0]].float()
        for i,(name,_,_) in enumerate(batch[:-2]):
            write(dict(**j,mode=name,delta=float(ratio[i]-ratio[-1]),ll=ll[i].tolist(),
                       clean=ll[-1].tolist(),margin=float(margin[i]-margin[-1]),
                       sham=float(ratio[-2]-ratio[-1])))

def scan(model,s,x,a,j,clean,delta,bank,idx,write,position):
    # Directional finite differences for all receivers, exact reverse mode on named edges.
    alphas=(-.125,.125,.5,1.)
    out=[]
    for sender in SEND:
        v=z(clean,sender)
        ix=list(range(len(v)))
        jobs=[[(sender,ix,v+alpha*delta[sender])] for alpha in alphas]
        names=[]
        for key in GROUPS:
            p=a["groups"][key]
            if p:
                jobs.append([(sender,p,v[p]+delta[sender][p])])
                names.append(key)
        jobs+=[[]]*(12-len(jobs))
        keys=[key for key in KEYS if key[0]>sender[0] or key==(sender[0],"m")]
        _,_,rec=m.forward(model,s,x,jobs,keys)
        scores=[]
        for key in keys:
            g=bank[key][0,idx[:2]]
            scores.append(((rec[key][:4,-1].float()-rec[key][-1,-1].float())*(g[1]-g[0])).sum(-1))
        all_scores=torch.cat(scores,1)
        pred=(all_scores[1]-all_scores[0])/.25
        row=torch.zeros(3,len(SITES),device=x.device)
        row[:,-len(pred):]=torch.stack([pred,all_scores[2],all_scores[3]])
        out.append(row)
        if position:
            receiver={A:B,B:H,chain.L:(28,"h",12),H:chain.R,J:chain.R}[sender]
            axes=bank[receiver[:2]][:,idx[:2],receiver[2]]
            diff=rec[receiver[:2]][:,:,receiver[2]].float()
            response=(diff-diff[-1:])@(axes[:,1]-axes[:,0]).T
            for i,key in enumerate(names):
                write(dict(**j,sender=sender,receiver=receiver,group=key,
                           response=response[4+i].tolist()))
    return torch.stack(out).cpu()


def vjp(model,x,j,delta,bank,idx,write):
    rng=random.Random(921+j["pair"])
    edges=[]
    for src,dst in zip(SEND,[B,H,(28,"h",12),chain.R,chain.R]):
        random_head=rng.choice([t for t in SITES if t[0]>src[0] and t[1]=="h" and t!=dst])
        edges.extend([(src,dst,"candidate"),(src,random_head,"random_receiver")])
        other=rng.choice([t for t in SITES if t[0]==src[0] and t[1]=="h" and t!=src])
        edges.append((other,dst,"random_sender"))
    with torch.enable_grad():
        data=capture(model,x,True)
        for src,dst,label in edges:
            t=data["z",dst[0]][0,-1].reshape(bank[dst[:2]].size(2),-1)[dst[2]].float()
            g=bank[dst[:2]][0,idx[:2],dst[2]]
            grad=torch.autograd.grad(t@(g[1]-g[0]),data["z",src[0]],retain_graph=True)[0]
            grad=grad[0].reshape(len(delta[src]),bank[src[:2]].size(2),-1)[:,src[2]].float()
            yield src,dst,label,(grad*delta[src]).sum(-1).detach()


def validate(model,s,x,j,clean,delta,bank,idx,write):
    edges=list(vjp(model,x,j,delta,bank,idx,write))
    for src,dst,label,contrib in edges:
        v=z(clean,src)
        jobs=[[(src,list(range(len(v))),v+a*delta[src])] for a in [-.125,.125,.25,.5,1.]]+[[]]
        _,_,rec=m.forward(model,s,x,jobs,[dst[:2]])
        y=m.last(rec,dst)
        g=bank[dst[:2]][0,idx[:2],dst[2]]
        actual=(y[:-1]-y[-1])@(g[1]-g[0])
        write(dict(**j,sender=src,receiver=dst,label=label,positions=contrib.tolist(),
                   predicted=float(contrib.sum()),actual=actual.tolist()))


def select(rows):
    # Freeze separate response, local and layer-matched random choices.
    avg=torch.stack(rows).abs().mean(0)
    rng=random.Random(2412)
    result=[]
    for src,scores in zip(SEND,avg):
        selected=[]
        for label,metric in [("local",scores[0]),("response",scores[2])]:
            for terminal in (False,True):
                pool=[i for i,t in enumerate(SITES) if t[0]>src[0] and (t[0]==31)==terminal]
                best=sorted(pool,key=lambda i:float(metric[i]),reverse=True)[:3]
                for i in best:
                    if SITES[i] not in selected:
                        selected.append(SITES[i])
        for t in list(selected):
            pool=[r for r in SITES if r[:2]==t[:2] and r not in selected]
            if pool:
                selected.append(rng.choice(pool))
        result.append(selected)
    return result


def restore(model,s,x,answers,j,clean,delta,selection,write):
    cases=[]
    for src,targets in zip(SEND,selection):
        edit={src:z(clean,src)+delta[src]}
        cases.append((str(src),edit,None))
        for t in targets:
            cases.append((str((src,t)),{**edit,t:z(clean,t)[-1]},None))
    evaluate(model,s,x,answers,cases,j,write)

def dev_scores(model,x,bank,idx,delta,s,answers):
    with torch.enable_grad():
        data=capture(model,x,True)
        y=data["B",31][0,-1]
        logits=s.model.lm_head(s.model.model.norm(y))
        grads=torch.autograd.grad(logits[answers[1][0]]-logits[answers[0][0]],
                                  [data["z",l] for l in range(32)])
    sem,attr=[],[]
    for l,g in enumerate(grads):
        a,b=bank[l,"h"][0,idx[:2]]
        change=torch.stack([delta[l,"h",i] for i in range(len(a))],1)
        sem.append(((b-a)*change).sum(-1).abs().sum(0))
        attr.append((g[0].reshape_as(change).float()*change).sum(-1).abs().sum(0))
    return torch.stack([torch.cat(sem),torch.cat(attr)]).cpu()


def run(model,s,prompts,widths,args,root,status):
    base=args.panel_run.parent/"transport-9b-20261222T214234Z"
    top=torch.tensor(json.loads((base/"groups.json").read_bytes())["top"],device="cuda")
    status("behavior")
    rows,tests=chain_data.prepare(s,root)
    families=sorted({j["rel"] for j in tests})
    plans={}
    for rel in families:
        dev=[dict(rel=rel,pair=a["pair"],source=a["id"],donor=b["id"],template=a["template"])
             for a,b in zip(rows[::2],rows[1::2])
             if a["rel"]==rel and a["split"]=="dev" and a["ok"] and b["ok"]]
        panel=[j for j in tests if j["rel"]==rel]
        if not dev:
            raise ValueError("No development examples")
        sample=random.Random(921).sample(panel,12)
        plans[rel]=dict(dev=dev,sample=sample,panel=panel)
    for r in rows:
        r["groups"]=positions(s,r)
    words=sorted({r[k] for r in rows if r["rel"] in families for k in ("country","answer")})
    m.atomic_json(root/"plan.json",dict(plans=plans,sites=SITES,senders=SEND,words=words,
                    groups=[r["groups"] for r in rows],heads=HEADS,upstream_sites=chain.SITES))
    status("omega")
    W=s.model.lm_head.weight.detach()
    u=torch.stack([W[s.tok.encode(" "+word,add_special_tokens=False)].float().mean(0)
                   for word in words])*(1+s.model.model.norm.weight.detach().float())
    parts=[]
    for i in range(0,len(words),64):
        logging.info("Omega chunk %d/%d",i//64+1,(len(words)+63)//64)
        parts.append(fit_chunk(model,prompts,u[i:i+64],widths,8))
    bank={k:m.unit(torch.cat([p[k] for p in parts],1).cuda()) for k in KEYS}
    del parts
    status("tracing")
    with ExitStack() as stack,torch.no_grad():
        def log(name):
            return stack.enter_context(m.journal(root,name))
        up,jac,pos,med,pr=[log(k) for k in ["upstream","jacobian","positions","mediation","pruning"]]
        for rel,plan in plans.items():
            dev=[]
            ranks=[]
            scans=[]
            for split in ("dev","panel"):
                for step,j in enumerate(plan[split],1):
                    a,b=rows[j["source"]],rows[j["donor"]]
                    sample=j in plan["sample"]
                    geo=rel in ("capital","currency","continent","language")
                    if not (split=="dev" or sample or geo):
                        continue
                    x=m.sequence(a)
                    idx=[words.index(r[k]) for k in ("country","answer") for r in (a,b)]
                    axes={t:bank[t[:2]][0,idx,t[2]] for t in [*chain.SITES,A]}
                    answers=[s.tok.encode(r["answer"],add_special_tokens=False) for r in (a,b)]
                    _,_,clean=m.forward(model,s,x,[[]],KEYS)
                    _,_,donor=m.forward(model,s,m.sequence(b),[[]],KEYS)
                    order=mapped(a,b)
                    delta={}
                    for l in range(32):
                        change=donor[l,"h"][0,order].float()-clean[l,"h"][0].float()
                        for n in range(change.size(1)):
                            delta[l,"h",n]=change[:,n]
                    if split=="dev":
                        dev.append(scan(model,s,x,a,j,clean,delta,bank,idx,pos,False))
                        ranks.append(dev_scores(model,x,bank,idx,delta,s,answers))
                    else:
                        if geo:
                            upstream(model,s,x,a,b,j,clean,delta,axes,top,up)
                        if sample:
                            scans.append((j["pair"],scan(model,s,x,a,j,clean,delta,bank,idx,pos,True)))
                            validate(model,s,x,j,clean,delta,bank,idx,jac)
                            restore(model,s,x,answers,j,clean,delta,selection,med)
                            prune(model,s,x,a,b,rank,j,pr)
                    logging.info("%s %s %d/%d pair=%d full=%s",rel,split,step,len(plan[split]),j["pair"],sample)
                if split=="dev":
                    selection=select(dev)
                    rank=ranking(*torch.stack(ranks).mean(0))
                    m.atomic_json(root/(rel+"_selection.json"),dict(receivers=selection,rank=rank))
            torch.save(dict(dev=torch.stack(dev),test=torch.stack([v for _,v in scans]),
                            pairs=[i for i,_ in scans]),root/(rel+"_scan.pt"))
            logging.info("Finished %s",rel)
    logging.info("Peak allocated %.2f GiB",torch.cuda.max_memory_allocated()/2**30)
