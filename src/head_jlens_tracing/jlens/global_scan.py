"""Three-task all-layer atlas and independent single-component interventions."""
import logging
from collections import defaultdict
from contextlib import ExitStack
from itertools import chain

import torch
import torch.nn.functional as F

from .expanded import hit, qualify, encode_prompt, panels, atomic_json
from .universal import capture, mixer
from .factual import TOP
from .omega import probes

TASKS = ("lookup","explicit","implicit")
BANDS = ("pooled","same","future")
METHODS = ("zero","mean","patch","semantic")
N = 60


def scenes():
    out = []
    for r in panels():
        if r["task"]!="city":
            continue
        city = r["question"].split("city of ")[1].split("?")[0]
        country = r["concept"]
        out.append(dict(split=r["split"],labels=[city,country,r["answer"]],questions=[
            f"What country contains the city of {city}? Answer with the country name only.",
            f"What is the capital of {country}? Answer with the city name only.",r["question"]]))
    return out


def donors(rows):
    pairs = {}
    for i,r in enumerate(rows):
        if not all(r["ok"]):
            continue
        for d in range(1,len(rows)):
            j = (i+d)%len(rows)
            q = rows[j]
            if (r["split"]==q["split"] and all(q["ok"]) and r["lengths"]==q["lengths"]
                and all(a!=b for a,b in zip(r["initial"],q["initial"]))):
                pairs[i] = j
                break
    return pairs


def gate(s,root):
    rows = scenes()
    inputs = {}
    for i,r in enumerate(rows):
        xs = [encode_prompt(s.tok,q,s.style)[1].input_ids.cuda() for q in r["questions"]]
        inputs[i] = xs
        labels = [r["labels"][1],r["labels"][2],r["labels"][2]]
        r.update(raw=[s.answer(x) for x in xs],lengths=[x.size(1) for x in xs],
                 initial=[s.tok.encode(y,add_special_tokens=False)[0] for y in labels],
                 tokens=[x[0].tolist() for x in xs])
        r["ok"] = [hit(a,y) for a,y in zip(r["raw"],labels)]
        if (i+1)%10==0:
            logging.info("Gate %d/60 triples",i+1)
    gates = {part+"_"+task:qualify({i:dict(ok=r["ok"][t],answer=r["labels"][1+int(t>0)])
                         for i,r in enumerate(rows) if r["split"]==part})
             for part in ("dev","test") for t,task in enumerate(TASKS)}
    pairs = donors(rows)
    scan = [i for part,n in (("dev",4),("test",8)) for i in
            [k for k in pairs if rows[k]["split"]==part][:n]]
    atomic_json(root/"gate.json",dict(rows=rows,gates=gates,pairs=pairs,scan=scan))
    logging.info("Gates %s aligned=%d scan=%s",gates,len(pairs),scan)
    if not all(g["eligible"] for g in gates.values()) or len(scan)!=12:
        raise ValueError("Check gate.json before tracing")
    return rows,inputs,pairs,scan


def fit(model,s,ids,rows,widths,root):
    words = [r["labels"][k] for k in range(3) for r in rows]+["country","capital"]
    tokens = [s.tok.encode(" "+w,add_special_tokens=False) for w in words]
    W = s.model.lm_head.weight.detach()
    u = torch.stack([W[t].float().mean(0) for t in tokens])*(1+s.model.model.norm.weight.detach().float())
    atomic_json(root/"words.json",dict(words=words,tokens=tokens))
    keys = [(k,l) for l in range(32) for k in ("A","B") if (k,l)!=("B",31)]
    acc = torch.zeros(2,len(keys),len(u),u.size(1),device=u.device)
    batch = 16
    for p,x in enumerate(ids[:4]):
        if x.size(1)<49:
            raise ValueError("Need 32 valid positions")
        signs = probes(32,1612+p,torch.float32)["orthogonal"][:16].cuda()
        patterns = torch.cat([torch.ones(1,32,device=u.device),signs])
        data = capture(model,x[:,:49].expand(batch,-1))
        target = data["B",31][:,16:48].float()
        src = [data[k] for k in keys]
        # One pooled VJP and sixteen diagonal probes per concept.
        total = len(u)*17
        for start in range(0,total,batch):
            stop = min(start+batch,total)
            indices = torch.arange(start,stop,device=u.device)
            concept = indices%len(u)
            probe = indices//len(u)
            v = patterns[probe]
            seed = torch.zeros_like(target)
            seed[:len(v)] = v[:,:,None]*u[concept,None]
            grads = torch.autograd.grad(target,src,seed,retain_graph=stop<total)
            for k,g in enumerate(grads):
                val = (g[:len(v),16:48].float()*v[:,:,None]).mean(1)
                acc[(probe>0).long(),k,concept] += val
            del grads
            if (start//batch)%40==0 or stop==total:
                logging.info("Omega %d/4 directions %d/%d",p+1,stop,total)
        del data,target,src
    acc[0] /= 4
    acc[1] /= 64
    if not torch.isfinite(acc).all():
        raise ValueError("Nonfinite VJP")
    maps = {}
    for l in range(32):
        proj,kind = mixer(model.layers[l])
        a = acc[:,keys.index(("A",l))]
        b = acc[:,keys.index(("B",l))] if l<31 else u.expand(2,-1,-1)
        for k,m in (("h",a),("m",b)):
            m = torch.cat((m,(m[0]-m[1])[None]))
            if k=="h":
                m = (m@proj.weight.detach().float()).reshape(3,len(u),-1,widths[kind])
            else:
                m = m.unsqueeze(2)
            maps[l,k] = m.contiguous()
    torch.save({k:v.cpu() for k,v in maps.items()},root/"maps.pt")
    return maps


def labels(i,j):
    return [i+k*N for k in range(3)]+[180,181]+[j+k*N for k in range(3)]


def components(maps):
    return [(l,k,h) for l in range(32) for k in ("h","m") for h in range(maps[l,k].size(2))]


@torch.no_grad()
def clean(model,x,maps):
    data = capture(model,x,True)
    return {(l,k):data["z" if k=="h" else "mlp",l][0].reshape(x.size(1),g.size(2),-1).clone()
            for (l,k),g in maps.items()}


@torch.no_grad()
def atlas(model,xs,rows,pairs,maps,root):
    means = {}
    counts = defaultdict(int)
    for i,r in enumerate(rows):
        for t,x in enumerate(xs[i]):
            z = clean(model,x,maps)
            scores = []
            for key,g in maps.items():
                values = z[key].float()
                axis = g[:,labels(i,pairs.get(i,i))[:5]]
                scores.append(torch.einsum("phw,bchw->bpch",values,axis))
                if r["split"]=="dev" and r["ok"][t]:
                    # Mean over development examples and positions.
                    means[t,key] = means.get((t,key),0)+values.mean(0)
            if r["split"]=="dev" and r["ok"][t]:
                counts[t] += 1
            v = torch.cat(scores,-1)
            if not torch.isfinite(v).all():
                raise ValueError("Invalid atlas")
            torch.save(v.cpu(),root/f"atlas_{i}_{t}.pt")
        if (i+1)%10==0:
            logging.info("Atlas %d/60 triples",i+1)
    return {(t,k):v/counts[t] for (t,k),v in means.items()}

@torch.no_grad()
def scan_batch(model,s,x,sites,edits,axes,answer_ids):
    jobs = defaultdict(list)
    for row,(l,k,h,m) in enumerate(sites):
        jobs[l,k].append((row,h,m))
    signals = {}
    def bind(l,stack):
        block = model.layers[l]
        proj,_ = mixer(block)
        def change(k,raw):
            key = l,k
            patch = edits.get(key)
            if patch is None:
                return raw
            z = raw.reshape(len(x),x.size(1),patch.size(2),-1)
            if key in jobs:
                z = z.clone()
                r,h,m = torch.tensor(jobs[key],device=x.device).T
                z[r,:,h] = patch[m,:,h]
            if k=="h" and key in axes:
                hs,d = axes[key]
                signals[key] = torch.einsum("nhw,chw->nhc",z[:,-1,hs].float(),d)
            return z.reshape_as(raw)
        def post(_,args,out):
            y = out[0] if isinstance(out,tuple) else out
            signals[l,"b"] = (y[:,-1].float()@axes[l,"b"].T)[:,None]
        if (l,"h") in jobs or (l,"h") in axes:
            stack.callback(proj.register_forward_pre_hook(lambda _,a:(change("h",a[0]),*a[1:])).remove)
        if (l,"m") in jobs:
            stack.callback(block.mlp.register_forward_hook(lambda _,a,y:change("m",y)).remove)
        if (l,"b") in axes:
            stack.callback(block.register_forward_hook(post).remove)
    with ExitStack() as stack:
        for l in range(32):
            bind(l,stack)
        logits = s.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                         logits_to_keep=1).logits[:,-1].float()
    margin = logits[:,answer_ids[1]]-logits[:,answer_ids[0]]
    return torch.cat([margin[:,None],torch.cat([signals[k] for k in axes],1).flatten(1)],1),logits.argmax(1)


@torch.no_grad()
def scan_one(model,s,maps,means,rows,xs,i,j,t,sites,root):
    x = xs[i][t]
    a = clean(model,x,maps)
    b = clean(model,xs[j][t],maps)
    edits,axes = {},{}
    labels_ = labels(i,j)
    for key,g in maps.items():
        z = a[key]
        u,v = F.normalize(g[0,[i+N,j+N]],dim=-1)
        delta = (z.float()*u).sum(-1,keepdim=True)*(v-u)
        edits[key] = torch.stack([torch.zeros_like(z),means[t,key].to(z).expand_as(z),
                                  b[key],(z.float()+delta).to(z)])
        if key[1]=="h":
            hs = [h for l,h in TOP if l==key[0]]
            if hs:
                read = F.normalize(g[0,labels_][:,hs],dim=-1)
                axes[key] = (hs,read[5:]-read[:3])
        elif key[0] in (8,16,24,27,30,31):
            read = F.normalize(g[0,labels_,0],dim=-1)
            axes[key[0],"b"] = read[5:]-read[:3]
    ids = [rows[k]["initial"][t] for k in (i,j)]
    results,first = [],[]
    for start in range(0,len(sites),16):
        batch = [(*site,m) for site in sites[start:start+16] for m in range(4)]
        v,top = scan_batch(model,s,x.repeat(len(batch)+1,1),batch,edits,axes,ids)
        results.append((v[:-1]-v[-1]).reshape(-1,4,v.size(1)))
        first.append(top[:-1].reshape(-1,4))
    data = torch.cat(results).cpu()
    if not torch.isfinite(data).all():
        raise ValueError("Invalid scan")
    torch.save(dict(delta=data,top=torch.cat(first).cpu(),baseline=v[-1].cpu(),
                    clean_top=int(top[-1]),answers=ids),root/f"scan_{i}_{t}.pt")


def run(model,s,ids,widths,args,root,status):
    status("gate")
    rows,xs,pairs,scan = gate(s,root)
    status("omega_fit")
    maps = fit(model,s,ids,rows,widths,root)
    sites = components(maps)
    assert len(sites)==928
    readouts = []
    for l in range(32):
        readouts.extend(f"L{l}H{h}" for layer,h in TOP if layer==l)
        if l in (8,16,24,27,30,31):
            readouts.append(f"B{l}")
    atomic_json(root/"design.json",dict(sites=sites,tasks=TASKS,methods=METHODS,bands=BANDS,
        readouts=readouts,features=["city","country","capital"],atlas=["city","country","capital","country_word","capital_word"]))
    status("atlas")
    means = atlas(model,xs,rows,pairs,maps,root)
    status("scan")
    for step,i in enumerate(scan):
        for t,task in enumerate(TASKS):
            scan_one(model,s,maps,means,rows,xs,i,pairs[i],t,sites,root)
            logging.info("Scan %d/%d source=%d task=%s",3*step+t+1,len(scan)*3,i,task)
