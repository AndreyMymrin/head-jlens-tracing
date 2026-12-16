"""Internal country recovery following Top-4 attenuation or a country edit."""
import json
import logging
import random
from contextlib import ExitStack
from statistics import mean

import torch
import torch.nn.functional as F

from .compensation import FOUR, bank, mixer, panels, hit, qualify, encode_prompt, atomic_json
from .localize import swap

MODES = ("zero","swap")
FIELDS = ("country","capital","orth","source","target")


def axes(g,source,targets):
    # g: sites, countries followed by capitals, width.
    n = g.size(1)//2
    g = F.normalize(g,dim=-1)
    a = g[:,source].expand(len(targets),-1,-1)
    b = g[:,targets].transpose(0,1)
    country = F.normalize(a-b,dim=-1)
    capital = F.normalize(g[:,source+n]-g[:,[j+n for j in targets]].transpose(0,1),dim=-1)
    orth = F.normalize(country-(country*capital).sum(-1,keepdim=True)*capital,dim=-1)
    return torch.stack((country,capital,orth,a,b),2)


def select(records):
    out = {}
    for mode in MODES:
        stats = {p:[mean(r[mode][p][j] for r in records) for j in range(4)]
                 for p in records[0][mode]}
        rank = sorted(stats,key=lambda p:-stats[p][0])
        heads = [p for p in rank if p[1]>=0 and stats[p][0]>0][:3]
        mlps = [p for p in rank if p[1]<0 and stats[p][0]>0][:1]
        controls = [[] for _ in range(3)]
        for p in heads:
            candidates = [q for q in rank if q[0]==p[0] and q[1]>=0 and q not in heads]
            for j,group in enumerate(controls):
                q = min((q for q in candidates if q not in group and
                         all(q!=other[len(group)] for other in controls[:j])),
                        key=lambda q:abs(stats[q][3]-stats[p][3]))
                group.append(q)
        out[mode] = dict(heads=heads,mlps=mlps,controls=controls,ranking=[(p,stats[p]) for p in rank])
    return out


def plan(selected=None):
    cfg = {"clean":{}}
    if selected:
        cfg["delete14"] = dict(zero14=True)
    for mode in MODES:
        cfg[mode] = dict(mode=mode)
        if not selected:
            continue
        def add(k,sites):
            cfg[mode+"_"+k] = dict(mode=mode,restore=sites)
        ref = selected[mode]
        add("heads",ref["heads"])
        add("mlp",ref["mlps"])
        add("joint",ref["heads"]+ref["mlps"])
        add("cross",selected["zero" if mode=="swap" else "swap"]["heads"])
        for j,site in enumerate(ref["heads"]):
            add("h"+str(j),[site])
        for j,group in enumerate(ref["controls"]):
            add("control"+str(j),group)
        add("restore14",[(31,14)])
        cfg[mode+"_delete14"] = dict(mode=mode,zero14=True)
    return cfg


@torch.no_grad()
def evaluate(model,s,maps,x,i,js,cfg):
    n = len(js)
    keys = list(cfg)
    size = len(keys)
    used,components,trajectory = set(),{},{}
    def bind(l,stack):
        block = model.layers[l]
        proj,_ = mixer(block)
        g,b = maps[l]
        def record(z,axis,offset,weight=None):
            # Last prefill position only. Compare each perturbation with clean.
            v = z[[keys.index(k) for k in MODES],:,-1].float()-z[0,:,-1].float()
            scores = torch.einsum("mnhw,nhaw->mnha",v,axes(axis,i,js))[:,:,:,:3]
            if weight is not None:
                v = torch.einsum("mnhw,dhw->mnhd",v,weight.float().view(-1,len(g),g.size(-1)))
            components[l,offset] = torch.cat((scores,v.norm(dim=-1,keepdim=True)),3).mean(1)
        def pre(_,args):
            if (l,"z") in used:
                return
            used.add((l,"z"))
            z = args[0].reshape(size,n,x.size(1),len(g),-1).clone()
            hs = [h for layer,h in FOUR if layer==l]
            if hs:
                v = z[0][:,:,hs].float()
                a = g[hs]
                basis = torch.stack([a[:,i].expand(n,-1,-1),a[:,js].transpose(0,1)],2)
                changed = (v+swap(v,basis)).to(z) if l==20 else None
            for j,c in enumerate(cfg.values()):
                if hs and c.get("mode")=="zero":
                    z[j][:,:,hs] = 0
                if hs and c.get("mode")=="swap":
                    if l==20:
                        z[j][:,:,hs] = changed
                    else:
                        v = z[j][:,:,hs].float()
                        z[j][:,:,hs] = (v+swap(v,basis)).to(z)
                ids = [h for a,h in c.get("restore",[]) if a==l and h>=0]
                if ids:
                    z[j][:,:,ids] = z[0][:,:,ids]
                if l==31 and c.get("zero14"):
                    z[j][:,:,14] = 0
            if 25<=l<=30:
                record(z,g,0,proj.weight)
            return (z.reshape_as(args[0]),*args[1:])
        def mlp(_,args,out):
            if (l,"m") in used:
                return
            used.add((l,"m"))
            y = out.reshape(size,n,x.size(1),-1).clone()
            for j,c in enumerate(cfg.values()):
                if (l,-1) in c.get("restore",[]):
                    y[j] = y[0]
            record(y.unsqueeze(3),b[None],-1)
            return y.reshape_as(out)
        def post(_,args,out):
            if (l,"b") in used:
                return
            used.add((l,"b"))
            raw = out[0] if isinstance(out,tuple) else out
            y = raw[:,-1].float().reshape(size,n,-1)
            d = axes(b[None],i,js)[:,0]
            common = axes(maps[30][1][None],i,js)[:,0,:3]
            trajectory[l] = torch.einsum("knw,naw->kna",y-y[:1],torch.cat([d,common],1))
        if l in (20,23,24) or l>=25:
            stack.callback(proj.register_forward_pre_hook(pre).remove)
        if 25<=l<=30:
            stack.callback(block.mlp.register_forward_hook(mlp).remove)
        if 20<=l<=30:
            stack.callback(block.register_forward_hook(post).remove)
    batch = x.repeat(n*size,1)
    with ExitStack() as stack:
        for l in range(20,32):
            bind(l,stack)
        out = s.model.generate(batch,attention_mask=torch.ones_like(batch),do_sample=False,
            max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
            return_dict_in_generate=True,output_logits=True)
    logits = out.logits[0].float().reshape(size,n,-1)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    texts = s.tok.batch_decode(out.sequences[:,x.size(1):],skip_special_tokens=True)
    obs = {k:{} for k in MODES}
    for (l,offset),v in components.items():
        for k,heads in zip(MODES,v.cpu().tolist()):
            for h,score in enumerate(heads):
                obs[k][l,h+offset] = score
    return texts,logits,obs,torch.stack([trajectory[l] for l in range(20,31)],2).cpu().tolist()

def run(model,s,ids,widths,args,root,status):
    status("gate")
    rows = {a:r for a,r in enumerate(panels()) if r["task"]=="city"}
    split = {k:{a:r for a,r in rows.items() if r["split"]==k} for k in ("dev","test")}
    xs = {}
    for a,r in rows.items():
        x = encode_prompt(s.tok,r["question"],s.style)[1].input_ids.cuda()
        xs[a] = x
        r["raw"] = s.answer(x)
        r["ok"] = hit(r["raw"],r["answer"])
        r["initial"] = s.tok.encode(r["answer"],add_special_tokens=False)[0]
    gates = {k:qualify(v) for k,v in split.items()}
    atomic_json(root/"gate.json",dict(gates=gates,rows=rows))
    (root/"trials.jsonl").touch()
    if not all(g["eligible"] for g in gates.values()):
        raise RuntimeError("Gate failed")

    status("fit")
    words = [r[k] for k in ("concept","answer") for r in rows.values()]
    maps,tokens = bank(model,s,ids,widths,words)
    records = []
    cfg = plan()
    for part,group in split.items():
        status(part)
        if part=="test":
            chosen = select(records)
            cfg = plan(chosen)
            atomic_json(root/"design.json",dict(selected=chosen,configs=cfg,words=words,tokens=tokens,
                layers=list(range(20,31)),fields=FIELDS+("fixed_country","fixed_capital","fixed_orth")))
        for step,(a,r) in enumerate(group.items(),1):
            if not r["ok"]:
                continue
            eligible = [b for b,t in group.items() if t["ok"] and t["initial"]!=r["initial"]]
            targets = random.Random(190+a).sample(eligible,2)
            i = words.index(r["concept"])
            js = [words.index(rows[b]["concept"]) for b in targets]
            texts,logits,obs,path = evaluate(model,s,maps,xs[a],i,js,cfg)
            if part=="dev":
                records.append(obs)
            with (root/"components.jsonl").open("a") as f:
                f.write(json.dumps(dict(source=a,split=part,values={k:list(v.items()) for k,v in obs.items()}),
                                   allow_nan=False)+"\n")
            with (root/"trials.jsonl").open("a") as f:
                for j,k in enumerate(cfg):
                    for q,b in enumerate(targets):
                        text = texts[2*j+q]
                        margin = logits[j,q,rows[b]["initial"]]-logits[j,q,r["initial"]]
                        rec = dict(source=a,target=b,split=part,name=k,raw=text,kept=hit(text,r["answer"]),
                            flip=hit(text,rows[b]["answer"]),margin=float(margin),trajectory=path[j][q])
                        f.write(json.dumps(rec,allow_nan=False)+"\n")
            logging.info("%s source %d/%d complete",part,step,len(group))
