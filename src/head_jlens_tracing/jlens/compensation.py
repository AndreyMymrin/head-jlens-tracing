"""Dose-dependent compensation with frozen receivers and last-layer controls."""
import json
import logging
import math
import random
from contextlib import ExitStack
from itertools import combinations, product
from statistics import mean

import torch
import torch.nn.functional as F

from .expanded import hit, qualify, panels, encode_prompt
from .factual import FOUR, bank
from .fit_9b import atomic_json
from .universal import mixer

HEADS = {"E":(25,8),"F":(31,12),"G":(31,15)}
GROUPS = ["".join(c) for n in range(1,4) for c in combinations("EFG",n)]
DOSES = [0,.25,.5,.75,1.]
SITES = [(l,h) for l,n in ((25,32),(31,16)) for h in range(n)]


def match(stats,key):
    ref = [HEADS[k] for k in key]
    pool = [p for p in SITES if p not in HEADS.values()]
    def cost(a,b):
        return sum(math.log((x+1e-8)/(y+1e-8))**2 for x,y in zip(stats[a],stats[b]))
    options = {}
    for trial in product(*[[p for p in pool if p[0]==l] for l,h in ref]):
        if len(set(trial))!=len(ref):
            continue
        group = tuple(sorted(trial))
        d = sum(cost(a,b) for a,b in zip(ref,trial))
        options[group] = min(options.get(group,math.inf),d)
    return sorted(options.items(),key=lambda z:z[1])[:5]


def design(stats):
    cfg = {"clean":{},"base":{}}
    for key in GROUPS:
        hs = [HEADS[c] for c in key]
        cfg[key] = dict(heads=hs)
        for j,(group,cost) in enumerate(match(stats,key)):
            cfg[f"{key}_{j}"] = dict(heads=group,cost=cost)
        if "E" not in key:
            for mode in ("last","earlier","fixed_mlp"):
                cfg[key+"_"+mode] = dict(heads=hs,mode=mode)
    return cfg


@torch.no_grad()
def intervention(model,s,widths,x,dose,cfg,axes=None):
    names = list(cfg)
    assert names[:2]==["clean","base"]
    used = set()
    observed = {}
    def attach(l,stack):
        proj,kind = mixer(model.layers[l])
        width = widths[kind]
        def pre(_,args):
            if l in used:
                return
            used.add(l)
            z = args[0].reshape(len(cfg),x.shape[1],-1,width).clone()
            hs = [h for layer,h in FOUR if layer==l]
            if hs:
                z[1:,:,hs] *= 1-dose
            if l in (25,31):
                delta = z[1].float()-z[0].float()
                w = proj.weight.float().view(-1,z.size(2),width)
                norms = torch.einsum("phw,dhw->phd",delta,w).norm(dim=-1)
                vals = [norms.mean(0),norms[-1]]
                if axes is not None:
                    for axis in axes[l]:
                        scores = (delta*axis).sum(-1)
                        vals.extend([scores.mean(0),scores[-1]])
                observed[l] = torch.stack(vals,1).cpu().tolist()
                for j,c in enumerate(cfg.values()):
                    ids = [h for a,h in c.get("heads",[]) if a==l]
                    if not ids:
                        continue
                    pos = {"last":slice(-1,None),"earlier":slice(None,-1)}.get(c.get("mode"),slice(None))
                    z[j,pos,ids] = z[0,pos,ids]
            return (z.reshape_as(args[0]),*args[1:])
        stack.callback(proj.register_forward_pre_hook(pre).remove)

    def mlp(_,args,out):
        if "mlp" in used:
            return
        used.add("mlp")
        y = out.clone()
        for j,c in enumerate(cfg.values()):
            if c.get("mode")=="fixed_mlp":
                y[j] = out[1]
        return y

    batch = x.repeat(len(cfg),1)
    with ExitStack() as stack:
        for l in (20,23,24,25,31):
            attach(l,stack)
        stack.callback(model.layers[31].mlp.register_forward_hook(mlp).remove)
        out = s.model.generate(batch,attention_mask=torch.ones_like(batch),do_sample=False,
            max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
            return_dict_in_generate=True,output_logits=True)
    logits = out.logits[0].float()
    if not torch.isfinite(logits).all() or len(used)!=6:
        raise ValueError("Invalid intervention")
    texts = s.tok.batch_decode(out.sequences[:,x.shape[1]:],skip_special_tokens=True)
    return texts,logits,{(l,h):v for l,values in observed.items() for h,v in enumerate(values)}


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
    status("match")
    records = []
    for a,r in split["dev"].items():
        if r["ok"]:
            obs = intervention(model,s,widths,xs[a],1.,{"clean":{},"base":{}})[2]
            records.append(obs)
    stats = {p:[mean(o[p][i] for o in records) for i in range(2)] for p in SITES}
    cfg = design(stats)
    atomic_json(root/"design.json",dict(configs=cfg,stats={str(k):v for k,v in stats.items()},
        doses=DOSES,heads=HEADS,fields=["norm","last_norm","country","last_country","capital","last_capital"]))
    status("fit")
    words = [r[k] for k in ("concept","answer") for r in rows.values()]
    maps,tokens = bank(model,s,ids,widths,words)
    atomic_json(root/"tokens.json",dict(words=words,tokens=tokens))
    status("dose")
    for a,r in split["test"].items():
        if not r["ok"]:
            continue
        targets = [b for b,t in split["test"].items() if t["ok"] and t["initial"]!=r["initial"]]
        js = random.Random(190+a).sample(targets,2)
        axes = {}
        for l in (25,31):
            g = F.normalize(maps[l][0],dim=-1)
            axes[l] = [g[:,words.index(r[k])]-g[:,[words.index(rows[b][k]) for b in js]].mean(1)
                       for k in ("concept","answer")]
        for dose in DOSES:
            # Keep clean and attenuated donor rows in every microbatch.
            keys = list(cfg)[2:]
            with (root/"trials.jsonl").open("a") as f:
                for start in range(0,len(keys),28):
                    names = ["clean","base"]+keys[start:start+28]
                    raw,logits,obs = intervention(model,s,widths,xs[a],dose,{k:cfg[k] for k in names},axes)
                    margins = logits[:,[rows[b]["initial"] for b in js]].mean(1)-logits[:,r["initial"]]
                    for j,k in enumerate(names):
                        if j<2 and start:
                            continue
                        rec = dict(source=a,targets=js,dose=dose,name=k,raw=raw[j],
                            correct=hit(raw[j],r["answer"]),margin=float(margins[j]),
                            local=float(margins[j]-margins[1]))
                        if k=="base":
                            rec["response"] = {str(p):obs[p] for p in SITES}
                        f.write(json.dumps(rec,allow_nan=False)+"\n")
        logging.info("Completed source %d/%d",list(split["test"]).index(a)+1,len(split["test"]))
