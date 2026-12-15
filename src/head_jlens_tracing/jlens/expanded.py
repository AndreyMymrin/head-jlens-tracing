"""Factual replication with held-out entities, isolated paths and ablations."""
import json
import logging
import random
import unicodedata
from contextlib import ExitStack
from statistics import mean

import torch
import torch.nn.functional as F

from .factual import FOUR, TOP, bank
from .localize import BAND, swap
from .parity import correct
from .fit_9b import atomic_json
from .universal import mixer
from ..datasets.factual import panels, NUMBERS
from ..inference import encode_prompt

SITES = [(l,h) for l in BAND for h in range(16 if l%4==3 else 32)]
ABCD = dict(zip("ABCD",FOUR))


def hit(text,y):
    norm = unicodedata.normalize("NFD",text)
    text = "".join(c for c in norm if not unicodedata.combining(c))
    return correct(text,y) or (y.isdigit() and int(y)<13 and correct(text,NUMBERS[int(y)]))


def matched(seed):
    rng = random.Random(seed)
    return [(l,h) for l in BAND for h in rng.sample(
        [h for layer,h in SITES if layer==l and (l,h) not in TOP],
        sum(layer==l for layer,h in TOP))]


def pairs(rows):
    return [(i,j) for i in rows for j in rows if rows[i]["answer"]!=rows[j]["answer"]]


def qualify(rows):
    pool = pairs(rows)
    valid = [(i,j) for i,j in pool if rows[i]["ok"] and rows[j]["ok"]]
    return dict(total=len(pool),passed=len(valid),eligible=bool(pool) and len(valid)>=.8*len(pool))


def conditions():
    cfg = {"clean":{}, "top":dict(edit=TOP),"four":dict(edit=FOUR),"res":dict(res=True)}
    for k,h in ABCD.items():
        cfg[k] = dict(edit=[h])
        cfg["zero"+k] = dict(zero=[h])
    cfg["zero4"] = dict(zero=FOUR)
    cfg["zero16"] = dict(zero=TOP)
    for j in range(10):
        cfg[f"random{j}"] = dict(zero=matched(27100+j))
    for k,hs in {"late":[(29,23)],"mlp":[(26,-1)],"both":[(26,-1),(29,23)],
                 "BCD":FOUR[1:]}.items():
        cfg["restore"+k] = dict(edit=FOUR[:1],restore=hs)
        cfg["only"+k] = dict(only=hs)
    for path in ("B","C","BC","null"):
        cfg["path"+path] = dict(edit=FOUR[:1],path=path)
    return cfg


@torch.no_grad()
def evaluate(model,s,maps,x,i,js,cfg,trace=False):
    # Row zero supplies clean writes for every target, in the same forward pass.
    names = list(cfg)
    assert names[0]=="clean"
    n = len(js)
    batch = x.repeat(n*len(names),1)
    used,changes = set(),{}
    def bind(l,block,stack):
        proj,_ = mixer(block)
        g,b = maps[l]
        def observe(v,axes,offset):
            dv = (v.float()-v[:1].float()).mean(2)
            axes = F.normalize(axes,dim=-1)
            d = axes[:,i]-axes[:,js].transpose(0,1)
            changes[l,offset] = torch.einsum("knhw,nhw->knh",dv,d)
        def pre(_,args):
            if (l,"z") in used:
                return
            used.add((l,"z"))
            z = args[0].reshape(len(names),n,x.size(1),len(g),-1).clone()
            for k,c in enumerate(cfg.values()):
                hs = [h for a,h in c.get("edit",[]) if a==l]
                if hs:
                    v = z[k][:,:,hs].float()
                    a = g[hs]
                    axes = torch.stack([a[:,i].expand(n,-1,-1),a[:,js].transpose(0,1)],2)
                    z[k][:,:,hs] = (v+swap(v,axes)).to(z)
                for key in ("restore","zero"):
                    hs = [h for a,h in c.get(key,[]) if a==l and h>=0]
                    if hs:
                        z[k][:,:,hs] = z[0][:,:,hs] if key=="restore" else 0
                if "only" in c and l>=20:
                    keep = [h for a,h in c["only"] if a==l]
                    if keep:
                        z[k].copy_(z[0])
                        z[k][:,:,keep] = z[names.index("A")][:,:,keep]

                if "path" in c and l in (20,23,24):
                    hs = {20:[4],23:[ABCD[key][1] for key in "BC" if key in c["path"]],24:[30]}[l]
                    diff = torch.zeros_like(z[0])
                    diff[:,:,hs] = z[k][:,:,hs]-z[0][:,:,hs]
                    # Carry a single edge write to the next receiver's input.
                    changes[k,"edge",l] = F.linear(diff.flatten(2).float(),proj.weight.float())
            if trace and l>=20:
                observe(z,g,0)
            return (z.reshape_as(args[0]),*args[1:])
        def mlp(_,args,out):
            if (l,"m") in used:
                return
            used.add((l,"m"))
            v = out.reshape(len(names),n,x.size(1),-1).clone()
            for k,c in enumerate(cfg.values()):
                if (l,-1) in c.get("restore",[]):
                    v[k].copy_(v[0])
                if (l,-1) in c.get("only",[]):
                    v[k].copy_(v[names.index("A")])
            if trace:
                observe(v.unsqueeze(3),b[None],-1)
            return v.reshape_as(out)
        def post(_,args,out):
            if (l,"b") in used:
                return
            used.add((l,"b"))
            raw = out[0] if isinstance(out,tuple) else out
            y = raw.reshape(len(names),n,x.size(1),-1).clone()
            for k,c in enumerate(cfg.values()):
                if c.get("res") and l in BAND:
                    a = torch.stack([b[i].expand(n,-1),b[js]],1)[:,None]
                    y[k] = (y[k].float()+swap(y[k].float()[:,:,None],a).squeeze(2)).to(y)
                if "path" in c and l in (22,23,24):
                    y[k] = (y[0].float()+changes[k,"edge",20 if l==22 else l]).to(y)
            return (y.reshape_as(raw),*out[1:]) if isinstance(out,tuple) else y.reshape_as(raw)
        stack.callback(proj.register_forward_pre_hook(pre).remove)
        if l>=20:
            stack.callback(block.mlp.register_forward_hook(mlp).remove)
        if l in BAND:
            stack.callback(block.register_forward_hook(post).remove)
    with ExitStack() as stack:
        for l,block in enumerate(model.layers):
            bind(l,block,stack)
        out = s.model.generate(batch,attention_mask=torch.ones_like(batch),do_sample=False,
            max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
            return_dict_in_generate=True,output_logits=True)
    logits = out.logits[0].float().reshape(len(names),n,-1)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    texts = s.tok.batch_decode(out.sequences[:,x.size(1):],skip_special_tokens=True)
    scores = {}
    if trace:
        for l in range(20,32):
            for offset in (0,-1):
                for h,v in enumerate(changes[l,offset].mean(1).T.cpu().tolist()):
                    scores[l,h+offset] = dict(zip(names,v))
    return texts,logits,scores


def chunks(configs,n):
    fixed = ["clean"]+(["A"] if any("only" in c for c in configs.values()) else [])
    names = [name for name in configs if name not in fixed]
    size = max(1,48//n-len(fixed))
    for start in range(0,len(names),size):
        yield fixed+names[start:start+size], len(fixed) if start else 0


def run(model,s,ids,widths,args,root,status):
    status("gate")
    rows = panels()
    xs,groups = {},{}
    for a,r in enumerate(rows):
        x = encode_prompt(s.tok,r["question"],s.style)[1].input_ids.cuda()
        xs[a] = x
        r["raw"] = s.answer(x)
        r["ok"] = hit(r["raw"],r["answer"])
        r["initial"] = s.tok.encode(r["answer"],add_special_tokens=False)[0]
        groups.setdefault(r["task"]+"_"+r["split"],{})[a] = r
        if a%20==19:
            logging.info("Clean %d/%d",a+1,len(rows))
    gates = {k:qualify(v) for k,v in groups.items()}
    atomic_json(root/"gate.json",dict(rows=rows,gates=gates))
    logging.info("Gates %s",gates)
    tasks = {k:v for k,v in groups.items() if gates[k]["eligible"]}
    (root/"trials.jsonl").touch()
    if not tasks:
        status("gate_failed")
        return
    words = list(dict.fromkeys(r["concept"] for r in rows))
    status("fit")
    maps,tokens = bank(model,s,ids,widths,words)
    cfg = conditions()
    atomic_json(root/"design.json",dict(words=words,tokens=tokens,configs=cfg))
    def panel(key,configs,stage,trace=False):
        group = tasks[key]
        summary = {k:[] for k in configs}
        traces = []
        for a,r in group.items():
            if not r["ok"]:
                continue
            targets = [b for b,t in group.items() if t["ok"] and t["answer"]!=r["answer"]]
            if key.startswith(("city","country")):
                targets = [b for b in targets if rows[b]["initial"]!=r["initial"]]
                targets = random.Random(190+a).sample(targets,min(2,len(targets)))
            if not targets:
                continue
            i = words.index(r["concept"])
            js = [words.index(rows[b]["concept"]) for b in targets]
            for keys,skip in chunks(configs,len(js)):
                sub = {k:configs[k] for k in keys}
                raw,logits,scores = evaluate(model,s,maps,xs[a],i,js,sub,trace)
                if trace:
                    traces.append(scores)
                with (root/"trials.jsonl").open("a") as f:
                    for m,k in enumerate(keys):
                        if m<skip:
                            continue
                        for q,b in enumerate(targets):
                            text = raw[m*len(js)+q]
                            val = logits[m,q,rows[b]["initial"]]-logits[m,q,r["initial"]]
                            rec = dict(stage=stage,task=key,source=a,target=b,name=k,raw=text,
                                kept=hit(text,r["answer"]),flip=hit(text,rows[b]["answer"]),margin=float(val))
                            f.write(json.dumps(rec)+"\n")
                            summary[k].append(rec)
            logging.info("%s %s source %d complete",stage,key,a)
        if not summary["clean"]:
            raise RuntimeError("No eligible trials")
        stats = {k:{field:mean(float(v[field]) for v in records) for field in ("kept","flip","margin")}
                 for k,records in summary.items()}
        return stats,traces

    results = {}
    basic = {k:cfg[k] for k in ("clean","top","four","res")}
    if "city_dev" in tasks:
        status("compensation_selection")
        zeros = {k:cfg[k] for k in ("clean","zeroA","zeroB","zeroC","zeroD","zero4")}
        dev,signals = panel("city_dev",zeros,"selection",True)
        results["selection"] = dev
        ranks = {}
        for k in list(zeros)[1:]:
            layer = max(l for l,h in zeros[k]["zero"])
            ordered = sorted([(mean(t[p][k] for t in signals),p) for p in signals[0] if p[0]>layer],
                             reverse=True)
            ranks[k] = ordered
            picked = [p for val,p in ordered[:3] if val>0]
            cfg[k+"_clamp"] = dict(**zeros[k],restore=picked)
            cfg[k+"_control"] = dict(**zeros[k],restore=[p for val,p in ordered[len(ordered)//2:len(ordered)//2+len(picked)]])
        atomic_json(root/"compensation.json",ranks)
        status("prune")
        rng = random.Random(912)
        pool = [p for p in SITES if p not in TOP]
        rng.shuffle(pool)
        mask = []
        history = []
        for step in range(10):
            candidate = mask+pool[step*40:step*40+40]
            trial = dict(clean={},top=dict(edit=TOP),pruned=dict(zero=candidate),
                         pruned_swap=dict(zero=candidate,edit=TOP))
            stats,_ = panel("city_dev",trial,f"prune{step}")
            ok = (stats["pruned"]["kept"]>=stats["clean"]["kept"]-.05-1e-8 and
                  stats["pruned_swap"]["flip"]>=stats["top"]["flip"]-.05-1e-8 and
                  stats["pruned"]["margin"]<=stats["clean"]["margin"]+2 and
                  stats["pruned_swap"]["margin"]>=stats["top"]["margin"]-2)
            if ok:
                mask = candidate
            history.append(dict(step=step,candidate=candidate,accepted=ok,stats=stats))
            atomic_json(root/"pruning.json",history)
            logging.info("Pruning step %d accepted=%s disabled=%d",step,ok,len(mask))
        cfg.update(pruned=dict(zero=mask),pruned_swap=dict(zero=mask,edit=TOP))
    atomic_json(root/"frozen.json",cfg)
    for key in tasks:
        status(key)
        conditions_used = cfg if key=="city_test" else basic
        results[key],_ = panel(key,conditions_used,"evaluation")
        atomic_json(root/"summary.json",results)
