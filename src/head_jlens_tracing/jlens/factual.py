"""Frozen country circuit tests. All interventions are prefill-only."""
import json
import logging
import random
from contextlib import ExitStack
from itertools import combinations

import torch

from .fit_9b import atomic_json
from .localize import BAND, swap, SEED
from .parity import FACTS, correct, prompt
from .universal import estimate, mixer
from ..inference import encode_prompt

FOUR = [(20,4),(23,8),(23,9),(24,30)]
TOP = [(l,h) for l,hs in {17:[14,15],18:[24,25],19:[11,2],20:[4,5,29],
                           22:[15],23:[8,9,0],24:[30,23,21]}.items() for h in hs]
EXTRA = [("Brazil","Salvador","Brasilia"),("India","Mumbai","New Delhi"),
         ("Australia","Sydney","Canberra"),("Russia","Kazan","Moscow"),
         ("Mexico","Cancun","Mexico City"),("Turkey","Istanbul","Ankara"),
         ("Sweden","Gothenburg","Stockholm"),("Egypt","Alexandria","Cairo"),
         ("Poland","Krakow","Warsaw"),("Argentina","Cordoba","Buenos Aires")]
TASKS = {
    "language": ("most widely spoken native language","language",
        ["French","German","Italian","Spanish","Japanese","Mandarin","Portuguese","English"]),
    "currency": ("official currency","currency",
        ["Euro"]*4+["Yen","Yuan","Euro","Canadian dollar"]),
    "continent": ("continent","continent",
        ["Europe"]*4+["Asia","Asia","Europe","North America"]),
}
ALIASES = {"Mandarin":["Chinese","Mandarin Chinese"],"Yen":["Japanese yen"],
           "Yuan":["Chinese yuan","Renminbi"],"Canadian dollar":["CAD"],
           "Brasilia":["Brasilia","Bras\u00edlia"]}


def hit(a,y):
    return any(correct(a,b) for b in [y]+ALIASES.get(y,[]))


def design(sites):
    out = {"clean":{}, "top16":dict(edit=TOP), "residual":dict(res=True)}
    for n in range(1,5):
        for subset in combinations(range(4),n):
            name = "".join("ABCD"[i] for i in subset)
            hs = [FOUR[i] for i in subset]
            out[name] = dict(edit=hs)
            if n in (1,4):
                for dose in (.25,.5,.75,1.25,1.5,2):
                    out[f"{name}@{dose}"] = dict(edit=hs,dose=dose)
    for k,hs in zip(["A","B","C","D","4","16"],[[h] for h in FOUR]+[FOUR,TOP]):
        out["zero"+k] = dict(zero=hs)
        out["res_restore"+k] = dict(res=True,restore=hs)
        out["top_minus"+k] = dict(edit=[h for h in TOP if h not in hs])
        out["top_restore"+k] = dict(edit=TOP,restore=hs)
    for k,idx in {"B":[1],"C":[2],"BC":[1,2],"D":[3],"BCD":[1,2,3]}.items():
        out["A_restore"+k] = dict(edit=FOUR[:1],restore=[FOUR[i] for i in idx])
    for scope in ("band","global"):
        pool = [p for p in sites if p not in TOP and (scope=="global" or p[0] in BAND)]
        for trial in range(3):
            order = random.Random(SEED+trial).sample(pool,len(pool))
            for pct in (1,5,10,20,30,50,75,90,100):
                if trial and pct==100:
                    continue
                mask = order[:round(len(pool)*pct/100)]
                for mode in ("plain","swap"):
                    out[f"{scope}_{mode}_{trial}_{pct}"] = dict(zero=mask,edit=TOP if mode=="swap" else [])
    return out


def bank(model,s,ids,widths,words):
    tokens = [s.tok.encode(" "+w,add_special_tokens=False) for w in words]
    # Multi-token capitals use the mean of their token readouts.
    w = s.model.lm_head.weight.detach()
    u = torch.stack([w[t].float().mean(0) for t in tokens])*(1+s.model.model.norm.weight.detach().float())
    mats = estimate(model,ids,u,8)
    maps = {}
    for l,block in enumerate(model.layers):
        proj,kind = mixer(block)
        a = mats["A",l].cuda()
        g = (a @ proj.weight.detach().float()).reshape(len(words),-1,widths[kind]).transpose(0,1)
        maps[l] = (g.contiguous(),(u if l==31 else mats["B",l].cuda()))
    return maps,tokens


@torch.no_grad()
def batch(model,s,maps,ids,i,targets,names,configs,clean,trace=False):
    n = len(targets)
    x = ids.repeat(n*len(names),1)
    used = set()
    scores = []
    def bind(l,block,stack):
        g,b = maps[l]
        proj,_ = mixer(block)
        def record(z,axes):
            # Batch, position, component, width. Contrast target minus source.
            d = axes[:,targets].transpose(0,1)-axes[:,i]
            v = z.float().reshape(len(names),n,z.size(1),len(axes),-1)
            scores.append(torch.einsum("knphw,nhw->knph",torch.stack(
                [v.mean(2),v[:,:,-1]],2),d))
        def pre(_,args):
            if (l,"z") in used:
                return
            used.add((l,"z"))
            z = args[0].reshape(len(names),n,x.size(1),len(g),-1).clone()
            if "clean" in names:
                clean[l] = z[names.index("clean"),:1].clone()
            for j,name in enumerate(names):
                cfg = configs[name]
                for field in ("edit","restore","zero"):
                    hs = [h for layer,h in cfg.get(field,[]) if layer==l]
                    if not hs:
                        continue
                    if field=="edit":
                        v = z[j][:, :, hs].float()
                        a = g[hs]
                        axes = torch.stack([a[:,i].expand(n,-1,-1),a[:,targets].transpose(0,1)],2)
                        z[j][:,:,hs] = (v+cfg.get("dose",1)*swap(v,axes)).to(z)
                    elif field=="restore":
                        z[j][:,:,hs] = clean[l][:,:,hs].expand(n,-1,-1,-1)
                    else:
                        z[j][:,:,hs] = 0
            flat = z.reshape_as(args[0])
            if trace and l>=20:
                record(flat,g[:,:8])
                record(flat,g[:,8:16])
            return (flat,*args[1:])
        def mlp(_,args,out):
            if (l,"m") not in used:
                used.add((l,"m"))
                record(out,b[None,:8])
                record(out,b[None,8:16])
        def post(_,args,out):
            if (l,"b") in used:
                return
            used.add((l,"b"))
            v = out[0] if isinstance(out,tuple) else out
            y = v.clone()
            for j,name in enumerate(names):
                if configs[name].get("res"):
                    a = torch.stack([b[i].expand(n,-1),b[targets]],1)[:,None]
                    sl = slice(j*n,(j+1)*n)
                    h = v[sl].float()
                    y[sl] = (h+swap(h[:,:,None],a).squeeze(2)).to(y)
            return (y,*out[1:]) if isinstance(out,tuple) else y
        stack.callback(proj.register_forward_pre_hook(pre).remove)
        if trace and l>=20:
            stack.callback(block.mlp.register_forward_hook(mlp).remove)
        if l in BAND and any(configs[k].get("res") for k in names):
            stack.callback(block.register_forward_hook(post).remove)
    with ExitStack() as stack:
        for l,block in enumerate(model.layers):
            bind(l,block,stack)
        out = s.model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,
            max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
            return_dict_in_generate=True,output_logits=True)
    logits = out.logits[0].float().reshape(len(names),n,-1)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    texts = s.tok.batch_decode(out.sequences[:,x.size(1):],skip_special_tokens=True)
    trace_data = torch.stack([torch.cat(scores[k::2],-1) for k in (0,1)],2).cpu() if trace else None
    return texts,logits,trace_data


def run(model,s,ids,widths,args,root,status):
    status("gate")
    extra = [f for f in EXTRA if len(s.tok.encode(" "+f[0],add_special_tokens=False))==1][:8]
    words = [f[0] for f in FACTS]+[f[2] for f in FACTS]+[f[0] for f in extra]
    tasks = {}
    for t in (1,0):
        tasks["implicit" if t else "explicit"] = [(prompt(s,i,t),f[2],i) for i,f in enumerate(FACTS)]
    for key,(attr,label,answers) in TASKS.items():
        tasks[key] = []
        for i,(_,city,_) in enumerate(FACTS):
            text = (f"Which continent is the country that contains the city of {city} in?"
                    if key=="continent" else
                    f"What is the {attr} of the country that contains the city of {city}?")
            x = encode_prompt(s.tok,text+f" Answer with the {label} name only.",s.style)[1].input_ids.cuda()
            tasks[key].append((x,answers[i],i))
    tasks["new"] = []
    for i,(_,city,y) in enumerate(extra):
        text = f"What is the capital of the country that contains the city of {city}? Answer with the city name only."
        tasks["new"].append((encode_prompt(s.tok,text,s.style)[1].input_ids.cuda(),y,i+16))
    gate = {}
    for key,rows in tasks.items():
        answers = [s.answer(x) for x,_,_ in rows]
        valid = [hit(a,y) for a,(_,y,_) in zip(answers,rows)]
        pairs = [(i,j) for i,r in enumerate(rows) for j,t in enumerate(rows) if r[1]!=t[1]]
        passed = [(i,j) for i,j in pairs if valid[i] and valid[j]]
        gate[key] = dict(raw=answers,valid=valid,labels=[r[1] for r in rows],
                         prompts=[s.tok.decode(r[0][0]) for r in rows],
                         pairs=len(pairs),passed=passed,eligible=bool(pairs) and len(passed)>=.8*len(pairs))
        logging.info("%s clean %d/%d pairs",key,len(passed),len(pairs))
    atomic_json(root/"gate.json",gate)
    if not all(all(gate[k]["valid"]) for k in ("implicit","explicit")):
        raise ValueError("Clean baseline changed")
    status("fit")
    maps,tokens = bank(model,s,ids,widths,words)
    sites = [(l,h) for l,(g,_) in maps.items() for h in range(len(g))]
    configs = design(sites)
    trace_names = ["clean","A","B","C","D","A_restoreB","A_restoreBC","A_restoreD","ABCD","top16"]
    columns = [f"L{l}H{h}" if h>=0 else f"L{l}MLP" for l in range(20,32)
               for h in [*range(len(maps[l][0])),-1]]
    atomic_json(root/"design.json",dict(words=words,tokens=tokens,extra=extra,configs=configs,
        columns=columns,trace_names=trace_names,axes=["country","capital"],positions=["mean","last"]))
    for key,rows in tasks.items():
        if not gate[key]["eligible"]:
            continue
        status(key)
        core = key in ("implicit","explicit")
        names = trace_names+[k for k in configs if k not in trace_names] if core else ["clean","ABCD","top16","residual"]
        first = [s.tok.encode(y,add_special_tokens=False)[0] for _,y,_ in rows]
        if core and len(set(first))!=8:
            raise ValueError("Ambiguous initial tokens")
        for i,(x,y,src) in enumerate(rows):
            js = [j for a,j in gate[key]["passed"] if a==i]
            if not js:
                continue
            clean,parts = {},[]
            for start in range(0,len(names),5):
                group = names[start:start+5]
                tracing = core and start<len(trace_names)
                texts,logits,v = batch(model,s,maps,x,src,[rows[j][2] for j in js],group,configs,clean,tracing)
                if tracing:
                    parts.append(v)
                with (root/"trials.jsonl").open("a",encoding="utf8") as file:
                    for m,k in enumerate(group):
                        raw = texts[m*len(js):(m+1)*len(js)]
                        margin = logits[m,range(len(js)),[first[j] for j in js]]-logits[m,:,first[i]]
                        file.write(json.dumps(dict(task=key,i=i,js=js,name=k,raw=raw,
                            hits=[hit(a,rows[j][1]) for a,j in zip(raw,js)],
                            kept=[hit(a,y) for a in raw],margin=margin.tolist()))+"\n")
            if core:
                z = torch.cat(parts)
                if z.shape!=(len(trace_names),len(js),2,2,len(columns)) or not torch.isfinite(z).all():
                    raise ValueError("Trace shape or values invalid")
                torch.save(z,root/f"{key}_{i}.pt")
            logging.info("%s source %d/%d complete (%d conditions)",key,i+1,len(rows),len(names))
