"""Localize the country swap to residual, mixer, MLP and head writes."""
from contextlib import ExitStack
import json
import logging
import random

import torch
import torch.nn.functional as F

from .fit_9b import atomic_json, digest
from .parity import FACTS, LAYERS, prompt, correct
from .universal import capture, mixer, estimate

BAND = tuple(range(10,25))
CHECKSUM = "ff641883c3185d04745b38800838b556b03091a534c1f6e12d0f174709941be2"
SEED = 15122026
GROUPS = ((0,2,4,6),(1,3,5,7))


def development(i,j):
    return i%2==j%2


def swap(z,axes):
    # batch x positions x sites x width, batch x sites x old/new x width
    a,b = F.normalize(axes,dim=-1).unbind(2)
    return (z*a[:,None]).sum(-1,keepdim=True)*(b-a)[:,None]


def rank(values):
    # source prompts x heads x country scores
    terms = [(values[i,:,i]-values[i,:,j])-(values[j,:,i]-values[j,:,j])
             for group in GROUPS for i in group for j in group if i<j]
    return torch.stack(terms).mean(0)


def plan(ranks):
    rng = random.Random(SEED)
    configs = {}
    def add(name,kind,layers,heads=None,noise=False):
        configs[name] = dict(kind=kind,layers=list(layers),heads=heads,noise=noise)
    for kind in ("residual","mixer","mlp","heads"):
        add(kind,kind,BAND)
        for l in BAND:
            add(f"{kind}_{l}",kind,[l])
    add("residual_noise","residual",BAND,noise=True)
    for name in ("attention","delta"):
        add(name,"mixer",[l for l in BAND if (l%4==3)==(name=="attention")])
    global_order = sorted(((l,h) for l in BAND for h in range(len(ranks[l]))),
                          key=lambda k:-ranks[k[0]][k[1]])
    for n in (1,4,16,40):
        picked = global_order[:n]
        groups = {l:[h for i,h in picked if i==l] for l in sorted(set(i for i,_ in picked))}
        add(f"top{n}","heads",groups,groups)
        for trial in range(3):
            rand = {l:rng.sample(range(len(ranks[l])),len(hs)) for l,hs in groups.items()}
            add(f"random{n}_{trial}","heads",rand,rand)
    for frac in (10,25,50):
        groups = {}
        for l in BAND:
            order = sorted(range(len(ranks[l])),key=lambda h:-ranks[l][h])
            groups[l] = order[:max(1,round(len(order)*frac/100))]
        add(f"percent{frac}","heads",BAND,groups)
        for trial in range(3):
            rand = {l:rng.sample(range(len(ranks[l])),len(groups[l])) for l in BAND}
            add(f"control{frac}_{trial}","heads",BAND,rand)
    for l in BAND:
        h = max(range(len(ranks[l])),key=lambda k:ranks[l][k])
        add(f"single_{l}","heads",[l],{l:[h]})
    add("layer_winners","heads",BAND,{l:configs[f"single_{l}"]["heads"][l] for l in BAND})
    return configs


def subsets(configs):
    from itertools import combinations
    out = {}
    four = [(l,h) for l,hs in configs["top4"]["heads"].items() for h in hs]
    for n in range(1,5):
        for subset in combinations(four,n):
            groups = {l:[h for i,h in subset if i==l] for l,_ in subset}
            name = "+".join(f"L{l}H{h}" for l,h in subset)
            out[name] = dict(kind="heads",layers=list(groups),heads=groups,noise=False)
    for n in (4,16):
        ref = configs[f"top{n}"]
        out[f"top{n}"] = ref
        for j in range(3):
            rand = configs[f"random{n}_{j}"]
            out[f"scaled{n}_{j}"] = dict(rand,match=ref["heads"])
            out[f"noise{n}_{j}"] = dict(ref,match=ref["heads"],rotate=j)
    return out


def fit(model,s,ids,widths,prior,root):
    path = prior/"directions.pt"
    if digest(path)!=CHECKSUM:
        raise ValueError("Unexpected country bank")
    old = torch.load(path,weights_only=True,map_location="cuda")["pooled32"]
    tokens = [s.tok.encode(" "+c,add_special_tokens=False) for c,_,_ in FACTS]
    if not all(len(t)==1 for t in tokens):
        raise ValueError("Token mismatch")
    u = s.model.lm_head.weight[[t[0] for t in tokens]].float()*(1+s.model.model.norm.weight.float())
    mats = estimate(model,ids,u,8)
    maps,errors = {},{}
    for l in BAND:
        proj,kind = mixer(model.layers[l])
        if (kind=="attention")!=(l%4==3):
            raise ValueError("Unexpected mixer schedule")
        a = mats["A",l].cuda()
        b = old[LAYERS.index(l)]
        errors[l] = float((mats["B",l].cuda()-b).norm()/b.norm())
        g = (a @ proj.weight.float()).reshape(8,-1,widths[kind]).transpose(0,1).contiguous()
        maps[l] = dict(residual=b[None],mlp=b[None],mixer=a[None],heads=g)
    atomic_json(root/"refit.json",errors)
    if not all(v<0.01 for v in errors.values()):
        raise RuntimeError("Country bank drift")
    return maps


@torch.no_grad()
def select(model,s,maps):
    values = {l:[] for l in BAND}
    for i in range(8):
        data = capture(model,prompt(s,i,1))
        for l in BAND:
            g = maps[l]["heads"]
            z = data["z",l][0].float().mean(0).reshape(len(g),-1)
            values[l].append(torch.einsum("hw,hcw->hc",z,g))
        del data
    return {l:rank(torch.stack(v)).tolist() for l,v in values.items()}


def install(stack,model,maps,batch,source,targets,device):
    used,norms = set(),{}
    jobs = {}
    for j,cfg in enumerate(batch):
        for l in cfg["layers"]:
            jobs.setdefault((l,cfg["kind"]),[]).append(j)
    def attach(l,kind,indices):
        proj,_ = mixer(model.layers[l])
        mod = dict(residual=model.layers[l],mlp=model.layers[l].mlp,
                   mixer=proj,heads=proj)[kind]
        key = (l,kind)
        g = maps[l][kind]
        n = len(targets)
        axes = torch.stack([g[:,source].expand(n,-1,-1),g[:,targets].transpose(0,1)],2)
        def apply(x):
            if key in used:
                return x
            used.add(key)
            out = x.clone()
            for j in indices:
                sl = slice(j*n,(j+1)*n)
                z = x[sl].float().reshape(n,x.size(1),len(g),-1)
                delta = swap(z,axes)
                match = batch[j].get("match")
                if match is not None:
                    mask = z.new_zeros(len(g))
                    mask[match[l]] = 1
                    target_norm = F.linear((delta*mask[None,None,:,None]).flatten(2),
                                           proj.weight.float()).norm(dim=-1)
                hs = batch[j]["heads"]
                if hs is not None:
                    mask = z.new_zeros(len(g))
                    mask[hs[l]] = 1
                    delta *= mask[None,None,:,None]
                if match is not None:
                    if "rotate" in batch[j]:
                        rnd = torch.Generator().manual_seed(SEED+1000*batch[j]["rotate"]+100*source+l)
                        noise = torch.randn(n,1,len(g),g.size(-1),generator=rnd).to(device)
                        delta = F.normalize(noise,dim=-1)*delta.norm(dim=-1,keepdim=True)
                    norm = F.linear(delta.flatten(2),proj.weight.float()).norm(dim=-1)
                    delta = delta*(target_norm/norm.clamp_min(1e-8))[:,:,None,None]
                if batch[j]["noise"]:
                    noise = torch.randn(n,1,1,z.size(-1),generator=torch.Generator().manual_seed(
                        SEED+100*source+l)).to(device)
                    delta = F.normalize(noise,dim=-1)*delta.norm(dim=-1,keepdim=True)
                out[sl] = (z+delta).reshape_as(x[sl]).to(x)
                write = delta.flatten(2)
                if kind=="heads":
                    write = F.linear(write,proj.weight.float())
                norms[j,l] = write.norm(dim=-1).mean(1)
            return out
        def post(_,args,out):
            return (apply(out[0]),*out[1:]) if isinstance(out,tuple) else apply(out)
        if kind=="heads":
            handle = mod.register_forward_pre_hook(lambda _,args:(apply(args[0]),*args[1:]))
        else:
            handle = mod.register_forward_hook(post)
        stack.callback(handle.remove)
    for key,indices in jobs.items():
        attach(*key,indices)
    return norms


@torch.no_grad()
def gen(model,s,maps,i,t,batch):
    targets = [j for j in range(8) if j!=i]
    ids = prompt(s,i,t).repeat(7*len(batch),1)
    with ExitStack() as stack:
        norms = install(stack,model,maps,batch,i,targets,ids.device)
        out = s.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,
            max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
            return_dict_in_generate=True,output_logits=True)
    logits = out.logits[0].float()
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    texts = s.tok.batch_decode(out.sequences[:,ids.size(1):],skip_special_tokens=True)
    for j,cfg in enumerate(batch):
        raw = texts[7*j:7*j+7]
        size = torch.stack([norms[j,l] for l in cfg["layers"]]).sum(0)
        if not torch.isfinite(size).all():
            raise ValueError("Invalid write")
        yield dict(task=t,source=i,targets=targets,raw=raw,norm=size.tolist(),
            hits=[correct(a,FACTS[k][2]) for a,k in zip(raw,targets)],
            kept=[correct(a,FACTS[i][2]) for a in raw],
            top=logits[7*j:7*j+7].argmax(1).tolist())


def run(model,s,ids,widths,args,root,status):
    status("clean")
    clean = [[s.answer(prompt(s,i,t)) for i in range(8)] for t in (0,1)]
    atomic_json(root/"clean.json",clean)
    if not all(correct(a,FACTS[i][2]) for task in clean for i,a in enumerate(task)):
        raise ValueError("Clean baseline changed")
    status("fit")
    maps = fit(model,s,ids,widths,args.panel_run,root)
    ranks = select(model,s,maps)
    configs = plan(ranks)
    if args.stage=="subsets":
        configs = subsets(configs)
    atomic_json(root/"design.json",dict(facts=FACTS,groups=GROUPS,seed=SEED,
        ranks=ranks,configs=configs,sha256=CHECKSUM))
    status("localize")
    names = list(configs)
    for t in (1,0):
        for i in range(8):
            for start in range(0,len(names),4):
                keys = names[start:start+4]
                rows = gen(model,s,maps,i,t,[configs[k] for k in keys])
                with (root/"trials.jsonl").open("a",encoding="utf8") as file:
                    for k,row in zip(keys,rows,strict=True):
                        file.write(json.dumps(dict(name=k,**row))+"\n")
            logging.info("Implicit=%d source %d/8, %d conditions",t,i+1,len(names))
