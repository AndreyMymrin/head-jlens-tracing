"""Matched Anthropic fitting and factual country-coordinate swaps on Qwen."""
import json
import logging
import re
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from .fit_9b import atomic_json
from .omega import probes
from .universal import capture
from ..inference import encode_prompt

REV = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
FACTS = [("France","Lyon","Paris"),("Germany","Hamburg","Berlin"),
         ("Italy","Milan","Rome"),("Spain","Barcelona","Madrid"),
         ("Japan","Osaka","Tokyo"),("China","Shanghai","Beijing"),
         ("Portugal","Porto","Lisbon"),("Canada","Toronto","Ottawa")]
LAYERS = list(range(6,28))
BAND = (10,24)


def edit(x,g,method):
    if method=="old":
        a,b = F.normalize(g,dim=-1).unbind(1)
        return (x*a[:,None]).sum(-1,keepdim=True)*(b-a)[:,None]
    if method!="raw":
        g = F.normalize(g,dim=-1)
    if method=="reflection":
        u = F.normalize(g[:,1]-g[:,0],dim=-1)[:,None]
        return -2*(x*u).sum(-1,keepdim=True)*u
    c = x @ torch.linalg.pinv(g)
    return (c.flip(-1)-c) @ g


def correct(text,target):
    return bool(re.fullmatch(r"\s*"+re.escape(target)+r"[.!]?\s*",text,re.I))


def prompt(s,i,implicit):
    country,city,_ = FACTS[i]
    key = f"the country that contains the city of {city}" if implicit else country
    text = f"What is the capital of {key}? Answer with the city name only."
    return encode_prompt(s.tok,text,s.style)[1].input_ids.cuda()


def custom(model,ids,u,batch,mode):
    size = model.d_model if mode=="full" else len(u)
    out = torch.empty(len(LAYERS),size,model.d_model,device=u.device)
    data = capture(model,ids.expand(batch,-1))
    sources = [data["B",i] for i in LAYERS]
    target = data["B",31][:,16:-1].float()
    for start in range(0,size,batch):
        stop = min(size,start+batch)
        seed = torch.zeros_like(target[:,0])
        if mode=="full":
            seed[:stop-start,start:stop].fill_diagonal_(1)
        else:
            seed[:stop-start] = u[start:stop]
        grads = torch.autograd.grad(target.sum(1),sources,seed,retain_graph=stop<size)
        out[:,start:stop] = torch.stack([g[:stop-start,16:-1].float().mean(1) for g in grads])
        if mode=="full" and start%512==0:
            logging.info("Local full rows %d/%d",stop,size)
    return out


def omega(model,ids,u):
    data = capture(model,ids.expand(len(u),-1))
    target = (data["B",31][:,16:-1].float()*u[:,None]).sum(-1)
    sources = [data["B",i] for i in LAYERS]
    def back(r):
        return torch.stack([v[:,16:-1].float() for v in torch.autograd.grad(
            target,sources,r.expand_as(target),retain_graph=True)])
    pooled = back(torch.ones_like(target)).mean(2)
    same = torch.zeros_like(pooled)
    for r in probes(32,215,torch.float32)["orthogonal"][:16].to(u.device):
        same += (back(r)*r[:,None]).mean(2)/16
    return same,pooled-same


def fit(model,s,texts,ids,root):
    from jlens.fitting import jacobian_for_prompt
    from jlens.lens import JacobianLens
    token_ids = [s.tok.encode(" "+c,add_special_tokens=False) for c,_,_ in FACTS]
    if any(len(t)!=1 for t in token_ids):
        raise ValueError("Country token mismatch")
    u = s.model.lm_head.weight[[t[0] for t in token_ids]].float()*(1+s.model.model.norm.weight.float())
    prefix = ids[0][:,:49]
    if not torch.equal(prefix,model.encode(texts[0],max_length=49)) or prefix.size(1)!=49:
        raise ValueError("Prefix mismatch")
    logging.info("Official Jacobian, 4096 rows, one 49-token prefix")
    ref,n,count = jacobian_for_prompt(model,texts[0],LAYERS,dim_batch=16,max_seq_len=49)
    if (n,count)!=(49,32):
        raise ValueError("Mask mismatch")
    lens = JacobianLens(jacobians=ref,n_prompts=1,d_model=model.d_model)
    official = torch.stack([u @ ref[i].to(u.device) for i in LAYERS])
    local = custom(model,prefix,u,16,"full")
    projected = custom(model,prefix,u,8,"projected")
    d,f = omega(model,prefix,u)
    methods = dict(official=official,full=u@local,projected=projected,recombined=d+f)
    checks = {}
    for key,v in methods.items():
        checks[key] = dict(relative=((v-official).norm(dim=-1)/official.norm(dim=-1)).tolist(),
                           cosine=F.cosine_similarity(v,official,dim=-1).tolist())
    residual = capture_for_readout(model,prefix)
    for j,l in enumerate(LAYERS):
        a = lens.transport(residual[j],l)
        b = residual[j] @ local[j].T
        checks[str(l)] = dict(matrix_rel=float((local[j]-ref[l].to(u.device)).norm()/local[j].norm()),
            transport_rel=float((a-b).norm()/a.norm()),
            max_logit_error=float((model.unembed(a)-model.unembed(b)).abs().max()))
    atomic_json(root/"checks.json",checks)
    del local,lens,ref
    mean = torch.zeros_like(official)
    for j,x in enumerate(ids):
        mean += custom(model,x,u,8,"projected")/len(ids)
        if j%8==7:
            logging.info("Projected fit %d/%d",j+1,len(ids))
    methods["pooled32"] = mean
    if not all(torch.isfinite(v).all() for v in methods.values()):
        raise ValueError("Nonfinite directions")
    torch.save({k:v.cpu() for k,v in dict(**methods,same=d,future=f).items()},root/"directions.pt")
    return methods


@torch.no_grad()
def capture_for_readout(model,ids):
    data = capture(model,ids)
    return torch.stack([data["B",i][0,-1].float() for i in LAYERS])


@torch.no_grad()
def generate(model,s,ids,i,bank,method,band,alpha):
    targets = [j for j in range(len(FACTS)) if j!=i]
    x = ids.repeat(len(targets),1)
    seen,logs = set(),{}
    with ExitStack() as stack:
        def install(l):
            g = bank[l-LAYERS[0]]
            axes = torch.stack([g[i].expand(len(targets),-1),g[targets]],1)
            def hook(_,args,out):
                if l in seen:
                    return out
                seen.add(l)
                z = out[0] if isinstance(out,tuple) else out
                h = z.float()
                delta = edit(h,axes,method)
                if method=="random":
                    noise = torch.randn(len(targets),1,h.size(-1),
                        generator=torch.Generator().manual_seed(20261215+100*i+l)).to(h.device)
                    delta = F.normalize(noise,dim=-1)*delta.norm(dim=-1,keepdim=True)
                patched = (h+alpha*delta).to(z)
                contrast = axes[:,1]-axes[:,0]
                logs[l] = torch.stack([delta.norm(dim=-1).mean(1),
                    (h[:,-1]*contrast).sum(-1),(patched[:,-1].float()*contrast).sum(-1)],1)
                return (patched,*out[1:]) if isinstance(out,tuple) else patched
            stack.callback(model.layers[l].register_forward_hook(hook).remove)
        if bank is not None:
            for l in range(band[0],band[1]+1):
                install(l)
        def final(_,args,out):
            if 31 not in logs:
                z = out[0] if isinstance(out,tuple) else out
                logs[31] = z[:,-1].float()
        stack.callback(model.layers[31].register_forward_hook(final).remove)
        out = s.model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,
                  max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
                  return_dict_in_generate=True,output_logits=True)
    if bank is not None and len(seen)!=band[1]-band[0]+1:
        raise RuntimeError("Missing intervention")
    y = out.logits[0].float()
    if not torch.isfinite(y).all():
        raise ValueError("Invalid logits")
    raw = s.tok.batch_decode(out.sequences[:,x.size(1):],skip_special_tokens=True)
    last = logs.pop(31)
    row = dict(raw=raw,targets=targets,top=y.argmax(-1).tolist(),
        hits=[correct(t,FACTS[j][2]) for t,j in zip(raw,targets)],
        layers=torch.stack(list(logs.values())).tolist() if logs else [])
    return row,(y,last)


def run(model,s,texts,ids,root,status):
    from importlib.metadata import distribution
    version = json.loads(distribution("jlens").read_text("direct_url.json"))
    if version["vcs_info"]["commit_id"]!=REV:
        raise ValueError("Unexpected official revision")
    atomic_json(root/"design.json",dict(revision=version,facts=FACTS,layers=LAYERS,
        parity_band=BAND,primary="pooled32 unit 10-24 alpha 1",seed=20261215))
    records = []
    eligible = {}
    for task in (0,1):
        for i in range(len(FACTS)):
            clean,_ = generate(model,s,prompt(s,i,task),i,None,"clean",BAND,0)
            eligible[task,i] = all(correct(t,FACTS[i][2]) for t in clean["raw"])
            records.append(dict(task=task,source=i,name="clean",**clean))
        atomic_json(root/"clean.json",records)
        logging.info("Gate task %d correct %d/8",task,sum(eligible[task,i] for i in range(8)))
    active = [t for t in (0,1) if sum(eligible[t,i] for i in range(8))>=7]
    if not active:
        raise ValueError("Clean factual gate failed")
    status("fitting")
    methods = fit(model,s,texts,ids,root)
    status("interventions")
    plans = [(name,"unit",BAND,1) for name in methods]
    plans.append(("official","reflection",BAND,1))
    plans += [("pooled32",mode,band,alpha) for band in [BAND,(6,27),(19,27)]
              for mode in ("unit","random","raw","old") for alpha in (1,2)
              if (mode,band,alpha)!=("unit",BAND,1)]
    for task in active:
        for i in range(len(FACTS)):
            x = prompt(s,i,task)
            for name,mode,band,alpha in plans:
                row,(y,h) = generate(model,s,x,i,methods[name],mode,band,alpha)
                if name=="official" and mode=="unit":
                    ref_y,ref_h = y,h
                if band==BAND and alpha==1:
                    row.update(logit_max=(y-ref_y).abs().amax(1).tolist(),
                        residual_rel=((h-ref_h).norm(dim=1)/ref_h.norm(dim=1)).tolist())
                row.update(source=i,task=task,name=name,mode=mode,band=band,alpha=alpha,
                    valid=[eligible[task,i] and eligible[task,j] for j in row["targets"]])
                with (root/"trials.jsonl").open("a",encoding="utf8") as file:
                    file.write(json.dumps(row)+"\n")
            logging.info("Task %d source %d/8",task,i+1)
