"""Projected position-aware lens fitting with bounded GPU working sets."""
import json
import logging
from pathlib import Path

import torch

from .citybench import rfit
from .global_scan import capture, mixer, probes
from .fit_9b import atomic_json, digest
from .omega import VOCAB


def vocabulary(rows):
    terms = ["country","city","capital","currency","continent","national","money","geography",
             "government","population","language","bank","region","state","nation","cash","coin","map"]
    for row in rows:
        terms.extend((row["entity"],row["country"],row["answer"]))
    terms.extend(x["label"] for x in json.loads(VOCAB.read_bytes())["rows"])
    unique = list(dict.fromkeys(terms))
    if len(unique)<512:
        raise ValueError("Insufficient vocabulary")
    return unique[:512]


def fit_chunk(model,ids,u,widths,batch):
    keys = [(k,l) for l in range(32) for k in ("A","B") if (k,l)!=("B",31)]
    acc = u.new_zeros(2,len(keys),len(u),u.size(1))
    for p,x in enumerate(ids[:4]):
        if x.size(1)<49:
            raise ValueError("Need 32 valid positions")
        signs = probes(32,1612+p,torch.float32)["orthogonal"][:16].to(u)
        patterns = torch.cat([u.new_ones(1,32),signs])
        data = capture(model,x[:,:49].expand(batch,-1))
        target = data["B",31][:,16:48].float()
        src = [data[k] for k in keys]
        # Batch within a probe so no accumulation index can repeat.
        for j,v in enumerate(patterns):
            for start in range(0,len(u),batch):
                part = u[start:start+batch]
                seed = torch.zeros_like(target)
                seed[:len(part)] = v[:,None]*part[:,None]
                grads = torch.autograd.grad(target,src,seed,retain_graph=j<16 or start+batch<len(u))
                for k,g in enumerate(grads):
                    val = (g[:len(part),16:48].float()*v[:,None]).mean(1)
                    acc[int(j>0),k,start:start+batch] += val
                del grads
        del data,target,src
        logging.info("VJP text %d/4",p+1)
    acc[0] /= 4
    acc[1] /= 64
    result = {}
    for l,block in enumerate(model.layers):
        proj,kind = mixer(block)
        a = acc[:,keys.index(("A",l))]
        b = acc[:,keys.index(("B",l))] if l<31 else u.expand(2,-1,-1)
        for k,m in (("h",a),("m",b)):
            m = torch.cat([m,(m[0]-m[1])[None]])
            value = ((m@proj.weight.detach().float()).reshape(3,len(u),-1,widths[kind])
                     if k=="h" else m.unsqueeze(2))
            if not value.isfinite().all():
                raise ValueError("Invalid maps")
            result[l,k] = value.cpu().contiguous()
    return result


def fit(model,s,ids,widths,rows,args,root):
    words = vocabulary(rows)
    tokens = [s.tok.encode(" "+w,add_special_tokens=False) for w in words]
    W = s.model.lm_head.weight.detach()
    u = torch.stack([W[t].float().mean(0) for t in tokens])*(1+s.model.model.norm.weight.detach().float())
    jpp = Path(args.jpp)
    if digest(jpp)!="2b7e99817e66393a444e73d808a5ae79fadf87a2d085db789afb96b76d1d6e37":
        raise ValueError("Wrong J++ artifact")
    atomic_json(root/"words.json",dict(words=words,tokens=tokens))
    pieces = []
    for a in range(0,len(words),64):
        logging.info("Atlas fit %d/%d batch=%d",a+64,len(words),args.dim_batch)
        block = u[a:a+64]
        part = fit_chunk(model,ids,block,widths,args.dim_batch)
        part["R"] = rfit(model,ids,block,batch=args.dim_batch).cpu()
        pieces.append(part)
    bank = {k:torch.cat([p[k] for p in pieces],1) for k in pieces[0]}
    del pieces
    ck = torch.load(jpp,map_location="cpu",weights_only=True)["parameters"]["jacobians"]
    bank["Jpp"] = torch.stack([(u@ck[l].to(u)).cpu() for l in range(31)])
    for key in ("R","Jpp"):
        if not bank[key].isfinite().all():
            raise ValueError("Invalid residual maps")
    torch.save(bank,root/"crossed_maps.pt")
    if args.dim_batch>=4:
        bank = {k:v.cuda() for k,v in bank.items()}
    return words,bank


def summarize(scores,idx):
    values,indices = scores.topk(5,dim=-1)
    return dict(target=scores[...,idx].cpu(),top=indices.short().cpu(),values=values.cpu())


@torch.no_grad()
def atlas(model,x,bank,idx):
    data = capture(model,x,True)
    residual = torch.stack([data["B",l][0].float() for l in range(31)])
    out = {}
    for label in ("R","Jpp"):
        out[label] = summarize(torch.einsum("lpd,lcd->lpc",residual,bank[label].to(x.device)),idx)
    # Pooled MLP axes use the post-block residual anchor.
    J = torch.stack([bank[l,"m"][0,:,0].to(x.device) for l in range(31)])
    out["J"] = summarize(torch.einsum("lpd,lcd->lpc",residual,J),idx)
    for l in range(32):
        for kind,name in (("h","z"),("m","mlp")):
            g = bank[l,kind].to(x.device)
            z = data[name,l][0].float().reshape(x.size(1),g.size(2),-1)
            out[l,kind] = summarize(torch.einsum("phd,bchd->bphc",z,g),idx)
    return out
