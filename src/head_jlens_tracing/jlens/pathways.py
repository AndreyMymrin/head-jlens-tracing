"""Four development experiments sharing one frozen model and pooled lens."""
from contextlib import ExitStack
import logging
import random

import torch
import torch.nn.functional as F

from .circuits import pair_ids, projection
from .fit_9b import atomic_json, digest
from .merlo.fit import _atomic_save
from .universal import capture, mixer
from ..datasets.boxes import COLORS
from ..experiments.expanded import approved_split, read
from ..experiments.pipeline import parse
from ..experiments.replication import forms
from ..experiments.three_hop import inputs

HEADS = [(23,0),(23,7),(27,11),(27,6),(27,5),(27,0),(26,17)]
SWEEPS = [(23,0),(27,11),(27,6)]
METHODS = ["full","contrast","plane","swap","remainder","random"]
ALPHAS = [0,.25,.5,.75,1,1.5,2]
RESTORE = ["full","direct","mlp","attention","delta","mixers"]
BANDS = ["head","group",27,25,23,19]
BATCH = 4


def flip(x):
    return x.reshape(2,2,*x.shape[1:]).flip(1).reshape_as(x)


def swap(z, old, new):
    a,b = F.normalize(old,dim=-1),F.normalize(new,dim=-1)
    return (z*a).sum(-1,keepdim=True)*(b-a)


def directions(z, g, noise):
    delta = flip(z)-z
    old,new = g.unbind(1)
    basis = torch.linalg.pinv(g)
    def plane(x):
        return (basis @ (g @ x.unsqueeze(-1))).squeeze(-1)
    component = plane(delta)
    rnd = F.normalize(noise-plane(noise),dim=-1)*component.norm(dim=-1,keepdim=True)
    return dict(full=delta,contrast=projection(delta,new-old),plane=component,
                swap=swap(z,old,new),remainder=delta-component,random=rnd)


def schedules():
    global_plan = [(h,p,mode,1) for h in HEADS for p in (0,1)
                   for mode in ("full","matched")]
    sweep = [(h,1,m,a) for h in SWEEPS for m in METHODS for a in ALPHAS[1:]]
    return dict(response=global_plan,
                bypass=[(h,1,r,1) for h in SWEEPS for r in RESTORE],
                comparison=sweep,
                positive=[(field,band,randomized) for field in (0,1)
                          for band in BANDS for randomized in (False,True)])


def prepare(model, widths, mats, u):
    maps,sites = {},[]
    for i in range(23,32):
        block = model.layers[i]
        proj,kind = mixer(block)
        w = widths[kind]
        head = (mats["A",i] @ proj.weight.float()).reshape(256,-1,w).permute(1,2,0).contiguous()
        mlp = mats["B",i] if i<31 else u
        maps[i] = (proj,kind,head,mlp)
        if i>23:
            sites.extend((i,h) for h in range(len(head)))
        sites.append((i,"mlp"))
    return maps,sites


def scene(s,f,labels):
    entries = [inputs(s,f,o,r,False) for r in range(2) for o in range(2)]
    ids = torch.cat([v[0] for v in entries])
    if not all(pos==entries[0][1] for _,pos in entries):
        raise ValueError("Unaligned prompts")
    pairs = torch.tensor([pair_ids(f,r,labels) for r in range(2)],device=ids.device)
    # Rule, owner, concept, old/new
    pairs = torch.stack([pairs,pairs.flip(-1)],1).flatten(0,1)
    tokens = [forms(s,ids[:1],c) for c in f["colors"][:2]]
    return ids,entries[0][1],pairs,tokens


def margin(logits,tokens):
    values = [logits[...,t].logsumexp(-1) for t in tokens]
    return (values[1]-values[0])*logits.new_tensor([1,-1,-1,1])


def block_scores(data,maps,pos,pairs,full):
    parts,metrics = [],[]
    for i,(_,_,head,mlp) in maps.items():
        def add(z,g):
            x = z.reshape(-1,4,2,*g.shape[:2])
            diff = x[1:]-x[:1]
            donor = flip(x[0])-x[0]
            raw = torch.einsum("brphw,hwv->brphv",diff,g)
            if full:
                parts.append(((raw[:,::2]-raw[:,1::2])/2).mean(1))
            idx = pairs.reshape(1,4,1,1,6).expand(*raw.shape[:-1],6)
            ctr = raw.gather(-1,idx).unflatten(-1,(3,2)).diff(dim=-1).squeeze(-1)
            metrics.append(torch.cat([ctr,diff.norm(dim=-1,keepdim=True),
                F.cosine_similarity(diff,donor,dim=-1).unsqueeze(-1)],-1))
        if i>23:
            add(data["z",i][:,pos].float(),head)
        add(data["B",i][:,pos].float()-data["A",i][:,pos].float(),mlp.T[None])
    return torch.cat(metrics,-2),torch.cat(parts,-2) if full else None


def patch_hooks(stack,batch,maps,controls,pos,pairs,noises,stage):
    norms = {}
    for layer in sorted({h[0] for h,_,_,_ in batch}):
        proj,kind,head,_ = maps[layer]
        def hook(_,args,i=layer,g=head):
            z = args[0].clone()
            w = g.shape[1]
            for j,(h,p,mode,alpha) in enumerate(batch):
                if h[0]!=i:
                    continue
                target = controls[h] if mode=="matched" else h
                def clean(k):
                    return z[:4,pos[p],k*w:(k+1)*w].float()
                base = clean(target[1])
                change = flip(base)-base
                if mode=="matched":
                    src = clean(h[1])
                    change = F.normalize(change,dim=-1)*(flip(src)-src).norm(dim=-1,keepdim=True)
                if stage=="comparison":
                    axis = g[h[1]].T[pairs[:,int(h==(27,6))]]
                    change = directions(base,axis,noises[h])[mode]*alpha
                sl = slice(target[1]*w,(target[1]+1)*w)
                z[4*j+4:4*j+8,pos[p],sl] = (base+change).to(z)
                norms[j] = change.norm(dim=-1)
            return (z,*args[1:])
        stack.callback(proj.register_forward_pre_hook(hook).remove)
    return norms


def restore_hooks(stack,model,maps,batch):
    writes = {}
    for i,(proj,kind,_,_) in maps.items():
        for mod,name in [(proj,kind),(model.layers[i].mlp,"mlp")]:
            def restore(_,args,out,l=i,k=name):
                z = out.clone()
                for j,((sender,_),_,op,_) in enumerate(batch):
                    if l<sender or (l==sender and k!="mlp"):
                        continue
                    if op in ("direct",k) or (op=="mixers" and k!="mlp"):
                        z[j*4+4:j*4+8] = z[:4]
                writes[l,k] = z[:,-1].float().reshape(-1,4,z.shape[-1])
                return z
            stack.callback(mod.register_forward_hook(restore).remove)
    return writes


def run_patches(model,s,case,maps,controls,plan,stage,noises):
    ids,pos,pairs,tokens = case
    records = []
    def logits(x):
        return s.model.lm_head(s.model.model.norm(x)).float()
    for start in range(0,len(plan),BATCH):
        batch = plan[start:start+BATCH]
        with ExitStack() as stack:
            norms = patch_hooks(stack,batch,maps,controls,pos,pairs,noises,stage)
            if stage=="bypass":
                writes = restore_hooks(stack,model,maps,batch)
            data = capture(model,ids.repeat(len(batch)+1,1))
        final = data["B",31][:,-1].reshape(-1,4,data["B",31].size(-1))
        scores = logits(final)
        m = margin(scores,tokens)
        row = dict(change=m[1:]-m[:1],clean=m[:1].expand(len(batch),4),
                   top=scores[1:].argmax(-1),clean_top=scores[:1].argmax(-1).expand(len(batch),4),
                   norm=torch.stack([norms[j] for j in range(len(batch))]))
        if stage=="bypass":
            total = final[1:].float()-final[:1].float()
            parts = torch.stack([v[1:]-v[:1] for v in writes.values()],2)
            direct = torch.stack([parts[j,:,2*(h[0]-23)] for j,(h,*_) in enumerate(batch)])
            downstream = (final[1:].float()-direct).to(final.dtype)
            row.update(parts=parts[[j for j,t in enumerate(batch) if t[2]=='full']],delta=total,roundoff=(total-parts.sum(2)).norm(dim=-1),
                       downstream=margin(logits(downstream),tokens)-m[:1])
        else:
            metrics,vocab = block_scores(data,maps,pos,pairs,stage=="response")
            row["metrics"] = metrics
            if vocab is not None:
                row["vocab"] = vocab.half()
            if stage=="comparison":
                coord = []
                for j,(h,p,mode,alpha) in enumerate(batch):
                    g = maps[h[0]][2][h[1]].T[pairs[:,int(h==(27,6))]]
                    w = g.shape[-1]
                    z = data["z",h[0]][:,pos[p],h[1]*w:(h[1]+1)*w].float()
                    base = z[:4]
                    coord.append(torch.einsum("brw,rkw->brk",
                        torch.stack([base,flip(base),z[4*j+4:4*j+8]]),g))
                row["coordinates"] = torch.stack(coord)
        records.append(row)
        del data
    result = {k:torch.cat([rec[k] for rec in records]) for k in records[0]}
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite patch")
    return {k:v.cpu() for k,v in result.items()}

def control_edit(x,axes,randomized,noise):
    source,target = axes.unbind(1)
    change = swap(x,source[:,None],target[:,None])
    if randomized:
        v = noise.expand_as(source)
        v = v-(torch.linalg.pinv(axes) @ (axes @ v[...,None])).squeeze(-1)
        change = F.normalize(v,dim=-1)[:,None]*change.norm(dim=-1,keepdim=True)
    return x+change


def positive(model,s,case,maps,mats,plan,f,gen):
    ids,pos,pairs,tokens = case
    records = []
    for start in range(0,len(plan),BATCH):
        batch = plan[start:start+BATCH]
        signals,seen = {},set()
        def install(i,head_level):
            mod = maps[27][0] if head_level else model.layers[i]
            def edit(x):
                tag = (i,head_level)
                if tag in seen:
                    return x
                seen.add(tag)
                if x.size(1)!=ids.size(1):
                    raise ValueError("Unexpected prefill")
                z = x.clone()
                for j,(field,band,rnd) in enumerate(batch):
                    rows = slice(4*j+4,4*j+8)
                    if head_level:
                        if band not in ("head","group"):
                            continue
                        group = [6,5,0] if field else [11,1,14]
                        for h in group[:1 if band=="head" else 3]:
                            g = maps[27][2][h].T
                            sl = slice(h*g.size(1),(h+1)*g.size(1))
                            z[rows,:,sl] = control_edit(z[rows,:,sl].float(),g[pairs[:,field]],rnd,
                                torch.randn(g.size(1),generator=gen).to(x.device))
                    elif isinstance(band,int) and band<=i<=27:
                        g = mats["B",i]
                        z[rows] = control_edit(z[rows].float(),g[pairs[:,field]],rnd,
                            torch.randn(g.size(1),generator=gen).to(x.device))
                if not head_level:
                    g = mats["B",i][pairs]
                    signals[i] = torch.einsum("brpd,rckd->brpck",
                        z[:,pos].float().reshape(-1,4,2,z.size(-1)),g).diff(dim=-1).squeeze(-1)
                return z
            def output(_,args,out):
                return (edit(out[0]),*out[1:]) if isinstance(out,tuple) else edit(out)
            if head_level:
                return mod.register_forward_pre_hook(lambda _,args:(edit(args[0]),*args[1:]))
            return mod.register_forward_hook(output)

        with ExitStack() as stack:
            stack.callback(install(27,True).remove)
            for i in range(19,31):
                stack.callback(install(i,False).remove)
            prompts = ids.repeat(1+len(batch),1)
            out = s.model.generate(prompts,attention_mask=torch.ones_like(prompts),do_sample=False,
                    max_new_tokens=8,use_cache=True,pad_token_id=s.tok.eos_token_id,
                    return_dict_in_generate=True,output_logits=True)
        if len(signals)!=12:
            raise RuntimeError("Missing intervention hook")
        raw = s.tok.batch_decode(out.sequences[:,ids.size(1):],skip_special_tokens=True)
        m = margin(out.logits[0].float().reshape(-1,4,out.logits[0].size(-1)),tokens)
        v = torch.stack([signals[i] for i in range(19,31)],2)
        if not torch.isfinite(v).all() or not torch.isfinite(m).all():
            raise ValueError("Invalid generated score")
        answers = [f["colors"][j] for j in (0,1,1,0)]
        for j in range(len(batch)):
            r = raw[4*j+4:4*j+8]
            records.append(dict(clean=raw[:4],patched=r,clean_correct=[
                parse(t,COLORS)==a for t,a in zip(raw[:4],answers)],donor_hit=[
                parse(t,COLORS)==a for t,a in zip(r,[answers[k^1] for k in range(4)])],
                margin_change=(m[j+1]-m[0]).tolist(),signals=(v[j+1]-v[0]).tolist()))
    return records


@torch.no_grad()
def run(model,s,doc,u,widths,args,root,status):
    selection = approved_split(args.gate_run)
    evaluation = approved_split(args.gate_run,"evaluation")
    panel = args.panel_run
    sha = read(panel/"artifacts.json")
    if (read(panel/"status.json")["status"]!="vocab256_complete"
        or digest(panel/"projected256.pt")!=sha["projected256.pt"]
        or digest(panel/"directions.pt")!=sha["directions.pt"]
        or not torch.allclose(torch.load(panel/"directions.pt",map_location="cpu",weights_only=True),
                              u.cpu(),rtol=1e-5,atol=1e-6)):
        raise ValueError("Wrong lens")
    mats = torch.load(panel/"projected256.pt",map_location=u.device,weights_only=True)
    labels = [r["label"] for r in doc["rows"]]
    maps,sites = prepare(model,widths,mats,u)
    rng = random.Random(2315)
    controls = {}
    for h in HEADS:
        choices = [(h[0],j) for j in range(len(maps[h[0]][2]))]
        controls[h] = rng.choice([c for c in choices if c not in HEADS and c not in controls.values()])
    plans = schedules()
    sets = dict(response=selection,bypass=evaluation,comparison=evaluation[:60],positive=evaluation[:60])
    atomic_json(root/"design.json",dict(plans=plans,controls=list(controls.items()),sites=sites,
        families=sets,fit=sha,seed=2315,metrics=["locker","item","color","norm","cosine"],
        positions=["subject","last"],valid=[[i>h[0] or (i==h[0] and k=="mlp")
            for i,k in sites] for h in HEADS],heads=HEADS))
    def process(stage,j):
        gen = torch.Generator().manual_seed(231500+j)
        f = sets[stage][j]
        case = scene(s,f,labels)
        if stage=="positive":
            return positive(model,s,case,maps,mats,plans[stage],f,gen)
        noise = {}
        for h in SWEEPS:
            z = torch.randn(2,maps[h[0]][2].size(1),generator=gen).to(u.device)
            noise[h] = torch.stack([z,-z],1).flatten(0,1)
        return run_patches(model,s,case,maps,controls,plans[stage],stage,noise)

    # Exercise every branch before starting the long scan. Keep these records.
    for stage in plans:
        (root/stage).mkdir()
    for pilot in (True,False):
        for stage,fs in sets.items():
            status(("pilot_" if pilot else "")+stage)
            for j in (range(1) if pilot else range(1,len(fs))):
                result = process(stage,j)
                path = root/stage/f"{j:03}"
                if stage=="positive":
                    atomic_json(path.with_suffix(".json"),result)
                else:
                    _atomic_save(result,str(path.with_suffix(".pt")))
                    compact = {k:v for k,v in result.items() if k not in ("parts","delta","vocab","metrics")}
                    if "metrics" in result:
                        compact["mean_metrics"] = result["metrics"].mean(1).half()
                    _atomic_save(compact,str(root/f"{stage}_{j:03}.pt"))
                logging.info("%s family %d/%d",stage,j+1,len(fs))
            if not pilot:
                status(stage+"_complete")
