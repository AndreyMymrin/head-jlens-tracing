"""Frozen three-stage Qwen circuit study."""
from contextlib import ExitStack
import logging
import torch

from .fit_9b import atomic_json, digest
from .merlo.fit import _atomic_save
from .omega import probes
from .universal import capture, mixer
from ..experiments.expanded import approved_split, read
from ..experiments.three_hop import inputs
from ..experiments.replication import forms

FIELDS = ("lockers", "items", "colors")
SENDERS = ((23,0), (27,11))
GROUP = ((27,6), (27,5), (27,0))
SPECIAL = (*GROUP, (23,7))
END = (31,14)
SITES = (*SENDERS, *SPECIAL, (29,9), END)


def fit(model, prompts, u, root):
    # Batch over concepts, not positions. Each gradient has axes concept, source, width.
    acc = {}
    for j, ids in enumerate(prompts):
        if ids.size(1)<81:
            raise ValueError("Short prefix")
        data = capture(model,ids[:,:81].expand(4,-1))
        sources = [data["A",i] for i in range(32)]
        y = data["B",31][:,16:80].float()
        signs = probes(64,7400+j,torch.float32)["orthogonal"][:16].to(u.device)
        for start in range(0,len(u),4):
            target = (y*u[start:start+4,None]).sum(-1)
            def vjp(r):
                gs = torch.autograd.grad(target,sources,r.expand_as(target),retain_graph=True)
                return torch.stack([g[:,16:80] for g in gs]).float()
            pooled = vjp(torch.ones_like(signs[0])).mean(2)
            same = torch.zeros_like(pooled)
            for r in signs:
                same += (vjp(r)*r[:,None]).mean(2)/16
            pack = {"pooled":pooled,"same":same,"future":pooled-same}
            if j<2:
                d,f = torch.zeros_like(pooled),torch.zeros_like(pooled)
                for q,r in enumerate(torch.eye(64,device=u.device)):
                    g = vjp(r)
                    d += g[:,:,q]/64
                    f += g[:,:,:q].sum(2)/64
                pack.update(exact_same=d,exact_future=f,pilot_same=same,pilot_future=pooled-same)
            for name,v in pack.items():
                if name not in acc:
                    acc[name] = u.new_zeros(32,len(u),u.shape[-1])
                acc[name][:,start:start+4] += v/(2 if "_" in name else len(prompts))
            logging.info("Omega fit text %d/%d concepts %d/%d",j+1,len(prompts),start+4,len(u))
        del data,sources,target,y
        if not all(torch.isfinite(v).all() for v in acc.values()):
            raise ValueError("Nonfinite fit")
        _atomic_save({k:v.cpu() for k,v in acc.items()},str(root/f"omega_{j+1:02}.pt"))
    return acc


def pair_ids(f, rule, labels):
    return [[labels.index(f[field][o ^ (rule if field!="lockers" else 0)]) for o in (0,1)]
            for field in FIELDS]


@torch.no_grad()
def rank(model,s,fs,labels,mats,widths,root):
    names = list(mats)
    sites, maps = [], []
    for i,block in enumerate(model.layers):
        proj,kind = mixer(block)
        w = widths[kind]
        mat = torch.stack([mats[n][i] for n in names]) @ proj.weight.float()
        maps.append(mat.reshape(len(names),len(labels),-1,w))
        sites.extend([i,h] for h in range(maps[-1].shape[2]))
    values = []
    for j,f in enumerate(fs):
        rules = []
        for r in (0,1):
            zs = []
            for o in (0,1):
                ids,pos = inputs(s,f,o,r,False)
                data = capture(model,ids)
                zs.append([data["z",i][0,pos].float() for i in range(32)])
                del data
            pairs = pair_ids(f,r,labels)
            pieces = []
            for i,m in enumerate(maps):
                delta = (zs[1][i]-zs[0][i]).reshape(2,*m.shape[-2:])
                score = torch.einsum("mchw,phw->mcph",m,delta)
                pieces.append(torch.stack([score[:,b]-score[:,a] for a,b in pairs],1))
            rules.append(torch.cat(pieces,-1))
        values.append(torch.stack(rules).mean(0).cpu())
        if j%25==0:
            logging.info("Omega ranking %d/%d",j+1,len(fs))
    x = torch.stack(values)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite rankings")
    _atomic_save(x,str(root/"rank.pt"))
    means = dict(zip(names,x.mean(0)))
    checks = {}
    for band in ("same","future"):
        a,b = (means[k+"_"+band] for k in ("exact","pilot"))
        k = len(sites)//10
        checks[band] = dict(top1=(a.argmax(-1)==b.argmax(-1)).tolist(),
            overlap=(a.topk(k).indices.unsqueeze(-1)==b.topk(k).indices.unsqueeze(-2)).any(-1).float().mean(-1).tolist(),
            relative=((a-b).norm(dim=-1)/a.norm(dim=-1).clamp_min(1e-12)).tolist())
    atomic_json(root/"rank.json",dict(sites=sites,methods=names,fields=FIELDS,
        families=[f["id"] for f in fs],checks=checks,means={n:v.tolist() for n,v in means.items()}))


def projection(delta, axis):
    return axis*((delta*axis).sum(-1,keepdim=True)/axis.square().sum(-1,keepdim=True).clamp_min(1e-20))


def plans(stage):
    if stage=="specialization":
        for group in [(h,) for h in SPECIAL]+[GROUP,SPECIAL]:
            for mode in ("full","zero"):
                yield mode,group,1,()
        return
    for sender,receivers in zip(SENDERS,(GROUP,((29,9),))):
        for p in (0,1):
            for mode in ("full","locker","random"):
                yield mode,(sender,),p,()
                if mode=="random":
                    continue
                for h in receivers:
                    yield mode,(sender,),p,(h,)
                if len(receivers)>1:
                    yield mode,(sender,),p,receivers
                else:
                    yield mode,(sender,),p,(END,)
                    yield mode,(sender,),p,(*receivers,END)


def apply_edits(module, edits):
    def hook(_,args):
        z = args[0].clone()
        for row,pos,sl,v in edits:
            z[row:row+2,pos,sl] = v.to(z)
        return (z,*args[1:])
    return module.register_forward_pre_hook(hook)


@torch.no_grad()
def run_stage(model,s,fs,labels,maps,root,stage):
    folder = root/stage
    folder.mkdir()
    schedule = list(plans(stage))
    atomic_json(folder/"schedule.json",schedule)
    rng = torch.Generator().manual_seed(415)
    for j,f in enumerate(fs):
        rows = []
        for same in ([False,True] if stage=="trace" and j<24 else [False]):
            for rule in (0,1):
                prompts = [inputs(s,f,o,rule,same) for o in (0,1)]
                if prompts[0][1]!=prompts[1][1] or prompts[0][0].shape!=prompts[1][0].shape:
                    raise ValueError("Unaligned ownership pair")
                pos = prompts[0][1]
                ids = torch.cat([v[0] for v in prompts])
                tokens = [forms(s,ids[:1],c) for c in f["colors"][:2]]
                pairs = pair_ids(f,rule,labels)
                axes = {h:torch.stack([m[b]-m[a] for a,b in pairs]) for h,(_,_,m) in maps.items()}
                def measure(count):
                    data = capture(model,ids.repeat(count,1))
                    logits = s.model.lm_head(s.model.model.norm(data["B",31][:,-1])).float()
                    margins = torch.stack([logits[:,t].logsumexp(-1) for t in tokens],1)
                    margin = (margins[:,1-rule]-margins[:,rule])
                    writes = {h:data["z",h[0]][:,pos].float()[...,sl] for h,(_,sl,_) in maps.items()}
                    scores = torch.stack([writes[h] @ axes[h].T for h in SITES],1)
                    if not torch.isfinite(scores).all() or not torch.isfinite(margin).all():
                        raise ValueError("Nonfinite intervention")
                    return writes,dict(margin=margin.tolist(),top=logits.argmax(-1).tolist(),scores=scores.tolist())
                clean,baseline = measure(7)
                clean = {h:z[:2] for h,z in clean.items()}
                baseline = {k:v[:2] for k,v in baseline.items()}
                changes = {}
                for h in SITES:
                    for p in (0,1):
                        z = clean[h][:,p]
                        delta = z.flip(0)-z
                        axis = axes[h][0]
                        part = projection(delta,axis)
                        noise = torch.randn(axis.shape,generator=rng).to(axis)
                        noise -= projection(noise,axis)
                        noise = noise/noise.norm().clamp_min(1e-12)*part[0].norm()
                        changes[h,p] = dict(full=z.flip(0),zero=torch.zeros_like(z),
                            locker=z+part,random=z+torch.stack([noise,-noise]),restore=z)
                outputs = []
                for start in range(0,len(schedule),6):
                    batch = schedule[start:start+6]
                    edits = {}
                    for row,(mode,group,p,restore) in enumerate(batch,1):
                        for h in (*group,*restore):
                            module,sl,_ = maps[h]
                            idx,op = (1,"restore") if h in restore else (p,mode)
                            edits.setdefault(module,[]).append((2*row,pos[idx],sl,changes[h,idx][op]))
                    with ExitStack() as stack:
                        for module,ops in edits.items():
                            stack.callback(apply_edits(module,ops).remove)
                        _,res = measure(7)
                    outputs.append(res)
                rows.append(dict(rule=rule,same=same,baseline=baseline,batches=outputs))
        atomic_json(folder/f"{j:03}.json",dict(family=f,rows=rows))
        logging.info("%s family %d/%d",stage,j+1,len(fs))


def run(model,s,prompts,doc,u,widths,args,root,status):
    selection = approved_split(args.gate_run)
    evaluation = approved_split(args.gate_run,"evaluation")
    fit_root = args.panel_run
    sha = read(fit_root/"artifacts.json")
    if (read(fit_root/"status.json")["status"]!="vocab256_complete"
        or read(fit_root/"vocabulary.json")!=doc
        or digest(fit_root/"projected256.pt")!=sha["projected256.pt"]):
        raise ValueError("Invalid standard lens")
    labels = [r["label"] for r in doc["rows"][:20]]
    matrices = torch.load(fit_root/"projected256.pt",map_location="cpu",weights_only=True)
    maps = {}
    for i,h in SITES:
        proj,kind = mixer(model.layers[i])
        w = widths[kind]
        sl = slice(h*w,(h+1)*w)
        m = matrices["A",i][:20].to(u.device) @ proj.weight[:,sl].float()
        maps[i,h] = (proj,sl,m)
    atomic_json(root/"design.json",dict(labels=labels,sites=SITES,fields=FIELDS,fit=sha,
        selection=len(selection),evaluation=len(evaluation),batch_pairs=7))
    status("omega_fit")
    mats = fit(model,prompts,u[4:20],root)
    status("omega_rank")
    rank(model,s,selection,labels[4:20],mats,widths,root)
    for stage in ("trace","specialization"):
        status(stage)
        run_stage(model,s,evaluation,labels,maps,root,stage)
        status(stage+"_complete")
