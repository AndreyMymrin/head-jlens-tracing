"""Discover downstream responses on development and restore frozen receivers."""

import numpy as np
import torch
import torch.nn.functional as F

from .crossed_patch import (axes_for, downstream, endpoints, forward, labels, margin, plans,
                            project, senders, sequence)
from .fit_9b import atomic_json

GROUPS = ("entity","relation","question_suffix","punctuation","chat_suffix","other","final")
EDITS = ("full","country")


def contrast(bank,idx):
    # Three bands x three concept contrasts x heads x width.
    out = {}
    for key in bank:
        if isinstance(key,tuple):
            v = F.normalize(bank[key][:,idx].to("cuda" if torch.cuda.is_available() else "cpu"),dim=-1)
            out[key] = v[:,1::2]-v[:,::2]
    return out


def pooled_response(delta,groups):
    return torch.stack([delta[:,groups[g]].mean(1) if groups[g] else
                        torch.zeros_like(delta[:,0]) for g in GROUPS],1)


def changes(clean,edited,axes):
    values = []
    for key,g in axes.items():
        delta = edited[key].float()-clean[key].float()
        values.append(torch.einsum("bphd,ikhd->bphik",delta,g))
    v = torch.cat(values,2)
    if not torch.isfinite(v).all() or v.abs().max()>65504:
        raise ValueError("Nonfinite receiver response")
    return v


def discover(x,valid,seed=1812,draws=2048):
    # x: independent source rows by candidate. Two-sided sign-flip max statistic.
    x = np.asarray(x,dtype=float)
    scale = np.linalg.norm(x,axis=0)
    z = x/np.where(scale==0,1,scale)
    observed = abs(z.sum(0))
    consistency = np.maximum((x>0).mean(0),(x<0).mean(0))
    rng = np.random.default_rng(seed)
    keep = valid & (scale>0)
    if not keep.any():
        return []
    maxima = []
    for _ in range(0,draws,128):
        signs = rng.choice([-1.,1.],size=(128,len(x)))
        maxima.extend(abs(signs@z[:,keep]).max(1))
    maxima = np.array(maxima)
    selected = []
    for i in np.flatnonzero(keep & (consistency>=.75) &
                           (abs(x.mean(0))>=np.quantile(abs(x.mean(0))[keep],.95))):
        p = (1+np.sum(maxima>=observed[i]-1e-10))/(1+len(maxima))
        if p<=.05:
            selected.append(dict(index=int(i),p=float(p),mean=float(x[:,i].mean()),
                                 consistency=float(consistency[i])))
    return sorted(selected,key=lambda d:-abs(d["mean"]))


def screen(paths,sites,root):
    # Pooled country and answer, all position groups. Include both signs.
    data = torch.stack([torch.load(p,weights_only=True)["groups"] for p in paths])
    # sources x senders x edits x groups x sites x bands x labels
    selection = []
    for t,sender in enumerate(senders()):
        for e,edit in enumerate(EDITS):
            values = data[:,t,e,:,:,0,1:].numpy()
            valid = np.broadcast_to(np.array([downstream(sender,b) for b in sites])[None,:,None],
                                    values.shape[1:])
            found = discover(values.reshape(len(paths),-1),valid.flatten())
            chosen = []
            for item in found:
                g,j,c = map(int,np.unravel_index(item["index"],values.shape[1:]))
                site = sites[j]
                if any(o["site"]==site for o in chosen):
                    continue
                chosen.append(dict(**item,site=site,group=GROUPS[g],label=c+1))
            # A labelled diagnostic pilot still runs when multiplicity removes all candidates.
            exploratory = not chosen
            if exploratory:
                means = values.mean(0)
                g,j,c = map(int,np.unravel_index(np.where(valid,abs(means),-1).argmax(),means.shape))
                chosen.append(dict(site=sites[j],group=GROUPS[g],label=c+1,
                                   mean=float(means[g,j,c]),p=None))
            selection.append(dict(sender=sender,edit=edit,receivers=chosen,exploratory=exploratory))
    atomic_json(root/"selection.json",dict(n=len(paths),edges=selection))
    return selection


def sender_jobs(a,b,idx,bank,clean,donor,sender):
    key = sender[:2]
    h = sender[2]
    jobs,_ = plans(clean[key][0,:,h],donor[key][0,:,h],axes_for(bank,idx,sender),
                   a,b,sender,["all"],EDITS)
    return [v for _,v in jobs]


def scan(model,s,bank,words,rows,job,sites,batch,root):
    a,b = rows[job["source"]],rows[job["donor"]]
    idx = [words.index(w) for w in labels(a,b,job["target"])]
    axes = contrast(bank,idx)
    x = sequence(a)
    ids,_ = endpoints(s.tok,a,job["target"],rows)
    base,_,clean = forward(model,s,x,[[]],axes)
    _,_,donor = forward(model,s,sequence(b),[[]],{t[:2] for t in senders()})
    jobs = [v for t in senders() for v in sender_jobs(a,b,idx,bank,clean,donor,t)]
    parts,metrics = [],[]
    for start in range(0,len(jobs),batch):
        pack = jobs[start:start+batch]
        # An intact row in every batch controls numerical batch effects.
        pred,_,record = forward(model,s,x,pack+[[]],axes)
        delta = changes({k:v[-1:] for k,v in record.items()},
                        {k:v[:-1] for k,v in record.items()},axes)
        for i,edits in enumerate(pack):
            sender = edits[0][0]
            invalid = [not downstream(sender,v) and v!=sender for v in sites]
            if delta[i,:,invalid].abs().max()>1e-5:
                raise ValueError("Noncausal response before sender")
        parts.append(delta.cpu())
        metrics.append((margin(pred[:-1],ids)-margin(pred[-1],ids)).cpu())
        del record,delta
    out = torch.cat(parts)
    groups = pooled_response(out,a["groups"]).reshape(len(senders()),2,len(GROUPS),len(sites),3,3)
    path = root/f"response_{a['id']}.pt"
    torch.save(dict(groups=groups,margin=torch.cat(metrics).reshape(-1,2),job=job,
                    positions=out.half(),base=margin(base,ids).cpu()),path)
    return path


def controls(site,sender,used,sites):
    return next((t for t in sites if downstream(sender,t) and t[1]==site[1] and t not in used
                 and t[0]==site[0]),None) or next((t for t in sorted(sites,key=lambda t:abs(t[0]-site[0]))
                    if downstream(sender,t) and t[1]==site[1] and t not in used),None)


def repairs(edge,sites,clean,edited,idx,bank,a):
    used = {r["site"] for r in edge["receivers"]}
    group = []
    for r in edge["receivers"]:
        site = r["site"]
        l,k,h = site
        pos = a["groups"][r["group"]]
        if not pos:
            continue
        z = edited[l,k][0,pos,h].float()
        original = clean[l,k][0,pos,h].float()
        diff = original-z
        _,country,answer = axes_for(bank,idx,site)
        dc = project(diff,country)
        rnd = torch.randn(diff.shape,generator=torch.Generator().manual_seed(1812+l*32+h)).to(z)
        group.append((site,pos,original))
        for mode,d in dict(full=diff,country=dc,answer=project(diff,answer),
                           remainder=diff-dc,random=F.normalize(rnd,dim=-1)*dc.norm(dim=-1,keepdim=True)).items():
            yield mode,site,[(site,pos,z+d)]
        ctrl = controls(site,edge["sender"],used,sites)
        if ctrl:
            yield "matched",site,[(ctrl,pos,clean[ctrl[:2]][0,pos,ctrl[2]])]
    if len(group)>1:
        yield "group",None,group


def restore(model,s,bank,words,rows,job,sites,batch,edges,write):
    a,b = rows[job["source"]],rows[job["donor"]]
    idx = [words.index(w) for w in labels(a,b,job["target"])]
    x = sequence(a)
    ids,_ = endpoints(s.tok,a,job["target"],rows)
    keys = {v[:2] for v in sites}
    _,_,clean = forward(model,s,x,[[]],keys)
    _,_,donor = forward(model,s,sequence(b),[[]],keys)
    for edge in edges:
        sender = edge["sender"]
        intervention = sender_jobs(a,b,idx,bank,clean,donor,sender)[EDITS.index(edge["edit"])]
        _,_,edited = forward(model,s,x,[intervention],keys)
        variants = list(repairs(edge,sites,clean,edited,idx,bank,a))
        for start in range(0,len(variants),batch):
            items = variants[start:start+batch]
            pred,_,_ = forward(model,s,x,[intervention+v for _,_,v in items]+[intervention,[]])
            m = margin(pred,ids).tolist()
            for i,(mode,receiver,v) in enumerate(items):
                write(dict(**job,sender=sender,edit=edge["edit"],receiver=receiver,mode=mode,exploratory=edge["exploratory"],
                           restored=[t[0] for t in v],clean=m[-1],patched=m[-2],
                           repaired=m[i],removed=m[-2]-m[i]))
