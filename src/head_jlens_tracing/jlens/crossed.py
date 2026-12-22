"""Six-stage crossed semantic study with a single frozen model."""
import json
import logging
from collections import Counter
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .crossed_data import prepare, correct
from .crossed_fit import fit, atlas
from .crossed_patch import (MASKS, TYPES, SENDERS, senders, axes_for, endpoints, forward,
                            labels, margin, plans, sequence)
from .crossed_response import scan, screen, restore, GROUPS, EDITS
from .fit_9b import atomic_json
from .global_scan import components


@contextmanager
def journal(root,name):
    with (root/f"{name}.jsonl").open("w",encoding="utf-8") as file:
        def write(row):
            file.write(json.dumps(row,allow_nan=False)+"\n")
            file.flush()
        yield write


def balance(jobs,n):
    used = Counter()
    seen = set()
    for j in jobs:
        key = (j["split"],j["order"],j["rel"],j["tag"])
        country = (*key,j["country"])
        if country not in seen and used[key]<n:
            seen.add(country)
            used[key] += 1
            yield j


def primary(jobs):
    return [j for j in jobs if j["tag"]=="changed" and j["rel"]=="capital"
            and j["order"]=="relation_first"]


def evaluate(model,s,words,bank,rows,job,batch,stage,write):
    a,b = rows[job["source"]],rows[job["donor"]]
    idx = [words.index(w) for w in labels(a,b,job["target"])]
    ids,rival = endpoints(s.tok,a,job["target"],rows)
    sites = [(2,"m",0)] if stage=="decompose" else [SENDERS[i] for i in (2,3,4,6,8)]
    keys = {t[:2] for t in sites}
    x = sequence(a)
    _,_,clean = forward(model,s,x,[[]],keys)
    _,_,donor = forward(model,s,sequence(b),[[]],keys)
    for site in sites:
        key,h = site[:2],site[2]
        masks = MASKS if stage=="decompose" else ("entity","final","all")
        types = TYPES if stage=="decompose" else ("full","country","answer","random","country_random")
        jobs,diag = plans(clean[key][0,:,h],donor[key][0,:,h],axes_for(bank,idx,site),
                          a,b,site,masks,types)
        for start in range(0,len(jobs),batch):
            items = jobs[start:start+batch]
            logits,raw,record = forward(model,s,x,[v for _,v in items]+[[]],
                                        {(23,"h"),(26,"m"),(31,"m")},generate=True)
            probs = logits.log_softmax(-1)
            kl = (probs[-1].exp()*(probs[-1]-probs)).sum(-1)
            m = margin(logits,ids)
            read = {}
            for k,value in record.items():
                hidx = 8 if k==(23,"h") else 0
                g = F.normalize(axes_for(bank,idx,(*k,hidx)),dim=-1)
                changes = (value[:-1,:,hidx].float()-value[-1,:,hidx].float())@(torch.cat([g[:,1]-g[:,0],g[:,0]])).T
                read[str(k)] = changes.tolist()
            for i,(meta,_) in enumerate(items):
                write(dict(**job,**meta,site=site,raw=raw[i],baseline=raw[-1],
                           clean_ok=correct(raw[-1],a["answer"]),source_hit=correct(raw[i],a["answer"]),
                           target_hit=correct(raw[i],job["target"]),donor_hit=correct(raw[i],b["answer"]),
                           rival=rival,first_ids=ids,delta=float(m[i]-m[-1]),kl=float(kl[i]),
                           response={k:v[i] for k,v in read.items()},
                           geometry=diag if start+i==0 else None))


def run(model,s,ids,widths,args,root,status):
    batch = args.edit_batch
    def mark(name):
        logging.info("Peak allocated %.2f GiB, reserved %.2f GiB",
                     torch.cuda.max_memory_allocated()/2**30,torch.cuda.max_memory_reserved()/2**30)
        status(name)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if args.vram_check:
        from .crossed_fit import fit_chunk
        from .crossed_data import prompts, tokenize
        from .citybench import rfit
        mark("vram_check")
        u = s.model.lm_head.weight[:64].detach().float()
        part = fit_chunk(model,ids[:1],u,widths,args.dim_batch)
        part["R"] = rfit(model,ids[:1],u,batch=args.dim_batch).cpu()
        part["Jpp"] = part["R"]
        bank = {k:v.repeat(1,8,*([1]*(v.ndim-2))) for k,v in part.items()}
        if args.dim_batch>=4:
            bank = {k:v.cuda() for k,v in bank.items()}
        x = tokenize(s.tok,s.style,prompts()[0]).cuda()
        keys = {(l,k) for l in range(32) for k in ("m","h")}
        atlas(model,x,bank,[0,1])
        forward(model,s,x,[[]]*(batch+2),keys,generate=True)
        mark("vram_check_passed")
        return
    mark("1_behavior")
    rows,jobs = prepare(s,root)
    main = primary(jobs)
    # Development and test stay country-disjoint. One primary source per country.
    used = set()
    selected = []
    for j in sorted(main,key=lambda j:(len(rows[j["source"]]["ids"])!=len(rows[j["donor"]]["ids"]),
                                        j["source"])):
        if j["country"] not in used:
            used.add(j["country"])
            selected.append(j)
    if any(sum(j["split"]==p for j in selected)<10 for p in ("dev","test")):
        raise ValueError("Too few independent countries for receiver discovery")
    subset = list(balance(jobs,args.per_cell))
    tasks = {"decompose":[j for j in subset if j["tag"] in ("changed","within","same")],
             "transfer":[j for j in subset if j["tag"] in ("cross","explicit","relation")]}
    if not any(j["tag"]=="explicit" for j in tasks["transfer"]):
        raise ValueError("Cross-task explicit donor gate failed")
    mark("2_fit")
    words,bank = fit(model,s,ids,widths,rows,args,root)
    sites = components({k:v for k,v in bank.items() if isinstance(k,tuple)})
    if len(sites)!=928:
        raise ValueError("Unexpected site count")
    atlas_ids = sorted({j[k] for j in selected+subset for k in ("source","donor")})
    atomic_json(root/"design.json",dict(sites=sites,senders=senders(),primary=selected,
        tasks=tasks,groups=GROUPS,edits=EDITS,bands=["pooled","same","future"],
        contrasts=["entity","country","target_answer"],atlas_ids=atlas_ids,
        per_cell=args.per_cell,edit_batch=batch))
    mark("2_atlas")
    for step,i in enumerate(atlas_ids,1):
        r = rows[i]
        terms = list(dict.fromkeys([r["entity"],r["country"],r["answer"],r["rel"],"country",
                                    "city","money","government","geography"]+
            [w for j in selected+subset if j["source"]==i
             for w in labels(r,rows[j["donor"]],j["target"])]))
        result = atlas(model,sequence(r),bank,[words.index(t) for t in terms])
        torch.save(dict(terms=terms,scores=result),root/f"atlas_{i}.pt")
        logging.info("Atlas %d/%d",step,len(atlas_ids))
    for stage,name in enumerate(tasks,3):
        mark(f"{stage}_{name}")
        with journal(root,name) as write:
            for step,j in enumerate(tasks[name],1):
                evaluate(model,s,words,bank,rows,j,batch,name,write)
                logging.info("%s %d/%d",name,step,len(tasks[name]))
    mark("5_response")
    paths = []
    for part in ("dev","test"):
        group = [j for j in selected if j["split"]==part]
        for step,j in enumerate(group,1):
            path = scan(model,s,bank,words,rows,j,sites,batch,root)
            if part=="dev":
                paths.append(path)
            logging.info("Response %s %d/%d",part,step,len(group))
        if part=="dev":
            edges = screen(paths,sites,root)
            logging.info("Frozen %d sender/edit groups",len(edges))
    mark("6_restoration")
    with journal(root,"restoration") as write:
        for step,j in enumerate(group,1):
            if edges:
                restore(model,s,bank,words,rows,j,sites,batch,edges,write)
            logging.info("Restoration %d/%d",step,len(group))
    mark("report")
    atomic_json(root/"completion.json",dict(restoration="done" if edges else "no_candidates",
                dev=len(paths),test=len(group),edge_groups=len(edges)))
