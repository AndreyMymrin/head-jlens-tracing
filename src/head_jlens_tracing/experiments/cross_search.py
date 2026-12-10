"""Discover source and receiver sites per template and cross-test frozen full-vector patches."""
import argparse
import logging
import random
from collections import defaultdict
from fractions import Fraction
from functools import partial
from pathlib import Path
from statistics import mean

import torch

from ..datasets.boxes import generate
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.model import load_jz
from .pipeline import Session, append, rows, save
from .suffix_templates import template
from .transfer import capture, patch, token
from .value_positions import REV, encode, trials, verify_gate

CELLS = {"old": (0,0,0), "new": (1,1,1)}
ANCHOR = (27,11,"subject",1,1)
BOUNDARY = (31,8,"answer_boundary",1,1)


def layout(session, scene, person, cell):
    segments = []
    for text, role in template(scene,person,cell):
        words = text.split()
        if role == "owner":
            role += "/" + words[0]
        if role == "color":
            role += "/" + words[1 if words[0]=="Box" else 4]
        segments.append((text,role))
    ids, groups = encode(session,segments)
    return ids,groups


def sites(groups):
    for role, positions in groups.items():
        for i,pos in enumerate(positions):
            ratio = Fraction(i,len(positions)-1) if len(positions)>1 else Fraction(1)
            yield (role,ratio.numerator,ratio.denominator),pos


def locate(site, groups):
    _,_,role,n,d = site
    indices=groups[role]
    return indices[round((len(indices)-1)*Fraction(n,d))]


def prepare(session, scenes, which):
    for meta,a,b,alt in trials(scenes):
        if meta["condition"]!="both":
            continue
        x,g=layout(session,a,meta["person"],CELLS[which])
        y,h=layout(session,b,meta["person"],CELLS[which])
        labels=[token(session.tok," "+k) for k in (a["person_to_box"][meta["person"]],alt)]
        yield meta,x,g,y,h,labels


def margins(session,lens,spec,layer,z,labels):
    # Batch over positions and heads. Read just the two target vocabulary rows.
    model=session.model
    w=model.lm_head.weight[labels]
    j=lens.jacobians[layer].reshape(spec.d_model,spec.n_heads,spec.head_dim)
    parts=[]
    for chunk in z.split(12):
        v=torch.einsum("mhd,phd->phm",j,chunk.float().reshape(-1,spec.n_heads,spec.head_dim))
        logits=(model.model.norm(v.to(w.dtype)) @ w.T).float()
        parts.append(logits[:,:,1]-logits[:,:,0])
    return torch.cat(parts).cpu()


def ranking(sums,counts,total):
    # Only rank sites observed on every development comparison.
    return sorted(((key,val/counts[key]) for key,val in sums.items() if counts[key]==total),
                  key=lambda p:(-p[1],p[0]))


def collect(sums,counts,layer,g,table,min_pos=0):
    for slot,pos in sites(g):
        if pos<min_pos:
            continue
        for head,value in enumerate(table[pos].tolist()):
            key=(layer,head,*slot)
            sums[key]+=value
            counts[key]+=1


def sources(session,lens,spec,examples):
    sums,counts=defaultdict(float),defaultdict(int)
    for i,(_,x,g,y,h,labels) in enumerate(examples,1):
        a,_=capture(session.model,x,list(range(x.shape[1])))
        b,_=capture(session.model,y,list(range(y.shape[1])))
        for layer in spec.jz_source_layers[:-1]:
            left=margins(session,lens,spec,layer,a[layer],labels)
            right=margins(session,lens,spec,layer,b[layer],labels)
            aligned=left.clone()
            for slot,pos in sites(g):
                aligned[pos]=right[locate((layer,0,*slot),h)]
            collect(sums,counts,layer,g,aligned-left)
        if i%10==0:
            logging.info("Source discovery comparison %d",i)
    return ranking(sums,counts,i)


def interventions(session,lens,spec,examples,senders,receivers=None):
    sums={s:defaultdict(float) for s in senders}
    counts={s:defaultdict(int) for s in senders}
    for i,(meta,x,g,y,h,labels) in enumerate(examples,1):
        indices=list(range(x.shape[1]))
        clean,_=capture(session.model,x,indices)
        donor,_=capture(session.model,y,list(range(y.shape[1])))
        baseline={}
        for sender in senders:
            layer,head=sender[:2]
            pos=locate(sender,g)
            sl=spec.head_slice(head)
            with patch(session.model.model.layers[layer],sl,pos,donor[layer][locate(sender,h),sl]):
                moved,_=capture(session.model,x,indices)
            for later in spec.jz_source_layers:
                if later<=layer:
                    continue
                targets=None if receivers is None else [r for r in receivers[sender] if r[0]==later]
                if targets==[]:
                    continue
                if later not in baseline:
                    baseline[later]=margins(session,lens,spec,later,clean[later],labels)
                delta=margins(session,lens,spec,later,moved[later],labels)-baseline[later]
                if receivers is None:
                    collect(sums[sender],counts[sender],later,g,delta,pos)
                else:
                    for receiver in targets:
                        rp=locate(receiver,g)
                        yield dict(**meta,sender=sender,receiver=receiver,source_position=pos,
                                   receiver_position=rp,causally_reachable=rp>=pos,
                                   delta=float(delta[rp,receiver[1]]))
        if i%10==0:
            logging.info("Full patch comparison %d",i)
    if receivers is None:
        for sender in senders:
            yield sender,ranking(sums[sender],counts[sender],i)


def summarize(root):
    data=defaultdict(lambda:defaultdict(list))
    for r in rows(root/"test.jsonl"):
        key=tuple(r["sender"]),tuple(r["receiver"])
        data[key,r["template"]][r["family"]].append(r["delta"])
    out=[]
    rng=random.Random(42)
    for key in sorted({k for k,t in data}):
        old,new=(data[key,t] for t in CELLS)
        for label,vals in (("old",[mean(v) for v in old.values()]),
                           ("new",[mean(v) for v in new.values()]),
                           ("new_minus_old",[mean(new[f])-mean(old[f]) for f in old])):
            boot=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(2000))
            out.append(dict(sender=key[0],receiver=key[1],comparison=label,mean=mean(vals),
                            families=len(vals),low=boot[49],high=boot[1949]))
    save(root/"summary.json",out)
    import json
    selected=json.loads((root/"selection.json").read_text())["senders"]
    first,second=(tuple(selected[t][0]) for t in CELLS)
    differences={}
    for t in CELLS:
        a,b=(data[(s,BOUNDARY),t] for s in (first,second))
        differences[t]={f:mean(b[f])-mean(a[f]) for f in a}
    diffs=[v-differences["old"][f] for f,v in differences["new"].items()]
    boot=sorted(mean(rng.choices(diffs,k=len(diffs))) for _ in range(2000))
    save(root/"crossover.json",dict(receiver=BOUNDARY,old_winner=first,new_winner=second,
         new_winner_minus_old_winner={t:mean(v.values()) for t,v in differences.items()},
         interaction=mean(diffs),low=boot[49],high=boot[1949]))


def main(argv=None,session_factory=Session):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",required=True,type=Path)
    root=parser.parse_args(argv).run_dir
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    try:
        generate(dict(seed=14327,families_per_split=dict(train=60,validation=10,test=20)),root/"dataset")
        session=session_factory("qwen3.5-4b",False,revision=REV)
        with torch.inference_mode():
            for name,cell in CELLS.items():
                path=root/("gate-"+name)
                path.mkdir()
                if not verify_gate(session,rows(root/"dataset/validation.jsonl"),path,partial(template,cell=cell)):
                    save(root/"status.json",dict(status="gate_failed",template=name))
                    return
            spec=LENSES["qwen3.5-4b"]
            lens=load_jz(spec,jz_path(spec,n_prompts=1000))
            for l in spec.jz_source_layers:
                lens.jacobians[l]=lens.jacobians[l].to(session.model.device,dtype=torch.float32)
            dev=rows(root/"dataset/train.jsonl")
            chosen=set()
            nominations={}
            for name in CELLS:
                order=sources(session,lens,spec,prepare(session,dev,name))
                save(root/f"sources-{name}.json",order)
                nominations[name]=[k for k,v in order[:3]]
                chosen.update(nominations[name])
            chosen.add(ANCHOR)
            frozen={s:{BOUNDARY} for s in sorted(chosen)}
            for name in CELLS:
                nominated=sorted(set(nominations[name]+[ANCHOR]))
                for sender,order in interventions(session,lens,spec,prepare(session,dev,name),nominated):
                    append(root/f"receivers-{name}.jsonl",dict(sender=sender,ranking=order))
                    frozen[sender].update(k for k,v in order[:2])
            save(root/"selection.json",dict(senders=nominations,pairs=[(s,sorted(rs)) for s,rs in frozen.items()]))
            test=rows(root/"dataset/test.jsonl")
            for name in CELLS:
                for record in interventions(session,lens,spec,prepare(session,test,name),sorted(frozen),frozen):
                    append(root/"test.jsonl",dict(template=name,**record))
            summarize(root)
        save(root/"status.json",dict(status="cross_search_complete"))
    except Exception as exc:
        logging.exception("Cross-template search failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise


if __name__=="__main__":
    main()
