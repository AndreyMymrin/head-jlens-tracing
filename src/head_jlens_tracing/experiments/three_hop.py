"""Three-hop rule reversal, internal receiver discovery and restoration."""
import argparse
import hashlib
import itertools
import json
import logging
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import torch

from ..datasets.boxes import BOXES, COLORS, NAMES
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.model import load_jz
from .cross_search import margins
from .pipeline import Session, append, parse, save
from .replication import forms
from .transfer import capture, patch, token
from .value_positions import REV, encode

ITEMS = ("key","coin","book","ring")


def dataset():
    rng=random.Random(3107)
    families=[]
    # Distinct assignment groups, canonical under the two experimental swaps.
    for lockers in itertools.permutations(BOXES):
        if lockers[0]>lockers[1]:
            continue
        for items in itertools.permutations(ITEMS):
            if items[0]>items[1]:
                continue
            colors=rng.sample(list(COLORS),4)
            order=rng.sample(range(12),12)
            families.append(dict(id="".join(lockers)+"-"+"-".join(items),lockers=lockers,
                                 items=items,colors=colors,order=order))
    rng.shuffle(families)
    return dict(validation=families[:12],development=families[12:72],test=families[72:104])


def scene(f, owner, rule, same):
    lockers=list(f["lockers"])
    items=list(f["items"])
    colors=list(f["colors"])
    if same:
        colors[1]=colors[0]
    facts=[f"{n} owns locker {lockers[i ^ owner if i<2 else i]}." for i,n in enumerate(NAMES)]
    facts += [f"Locker {l} contains the {items[i ^ rule if i<2 else i]}." for i,l in enumerate(lockers)]
    facts += [f"The {item} is {color}." for item,color in zip(items,colors)]
    prompt="Answer with one color word.\n"+"\n".join(facts[i] for i in f["order"])
    return [(prompt+"\nWhat color is the item belonging to","facts"),(" Alice","subject"),("?","suffix")],colors[owner ^ rule]


def inputs(s,f,o,r,same):
    seg,_=scene(f,o,r,same)
    ids,g=encode(s,seg)
    return ids,[g["subject"][-1],ids.shape[1]-1]


def gate(s,families,root):
    paired=[]
    rule_pairs=[]
    for index,f in enumerate(families,1):
        family_ok={}
        for rule in (0,1):
            correct=[]
            for o in (0,1):
                ids,_=inputs(s,f,o,rule,False)
                raw=s.answer(ids)
                expected=scene(f,o,rule,False)[1]
                correct.append(parse(raw,COLORS)==expected)
                family_ok[rule,o]=correct[-1]
                append(root/"generations.jsonl",dict(family=f["id"],owner=o,rule=rule,raw=raw,expected=expected))
            paired.append(all(correct))
        rule_pairs.extend(family_ok[0,o] and family_ok[1,o] for o in (0,1))
        logging.info("Validation family %d/%d: %s",index,len(families),f["id"])
    passed=all(sum(v)*5>=4*len(v) for v in (paired,rule_pairs))
    save(root/"gate.json",dict(ownership_correct=sum(paired),rule_correct=sum(rule_pairs),pairs_per_check=len(paired),passed=passed))
    return passed


def choose(scores,allowed):
    return max((k for k in scores if allowed(k)),key=scores.get)


def discover(s,lens,spec,families,root):
    select=defaultdict(float)
    means=defaultdict(list)
    for f in families:
        labels=[token(s.tok," "+l) for l in f["lockers"][:2]]
        for rule,o in itertools.product(range(2),repeat=2):
            x,pos=inputs(s,f,o,rule,True)
            w,_=capture(s.model,x,pos)
            for l in lens.source_layers[:-2]:
                z=w[l][0]
                scores=margins(s,lens,spec,l,z[None],labels)[0]
                for h,v in enumerate(scores.tolist()):
                    select[l,h]+=(2*o-1)*v
                means[l,f["lockers"][o]].append(z.float().cpu())
        logging.info("Sender discovery %s",f["id"])
    a=choose(select,lambda k:True)
    sl=spec.head_slice(a[1])
    centers={b:torch.stack(means[a[0],b]).mean(0)[sl].to(s.model.device) for b in BOXES}
    amplitude=mean(float((centers[b]-centers[c]).norm()) for b,c in itertools.combinations(BOXES,2))
    receiver=defaultdict(float)
    probes=defaultdict(list)
    for f in families:
        for rule in (0,1):
            x,pos=inputs(s,f,0,rule,True)
            clean,_=capture(s.model,x,pos)
            with sender(s,spec,a,centers,amplitude,f,pos,clean):
                moved,_=capture(s.model,x,pos)
            labs=[token(s.tok," "+i) for i in f["items"][:2]]
            for l in lens.source_layers:
                if l<=a[0]:
                    continue
                delta=margins(s,lens,spec,l,moved[l],labs)-margins(s,lens,spec,l,clean[l],labs)
                for p,head_scores in enumerate(delta.tolist()):
                    for h,v in enumerate(head_scores):
                        receiver[l,h,p]+=(1-2*rule)*v
                    probes[l,p,f["items"][rule]].append(clean[l][p].float().cpu())
        logging.info("Receiver discovery %s",f["id"])
    b=choose(receiver,lambda k:k[0]<lens.source_layers[-1])
    unrestricted=choose(receiver,lambda k:True)
    c=choose(receiver,lambda k:k[0]>b[0] and k[2]>=b[2])
    probe={i:torch.stack(probes[b[0],b[2],i]).mean(0)[spec.head_slice(b[1])].to(s.model.device) for i in ITEMS}
    save(root/"selection.json",dict(sender=a,receiver=b,downstream=c,unrestricted=unrestricted,
        amplitude=amplitude,source_rank=sorted(select.items(),key=lambda x:-x[1]),
        receiver_rank=sorted(receiver.items(),key=lambda x:-x[1])))
    torch.save(dict(locker={k:v.cpu() for k,v in centers.items()},item={k:v.cpu() for k,v in probe.items()}),root/"readouts.pt")
    return a,b,c,unrestricted,centers,amplitude,probe


def sender(s,spec,a,centers,amp,f,pos,clean,control=False):
    axis=torch.nn.functional.normalize(centers[f["lockers"][1]]-centers[f["lockers"][0]],dim=0)
    if control:
        seed=int.from_bytes(hashlib.sha256(f["id"].encode()).digest()[:4],"big")
        axis=torch.nn.functional.normalize(torch.randn(axis.shape,generator=torch.Generator().manual_seed(seed)).to(axis),dim=0)
    sl=spec.head_slice(a[1])
    z=clean[a[0]][0,sl]
    return patch(s.model.model.layers[a[0]],sl,pos[0],(z.float()+amp*axis).to(z.dtype))


def evaluate(s,lens,spec,families,selection,root):
    a,b,c,u,centers,amp,probe=selection
    outcomes=defaultdict(lambda:defaultdict(list))
    for f in families:
        for same,rule in itertools.product((True,False),range(2)):
            x,pos=inputs(s,f,0,rule,same)
            labs=[token(s.tok," "+i) for i in f["items"][:2]]
            clean,base=capture(s.model,x,pos)
            def score(w,site):
                l,h,p=site
                return float(margins(s,lens,spec,l,w[l][p:p+1],labs)[0,h])
            direction=torch.nn.functional.normalize(probe[f["items"][1]]-probe[f["items"][0]],dim=0)
            color_ids=[forms(s,x,color) for color in f["colors"][:2]]
            def output(logits):
                return float(logits[color_ids[1]].logsumexp(0)-logits[color_ids[0]].logsumexp(0))
            clean_raw=s.answer(x)
            family_rows={}
            for arm in ("source","random","restore_receiver","restore_control"):
                with ExitStack() as stack:
                    stack.enter_context(sender(s,spec,a,centers,amp,f,pos,clean,arm=="random"))
                    if arm.startswith("restore"):
                        h=b[1] if arm=="restore_receiver" else (b[1]+1)%spec.n_heads
                        sl=spec.head_slice(h)
                        stack.enter_context(patch(s.model.model.layers[b[0]],sl,pos[b[2]],clean[b[0]][b[2],sl]))
                    moved,logits=capture(s.model,x,pos)
                delta=moved[b[0]][b[2],spec.head_slice(b[1])].float()-clean[b[0]][b[2],spec.head_slice(b[1])].float()
                row=dict(family=f["id"],same_color=same,rule=rule,arm=arm,clean_answer=clean_raw,
                         expected=scene(f,0,rule,same)[1],b=score(moved,b)-score(clean,b),
                         c=score(moved,c)-score(clean,c),unrestricted=score(moved,u)-score(clean,u),
                         probe=float(delta.dot(direction)),color_margin=output(logits)-output(base))
                append(root/"test.jsonl",row)
                family_rows[arm]=row
                for metric in ("b","c","probe","unrestricted","color_margin"):
                    outcomes[same,arm,metric][f["id"]].append((1-2*rule)*row[metric])
            for metric in ("b","probe","c","color_margin"):
                for control in ("random","restore_receiver","restore_control"):
                    diff=family_rows["source"][metric]-family_rows[control][metric]
                    outcomes[same,"source_minus_"+control,metric][f["id"]].append((1-2*rule)*diff)
        logging.info("Completed test family %s",f["id"])
    rng=random.Random(42)
    out=[]
    for (same,arm,metric),by in outcomes.items():
        vals=list(map(mean,by.values()))
        boot=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(2000))
        out.append(dict(same_color=same,arm=arm,metric=metric,oriented_mean=mean(vals),low=boot[49],high=boot[1949]))
    save(root/"summary.json",out)


def main(argv=None,session_factory=Session):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True,type=Path)
    root=p.parse_args(argv).run_dir
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    try:
        splits=dataset()
        save(root/"families.json",splits)
        save(root/"config.json",dict(revision=REV,seed=3107,primary="same-color rule reversal at internal B",positions=["subject","answer boundary"]))
        s=session_factory("qwen3.5-4b",False,revision=REV)
        with torch.inference_mode():
            if not gate(s,splits["validation"],root):
                save(root/"status.json",dict(status="gate_failed"))
                return
            spec=LENSES["qwen3.5-4b"]
            lens=load_jz(spec,jz_path(spec,n_prompts=1000))
            for l in lens.source_layers:
                lens.jacobians[l]=lens.jacobians[l].to(s.model.device,dtype=torch.float32)
            selected=discover(s,lens,spec,splits["development"],root)
            evaluate(s,lens,spec,splits["test"],selected,root)
        save(root/"status.json",dict(status="three_hop_complete"))
    except Exception as exc:
        logging.exception("Three-hop experiment failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise


if __name__=="__main__":
    main()
