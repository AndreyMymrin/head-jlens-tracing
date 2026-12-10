"""Prespecified Qwen locker-specificity and downstream restoration experiments."""
import argparse
import csv
import json
import logging
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from ..datasets.boxes import generate, questions, COLORS
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.model import load_jz
from .pipeline import Session, append, gate, parse, rows, save
from .transfer import capture, patch, positions, head_scores, token

SOURCE, RECEIVER = 27, 31
HEAD, TARGET = 11, 8
CONTROLS = (2, 6, 10)
ALPHAS = (0., .25, .5, .75, 1.)


def fresh(root, excluded):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"all"
        generate(dict(seed=42, families_per_split=dict(train=142, validation=1, test=1)), path)
        groups = defaultdict(list)
        for split in ("train","validation","test"):
            for scene in rows(path/f"{split}.jsonl"):
                if scene["family_id"] not in excluded:
                    groups[scene["family_id"]].append(scene)
    ids = sorted(groups)
    random.Random(2026).shuffle(ids)
    if len(ids) < 30:
        raise ValueError("Need 30 unseen families")
    for split, keys in (("validation",ids[:10]),("test",ids[10:30])):
        for key in keys:
            for scene in groups[key]:
                append(root/f"{split}.jsonl",scene)


def contrasts(scenes):
    groups = defaultdict(dict)
    for s in scenes:
        for q in questions(s):
            if q["kind"]=="two_hop" and q["person"] in ("Alice","Bob"):
                groups[s["family_id"],q["person"]][s["name_swap"],s["color_swap"]]=q
    for (family,person), variants in groups.items():
        for name,(n,c) in dict(ownership=(1,0),contents=(0,1),both=(1,1)).items():
            for reverse in (False,True):
                i,j = ((n,c),(0,0)) if reverse else ((0,0),(n,c))
                a,b = variants[i],variants[j]
                alternate = variants[1-i[0],i[1]]
                yield dict(family=family, person=person, condition=name, reverse=reverse),a,b,alternate


def forms(session, prompt, color):
    prefix=session.tok.decode(prompt[0],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    base=session.tok.encode(prefix,add_special_tokens=False)
    if base!=prompt[0].tolist():
        raise ValueError("Prompt boundary does not round trip")
    ids=set()
    for word in (color,color.capitalize()," "+color," "+color.capitalize()):
        seq=session.tok.encode(prefix+word,add_special_tokens=False)
        if seq[:-1]==base:
            ids.add(seq[-1])
    if not ids:
        raise ValueError(f"No valid single-token answer for {color}")
    return sorted(ids)


def measure(session,lens,spec,root,meta,a,b,alternate):
    model=session.model
    blocks=model.model.layers
    x,y=session.tokens(a),session.tokens(b)
    px,py=positions(session,x,a["person"])[0],positions(session,y,b["person"])[0]
    rx,base=capture(model,x,[px,x.shape[1]-1])
    dy,donor=capture(model,y,[py,y.shape[1]-1])
    boxes=[token(session.tok," "+q["bridge"]) for q in (a,alternate)]
    colors=[forms(session,x,q["answer"]) for q in (a,alternate)]
    def margin(logits):
        lo,hi=(logits[idx].logsumexp(0) for idx in colors)
        return float(hi-lo)
    def locker(z):
        scores=head_scores(model,lens,spec,RECEIVER,z,boxes)[TARGET]
        return float(scores[1]-scores[0])
    original=locker(rx[RECEIVER][1])
    meta=dict(**meta, recipient_box=a["bridge"], alternate_box=alternate["bridge"],
              recipient_color=a["answer"], alternate_color=alternate["answer"], donor_color=b["answer"],
              baseline_margin=margin(base), donor_margin=margin(donor), color_token_ids=colors,
              baseline_answer=session.answer(x), donor_answer=session.answer(y))
    def record(kind,h,alpha):
        moved,out=capture(model,x,[x.shape[1]-1])
        raw=session.answer(x)
        row=dict(**meta,arm=kind,head=h,alpha=alpha,locker_delta=locker(moved[RECEIVER][0])-original,
                 margin_delta=margin(out)-margin(base),generated=raw,parsed=parse(raw,COLORS))
        append(root/"interventions.jsonl",row)
        return out
    if meta["condition"]=="ownership":
        norm=model.model.norm
        residual=[]
        with ExitStack() as stack:
            stack.callback(norm.register_forward_pre_hook(lambda m,args: residual.append(args[0][:,-1].clone())).remove)
            model(y,use_cache=False)
        def replace(m,args):
            z=args[0].clone()
            z[:,-1]=residual[0]
            return (z,*args[1:])
        with ExitStack() as stack:
            stack.callback(norm.register_forward_pre_hook(replace).remove)
            out=model(x,use_cache=False).logits[0,-1].float()
            torch.testing.assert_close(out,donor)
        append(root/"positive_controls.jsonl",dict(**meta,max_logit_error=float((out-donor).abs().max())))
        with patch(blocks[SOURCE],slice(None),px,dy[SOURCE][0]):
            record("whole_attention",None,1.)
    for h in (HEAD,*CONTROLS):
        sl=spec.head_slice(h)
        for alpha in ALPHAS if h==HEAD else (1.,):
            target=torch.lerp(rx[SOURCE][0,sl].float(),dy[SOURCE][0,sl].float(),alpha)
            with patch(blocks[SOURCE],sl,px,target.to(rx[SOURCE].dtype)):
                out=record("source",h,alpha)
                if alpha==0:
                    torch.testing.assert_close(out,base)
                if h==HEAD and alpha==1:
                    for receiver in (TARGET,2,6,10):
                        rs=spec.head_slice(receiver)
                        with patch(blocks[RECEIVER],rs,x.shape[1]-1,rx[RECEIVER][1,rs]):
                            record("restore",receiver,alpha)


def summarize(root):
    groups=defaultdict(dict)
    for r in rows(root/"interventions.jsonl"):
        groups[tuple(r[k] for k in ("condition","family","person","reverse"))][r["arm"],r["head"],r["alpha"]]=r
    effects=defaultdict(lambda:defaultdict(list))
    for (condition,family,person,reverse),g in groups.items():
        candidate=g["source",HEAD,1.]
        for metric in ("locker_delta","margin_delta"):
            diff=candidate[metric]-mean(g["source",h,1.][metric] for h in CONTROLS)
            effects[condition,"source_minus_controls",metric][family].append(diff)
        for h in (TARGET,2,6,10):
            effects[condition,f"free_minus_restored_{h}","margin_delta"][family].append(candidate["margin_delta"]-g["restore",h,1.]["margin_delta"])
    metric="locker_delta"
    by_family=effects["both","source_minus_controls",metric]
    for family,both in by_family.items():
        contents=effects["contents","source_minus_controls",metric][family]
        effects["both_minus_contents","source_minus_controls",metric][family].append(mean(both)-mean(contents))
    rng=random.Random(42)
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["condition","contrast","metric","families","mean","bootstrap_low","bootstrap_high"])
        for key,by_family in effects.items():
            vals=[mean(v) for v in by_family.values()]
            boot=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(2000))
            w.writerow([*key,len(vals),mean(vals),boot[49],boot[1949]])


def main(argv=None, session_factory=Session):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--exclude",type=Path,default=Path("configs/experiments/boxes/pilot-family-ids.json"))
    args=p.parse_args(argv)
    root=args.run_dir
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()],format="%(asctime)s %(message)s")
    try:
        excluded=json.loads(args.exclude.read_text())
        fresh(root,set(excluded))
        session=session_factory("qwen3.5-4b",False,revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
        spec=LENSES["qwen3.5-4b"]
        save(root/"config.json",dict(checkpoint=session.snapshot,excluded=excluded,source=[SOURCE,HEAD],receiver=[RECEIVER,TARGET],controls=CONTROLS))
        with torch.inference_mode():
            if not gate(session,rows(root/"validation.jsonl"),root):
                save(root/"status.json",dict(status="gate_failed"))
                return
            lens=load_jz(spec,jz_path(spec,n_prompts=1000))
            lens.jacobians[RECEIVER]=lens.jacobians[RECEIVER].to(session.model.device)
            cases=list(contrasts(rows(root/"test.jsonl")))
            for i,(meta,a,b,alternate) in enumerate(cases,1):
                measure(session,lens,spec,root,meta,a,b,alternate)
                logging.info("Completed contrast %d/%d",i,len(cases))
        summarize(root)
        save(root/"status.json",dict(status="replication_complete"))
    except Exception as exc:
        logging.exception("Replication failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise


if __name__=="__main__":
    main()
