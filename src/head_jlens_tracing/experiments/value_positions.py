"""Restore clean receiver values after a projected sender intervention on new wording."""
import argparse
import hashlib
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from ..datasets.boxes import COLORS, generate
from ..inference import encode_prompt
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.model import load_jz
from .mechanism import observe, mix
from .pipeline import Session, append, parse, rows, save
from .replication import SOURCE, HEAD, TARGET, RECEIVER
from .transfer import capture, head_scores, patch, token

REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CENTERS = Path("configs/experiments/boxes/locker-centroids.json")


def stimulus(scene, person):
    facts = [(f"{name} uses locker {box}.", "ownership") for name,box in scene["person_to_box"].items()]
    facts += [(f"The item in locker {box} is {color}.", "contents") for box,color in scene["box_to_color"].items()]
    random.Random(scene["family_id"]).shuffle(facts)
    segments = [("Answer with one color word.\n", "instruction")]
    segments.extend((line+"\n",role) for line,role in facts)
    segments += [("Which color will", "question_prefix"), (" "+person,"subject"),
                 (" find in their locker?", "question_suffix")]
    return segments


def encode(session, segments):
    prompt = "".join(s for s,_ in segments)
    rendered,inputs = encode_prompt(session.tok,prompt,session.style)
    offset = rendered.index(prompt)
    enc = session.tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
    ids = inputs.input_ids
    if enc.input_ids != ids[0].tolist():
        raise ValueError("Offset tokenization differs from model input")
    ends=[]
    for text,role in segments:
        ends.append((offset,offset+len(text),role))
        offset+=len(text)
    groups=defaultdict(list)
    for i,(start,end) in enumerate(enc.offset_mapping):
        overlaps=[(min(end,b)-max(start,a),role) for a,b,role in ends]
        overlap,role=max(overlaps)
        if overlap<=0:
            role="chat_suffix" if start>=offset else "chat_prefix"
        if i==len(enc.input_ids)-1:
            role="answer_boundary"
        groups[role].append(i)
    return ids.to(session.model.device),dict(groups)


def verify_gate(session, scenes, root, render=stimulus):
    answers={}
    for s in scenes:
        for person in ("Alice","Bob"):
            ids,_=encode(session,render(s,person))
            raw=session.answer(ids)
            expected=s["box_to_color"][s["person_to_box"][person]]
            correct=parse(raw,COLORS)==expected
            answers[s["family_id"],person,s["color_swap"],s["name_swap"]]=correct
            append(root/"generations.jsonl",dict(scene=s["scene_id"],person=person,expected=expected,raw=raw))
        logging.info("Validation %s",s["scene_id"])
    successes=sum(ok and answers[f,p,c,True] for (f,p,c,n),ok in answers.items() if not n)
    total=len(answers)//2
    passed=successes*5>=4*total
    save(root/"gate.json",dict(correct=successes,total=total,passed=passed))
    return passed


def trials(scenes):
    groups=defaultdict(dict)
    for s in scenes:
        groups[s["family_id"]][s["name_swap"],s["color_swap"]]=s
    for family,variants in groups.items():
        for person in ("Alice","Bob"):
            for name,key in (("both",(1,1)),("ownership",(1,0)),("contents",(0,1))):
                for reverse in (False,True):
                    src,dst=(key,(0,0)) if reverse else ((0,0),key)
                    alternate=variants[1-src[0],src[1]]["person_to_box"][person]
                    yield dict(family=family,person=person,condition=name,reverse=reverse),variants[src],variants[dst],alternate


def projected_context(session,lens,spec,centers,meta,a,b,alt,render):
    person=meta["person"]
    x,groups=encode(session,render(a,person))
    y,dygroups=encode(session,render(b,person))
    pos=groups["subject"][-1]
    clean=observe(session,x,pos,spec)
    donor,_=capture(session.model,y,[dygroups["subject"][-1]])
    sl=spec.head_slice(HEAD)
    original=a["person_to_box"][person]
    axis=torch.nn.functional.normalize(centers[alt]-centers[original],dim=0)
    z=clean["source"][sl].float()
    projected=(z+axis*axis.dot(donor[SOURCE][0,sl].float()-z)).to(clean["source"].dtype)
    with patch(session.model.model.layers[SOURCE],sl,pos,projected):
        moved=observe(session,x,pos,spec)
    labels=[token(session.tok," "+box) for box in (original,alt)]
    def score(receiver):
        logits=head_scores(session.model,lens,spec,RECEIVER,receiver,labels)[TARGET]
        return float(logits[1]-logits[0])
    return x,groups,pos,clean,moved,score


def examine(session,lens,spec,centers,meta,a,b,alt,root):
    person=meta["person"]
    original=a["person_to_box"][person]
    x,groups,pos,clean,moved,score=projected_context(session,lens,spec,centers,meta,a,b,alt,stimulus)
    def restored(indices):
        v=moved["values"].clone()
        v[indices]=clean["values"][indices]
        receiver=moved["receiver"].clone()
        receiver[spec.head_slice(TARGET)]=mix(moved["attention"],v,moved["gate"])
        return score(receiver)
    # Earlier positions are causally upstream of the source and provide negative controls.
    torch.testing.assert_close(moved["values"][:pos],clean["values"][:pos])
    all_positions=list(range(x.shape[1]))
    free=restored([])
    base=score(clean["receiver"])
    append(root/"contexts.jsonl",dict(**meta,source_position=pos,tokens=session.tok.convert_ids_to_tokens(x[0].tolist()),
           groups=groups,baseline=base,free=free,all_restored=restored(all_positions),actual=score(moved["receiver"]),
           clean_answer=session.answer(x),expected=a["box_to_color"][original]))
    for role,indices in groups.items():
        # Match counts on each side of the causal boundary where feasible.
        rng=random.Random(str((meta,role)))
        controls=[]
        for eligible in ([i for i in all_positions if i<pos],[i for i in all_positions if i>=pos]):
            count=len(set(indices)&set(eligible))
            pool=sorted(set(eligible)-set(indices))
            if len(pool)<count:
                pool=eligible
            controls.extend(rng.sample(pool,count))
        removed=free-restored(indices)
        control=free-restored(controls)
        append(root/"restorations.jsonl",dict(**meta,role=role,indices=indices,control_indices=controls,
               removed=removed,control_removed=control,paired=removed-control))


def summary(root):
    by=defaultdict(lambda:defaultdict(list))
    for r in rows(root/"restorations.jsonl"):
        for metric in ("removed","paired"):
            by[r["condition"],r["role"],metric][r["family"]].append(r[metric])
    rng=random.Random(42)
    out=[]
    for (condition,role,metric),groups in by.items():
        vals=[mean(v) for v in groups.values()]
        boot=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(2000))
        out.append(dict(condition=condition,role=role,metric=metric,mean=mean(vals),
                        families=len(vals),low=boot[49],high=boot[1949]))
    save(root/"summary.json",out)


def main(argv=None, session_factory=Session):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    root=parser.parse_args(argv).run_dir
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    try:
        generate(dict(seed=14327,families_per_split=dict(train=1,validation=10,test=20)),root/"dataset")
        save(root/"config.json",dict(revision=REV,centroids_sha256=hashlib.sha256(CENTERS.read_bytes()).hexdigest(),
                                     primary="both",source=[SOURCE,HEAD],receiver=[RECEIVER,TARGET]))
        session=session_factory("qwen3.5-4b",False,revision=REV)
        spec=LENSES["qwen3.5-4b"]
        with torch.inference_mode():
            if not verify_gate(session,rows(root/"dataset/validation.jsonl"),root):
                save(root/"status.json",dict(status="gate_failed"))
                return
            centers={k:torch.tensor(v,device=session.model.device) for k,v in json.loads(CENTERS.read_text()).items()}
            lens=load_jz(spec,jz_path(spec,n_prompts=1000))
            lens.jacobians[RECEIVER]=lens.jacobians[RECEIVER].to(session.model.device)
            cases=list(trials(rows(root/"dataset/test.jsonl")))
            for i,(meta,a,b,alt) in enumerate(cases,1):
                examine(session,lens,spec,centers,meta,a,b,alt,root)
                logging.info("Completed contrast %d/%d",i,len(cases))
        summary(root)
        save(root/"status.json",dict(status="value_positions_complete"))
    except Exception as exc:
        logging.exception("Value-position experiment failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise


if __name__=="__main__":
    main()
