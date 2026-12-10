"""Paired prompt factorial and receiver suffix-token restoration and insertion."""
import argparse
import hashlib
import itertools
import json
import logging
import random
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean

import torch

from ..datasets.boxes import generate
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.model import load_jz
from .mechanism import mix
from .pipeline import Session, append, rows, save
from .value_positions import CENTERS, REV, TARGET, RECEIVER, projected_context, trials, verify_gate

CELLS = list(itertools.product((0, 1), repeat=3))


def template(scene, person, cell):
    frame, question, order = cell
    owners, colors = scene["person_to_box"], scene["box_to_color"]
    keys = [("owner", n) for n in owners] + [("color", b) for b in colors]
    if order:
        random.Random(scene["family_id"]).shuffle(keys)
    else:
        keys = [("color", line.split()[1]) if line.startswith("Box ") else ("owner", line.split()[0])
                for line in scene["context"].splitlines()[1:]]
    instruction = ("Answer with one color word." if frame else
                   "Use only the facts in this scenario. Answer with one word.")
    segments = [(instruction+"\n", "instruction")]
    for role, k in keys:
        if role == "owner":
            text = f"{k} uses locker {owners[k]}." if frame else f"{k} has box {owners[k]}."
        else:
            text = f"The item in locker {k} is {colors[k]}." if frame else f"Box {k} contains {colors[k]}."
        segments.append((text+"\n", role))
    prefix = "Which color will" if question else "What color is in"
    suffix = " find in their locker?" if question else "'s box?"
    return segments + [(("" if frame else "Question: ")+prefix,"question_prefix"),
                       (" "+person,"subject"), (suffix+("" if frame else "\nAnswer:"),"question_suffix")]


def swaps(clean, moved, indices):
    """Replace only the selected rows in each direction without changing either endpoint."""
    restored, inserted = moved.clone(), clean.clone()
    restored[indices], inserted[indices] = clean[indices], moved[indices]
    return restored, inserted


def measure(session,lens,spec,centers,meta,a,b,alt,cell,root):
    x,groups,_,clean,moved,score = projected_context(
        session,lens,spec,centers,meta,a,b,alt,partial(template,cell=cell))
    baseline = score(clean["receiver"])
    free = score(moved["receiver"])
    append(root/"templates.jsonl",dict(**meta,cell=cell,clean=baseline,patched=free,delta=free-baseline))
    if cell != (1,1,1):
        return
    def read(values):
        receiver = moved["receiver"].clone()
        receiver[spec.head_slice(TARGET)] = mix(moved["attention"],values,moved["gate"])
        return score(receiver)
    low, high = read(clean["values"]), read(moved["values"])
    positions = groups["chat_suffix"]
    tokens = session.tok.convert_ids_to_tokens(x[0].tolist())
    for name,offsets in ([("all",list(range(len(positions))))] +
                         [("single",[i]) for i in range(len(positions))] +
                         [("pair",[i,i+1]) for i in range(len(positions)-1)]):
        idx=[positions[i] for i in offsets]
        restore,insert=swaps(clean["values"],moved["values"],idx)
        append(root/"tokens.jsonl",dict(**meta,kind=name,offsets=offsets,indices=idx,
               tokens=[tokens[i] for i in idx],clean_values=low,patched_values=high,
               removed=high-read(restore),transferred=read(insert)-low))


def summarize(root):
    cases=defaultdict(dict)
    for r in rows(root/"templates.jsonl"):
        cases[r["family"],r["person"],r["condition"],r["reverse"]][tuple(r["cell"])]=r["delta"]
    groups=defaultdict(lambda:defaultdict(list))
    for (family,_,condition,_reverse),v in cases.items():
        groups[condition,"new_minus_old"][family].append(v[1,1,1]-v[0,0,0])
        for i,name in enumerate(("frame","question","order")):
            diffs=[]
            for cell in CELLS:
                if cell[i]:
                    continue
                other=list(cell)
                other[i]=1
                diffs.append(v[tuple(other)]-v[cell])
            groups[condition,name][family].append(mean(diffs))
    for r in rows(root/"tokens.jsonl"):
        label=f'{r["kind"]}-{r["offsets"]}-{r["tokens"]}'
        for metric in ("removed","transferred"):
            groups[r["condition"],label+" "+metric][r["family"]].append(r[metric])
    rng=random.Random(42)
    out=[]
    for (cond,name),families in groups.items():
        values=[mean(v) for v in families.values()]
        boot=sorted(mean(rng.choices(values,k=len(values))) for _ in range(2000))
        out.append(dict(condition=cond,contrast=name,families=len(values),mean=mean(values),
                        low=boot[49],high=boot[1949]))
    save(root/"summary.json",out)


def main(argv=None, session_factory=Session):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    root=parser.parse_args(argv).run_dir
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    try:
        generate(dict(seed=14327,families_per_split=dict(train=1,validation=10,test=20)),root/"dataset")
        save(root/"config.json",dict(revision=REV,factor_order=["frame","question","order"],cells=CELLS,
             primary="both",centroids_sha256=hashlib.sha256(CENTERS.read_bytes()).hexdigest()))
        session=session_factory("qwen3.5-4b",False,revision=REV)
        with torch.inference_mode():
            validation=rows(root/"dataset/validation.jsonl")
            passed=[]
            for cell in CELLS:
                path=root/("gate-"+"".join(map(str,cell)))
                path.mkdir()
                passed.append(verify_gate(session,validation,path,partial(template,cell=cell)))
            if not all(passed):
                save(root/"status.json",dict(status="gate_failed",passed=passed))
                return
            spec=LENSES["qwen3.5-4b"]
            lens=load_jz(spec,jz_path(spec,n_prompts=1000))
            lens.jacobians[RECEIVER]=lens.jacobians[RECEIVER].to(session.model.device)
            centers={k:torch.tensor(v,device=session.model.device) for k,v in json.loads(CENTERS.read_text()).items()}
            for i,(meta,a,b,alt) in enumerate(trials(rows(root/"dataset/test.jsonl")),1):
                for cell in CELLS:
                    measure(session,lens,spec,centers,meta,a,b,alt,cell,root)
                logging.info("Completed matched contrast %d/240",i)
            summarize(root)
        save(root/"status.json",dict(status="suffix_templates_complete"))
    except Exception as exc:
        logging.exception("Stage failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise


if __name__=="__main__":
    main()
