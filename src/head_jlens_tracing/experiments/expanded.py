"""Frozen expanded three-hop assignments and a mandatory generated-answer gate."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import logging
from pathlib import Path
import random

from ..datasets.boxes import BOXES, COLORS, NAMES
from ..jlens.fit_9b import PROFILE, REVISION, atomic_json
from .three_hop import ITEMS, scene, inputs
from .pipeline import Session, parse
from .behavioral_holdout import clustered_summary

LOCKERS = (*BOXES, "E", "F")
OBJECTS = (*ITEMS, "pen", "cup")
SEED = 20261214
SPLITS = ("validation", "selection", "evaluation", "test")


def assignments(pool):
    groups = defaultdict(list)
    for x in itertools.permutations(pool, 4):
        if x[0] < x[1]:
            groups[x[:2]].append(x)
    return groups


def dataset():
    """Stratify by unordered focal pairs, blocking both experimental swaps."""
    rng = random.Random(SEED)
    result = {k: [] for k in SPLITS}
    for (lp, lockers), (ip, items) in itertools.product(
            assignments(LOCKERS).items(), assignments(OBJECTS).items()):
        # Exclude every original canonical assignment, including the old holdout.
        pool = [(l,t) for l,t in itertools.product(lockers,items)
                if not (set(l)<=set(BOXES) and set(t)<=set(ITEMS))]
        for split,(l,t) in zip(("validation","selection","selection","evaluation","test"),
                               rng.sample(pool,5),strict=True):
            result[split].append(dict(id="".join(l)+"-"+"-".join(t),
                lockers=list(l), items=list(t), colors=rng.sample(COLORS,4),
                order=rng.sample(range(12),12), stratum="".join(lp)+"-"+"-".join(ip)))
    for families in result.values():
        rng.shuffle(families)
    return result


def score(records, families):
    expected = {(f["id"],o,r):scene(f,o,r,False)[1] for f in families
                for o,r in itertools.product(range(2),repeat=2)}
    ok = {}
    for row in records:
        key = row["family"],row["owner"],row["rule"]
        if key in ok or key not in expected or row["expected"]!=expected[key]:
            raise ValueError("Duplicate, unexpected or mislabeled generation")
        ok[key] = parse(row["raw"],COLORS)==expected[key]
    if ok.keys()!=expected.keys():
        raise ValueError("Missing validation generations")
    ownership = sum(all(ok[f["id"],o,r] for o in (0,1)) for f in families for r in (0,1))
    rule = sum(all(ok[f["id"],o,r] for r in (0,1)) for f in families for o in (0,1))
    n = 2*len(families)
    return dict(ownership_correct=ownership,rule_correct=rule,pairs_per_check=n,
                required=(4*n+4)//5,passed=n>0 and min(ownership,rule)*5>=4*n,
                individual_correct=sum(ok.values()),individual_total=len(ok),
                unparseable=sum(parse(x["raw"],COLORS) is None for x in records))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def approved_split(root, split="selection"):
    """Fail closed before exposing expanded assignments to downstream analysis."""
    root = Path(root)
    if split not in ("selection","evaluation","test"):
        raise ValueError("Unknown downstream split")
    data = dataset()
    protocol = read(root/"protocol.json")
    status = read(root/"status.json")
    if (status["status"]!="gate_passed" or protocol["revision"]!=REVISION
            or protocol["profile"]!=PROFILE or protocol["dataset"]!=fingerprint(data)
            or protocol["thinking"] is not False):
        raise ValueError("Expanded behavioral gate not passed for this dataset and model")
    records = [json.loads(line) for line in (root/"generations.jsonl").read_bytes().splitlines()]
    result = score(records,data["validation"])
    if not result["passed"] or result!=read(root/"gate.json") or fingerprint(records)!=status["records"]:
        raise ValueError("Gate evidence mismatch")
    return data[split]


def run(root, manifest, resume):
    import torch
    import transformers
    from huggingface_hub.constants import HF_HUB_CACHE
    from .compare_three_hop import verify
    from ..inference import PROFILES
    from ..jlens.fit_9b import guard_identity
    checkpoint = read(manifest)[PROFILE]
    if checkpoint["revision"]!=REVISION or checkpoint["repo"]!=PROFILES[PROFILE][0]:
        raise ValueError("Expected the pinned behavioral checkpoint")
    data = dataset()
    protocol = dict(profile=PROFILE,revision=REVISION,dataset=fingerprint(data),seed=SEED,
                    thinking=False,do_sample=False,max_new_tokens=8,torch=str(torch.__version__),
                    transformers=transformers.__version__,counts={k:len(v) for k,v in data.items()})
    root.mkdir(parents=True,exist_ok=resume)
    guard_identity(root,protocol,resume)
    logging.basicConfig(force=True,level=logging.INFO,format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    atomic_json(root/"protocol.json",protocol)
    atomic_json(root/"families.json",data)
    try:
        atomic_json(root/"status.json",dict(status="loading"))
        logging.info("Verifying pinned Qwen3.5-9B")
        verify(checkpoint,Path(HF_HUB_CACHE)/"models--Qwen--Qwen3.5-9B"/"snapshots"/REVISION)
        session = Session(PROFILE,True,revision=REVISION)
        labels = [*NAMES,*BOXES,*ITEMS,*COLORS,"E","F","pen","cup"]
        tokens = {x:session.tok.encode(" "+x,add_special_tokens=False) for x in labels}
        atomic_json(root/"concept_tokens.json",tokens)
        if any(len(x)!=1 for x in tokens.values()) or len({tuple(x) for x in tokens.values()})!=len(labels):
            raise ValueError("Incompatible concept tokenization, see concept_tokens.json")
        families = data["validation"]
        items = root/"items"
        items.mkdir(exist_ok=True)
        records = []
        atomic_json(root/"status.json",dict(status="validating"))
        with torch.inference_mode():
            for i,f in enumerate(families,1):
                path = items/(f["id"]+".json")
                if not path.exists():
                    rows = []
                    for r,o in itertools.product(range(2),repeat=2):
                        ids,_ = inputs(session,f,o,r,False)
                        segments,expected = scene(f,o,r,False)
                        rows.append(dict(family=f["id"],owner=o,rule=r,expected=expected,
                                         prompt="".join(t for t,_ in segments),ids=ids[0].tolist(),
                                         raw=session.answer(ids)))
                    atomic_json(path,rows)
                records.extend(read(path))
                logging.info("Validation family %d/%d",i,len(families))
        result = score(records,families)
        (root/"generations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")
        atomic_json(root/"gate.json",result)
        atomic_json(root/"uncertainty.json",clustered_summary(records,families))
        atomic_json(root/"status.json",dict(status="gate_passed" if result["passed"] else "gate_failed",
                                           records=fingerprint(records)))
        logging.info("Behavioral gate %s",result)
    except BaseException as exc:
        logging.exception("Validation interrupted")
        atomic_json(root/"status.json",dict(status="error",error=str(exc)))
        raise
    if not result["passed"]:
        raise SystemExit(2)
    approved_split(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("generate","validate","check"))
    parser.add_argument("--run-dir",required=True,type=Path)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if args.action=="generate":
        args.run_dir.mkdir(parents=True,exist_ok=False)
        atomic_json(args.run_dir/"families.json",dataset())
    elif args.action=="check":
        print("Verified gate. Selection families:",len(approved_split(args.run_dir)))
    elif args.manifest is None:
        parser.error("validate requires --manifest")
    else:
        run(args.run_dir,args.manifest,args.resume)


if __name__=="__main__":
    main()
