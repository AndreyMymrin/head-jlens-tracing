"""Compare Qwen checkpoints on pilot or independent three-hop behavioral gates."""
import argparse
import csv
import fnmatch
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .pipeline import Session, parse, rows, save
from .three_hop import dataset, gate, scene
from ..datasets.boxes import COLORS
from ..inference import PROFILES, encode_prompt

MODELS = ("qwen3-8b", "qwen3.5-9b")


def checksum(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if entry["sha256"]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return digest == entry["sha256"]
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}".encode()+b"\0"+data).hexdigest() == entry["blob_id"]


def prepare(manifest, cache):
    from huggingface_hub import HfApi
    patterns = ("*.json","*.safetensors","*.jinja","*.model","merges.txt","tokenizer*")
    if manifest.exists():
        specs = json.loads(manifest.read_text())
    else:
        specs = {}
        for profile in MODELS:
            repo = PROFILES[profile][0]
            info = HfApi().model_info(repo, files_metadata=True)
            files = [dict(name=f.rfilename,size=f.size,sha256=f.lfs.sha256 if f.lfs else None,
                          blob_id=f.blob_id) for f in info.siblings
                     if "/" not in f.rfilename and any(fnmatch.fnmatchcase(f.rfilename,p) for p in patterns)]
            specs[profile] = dict(repo=repo,revision=info.sha,files=files)
        manifest.parent.mkdir(parents=True,exist_ok=True)
        save(manifest,specs)
    from urllib.parse import quote
    for profile, spec in specs.items():
        snapshot=cache/("models--"+spec["repo"].replace("/","--"))/"snapshots"/spec["revision"]
        snapshot.mkdir(parents=True,exist_ok=True)
        for entry in spec["files"]:
            path=snapshot/entry["name"]
            if checksum(path,entry):
                print("Verified",profile,entry["name"],flush=True)
                continue
            fd,tmp=tempfile.mkstemp(dir=snapshot)
            os.close(fd)
            try:
                url=f'https://huggingface.co/{spec["repo"]}/resolve/{spec["revision"]}/{quote(entry["name"])}?download=true'
                subprocess.run(["curl","-fL","--retry","3","-o",tmp,url],check=True)
                if not checksum(Path(tmp),entry):
                    raise ValueError(f"Integrity failure: {path}")
                os.replace(tmp,path)
            finally:
                Path(tmp).unlink(missing_ok=True)
        verify(spec, snapshot)
    print("Both snapshots verified. Manifest:",manifest,flush=True)


def verify(spec, snapshot):
    from transformers import AutoConfig, AutoTokenizer
    for entry in spec["files"]:
        p=snapshot/entry["name"]
        if not checksum(p,entry):
            raise ValueError(f"Missing or corrupt file: {p}; rerun prepare")
        if p.suffix==".json":
            json.loads(p.read_bytes())
    AutoConfig.from_pretrained(snapshot,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    text="What color is the item belonging to Alice?"
    rendered,inputs=encode_prompt(tok,text,"qwen3")
    if text not in rendered or inputs.input_ids.shape[1]==0:
        raise ValueError("Invalid rendered prompt")
    if rendered.count("<think>") != rendered.count("</think>"):
        raise ValueError("Thinking prefix is open")
    index=snapshot/"model.safetensors.index.json"
    if index.exists():
        declared={e["name"] for e in spec["files"]}
        if not set(json.loads(index.read_bytes())["weight_map"].values()) <= declared:
            raise ValueError("Manifest omits weight shards")


def run_one(profile,spec,root,cache,suite="pilot",seed=20261211,variants=8):
    import torch
    import transformers
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    try:
        snapshot=cache/("models--"+spec["repo"].replace("/","--"))/"snapshots"/spec["revision"]
        logging.info("Verifying checkpoint files for %s", profile)
        verify(spec,snapshot)
        from .behavioral_holdout import independent_families, clustered_summary
        families = independent_families(seed, variants) if suite == "independent" else dataset()["validation"]
        save(root/"dataset_config.json",dict(suite=suite,seed=seed,variants=variants,
             families_sha256=hashlib.sha256(json.dumps(families,sort_keys=True).encode()).hexdigest()))
        save(root/"families.json",families)
        logging.info("Loading %s; suite=%s, scenes=%d", profile, suite, len(families))
        session=Session(profile,True,revision=spec["revision"])
        save(root/"checkpoint.json",dict(profile=profile,revision=spec["revision"],thinking=False,
             max_new_tokens=8,do_sample=False,torch=torch.__version__,transformers=transformers.__version__,
             gpu=torch.cuda.get_device_name(),dtype=str(session.model.dtype)))
        prompts=[]
        for f in families:
            for rule in (0,1):
                for owner in (0,1):
                    seg,expected=scene(f,owner,rule,False)
                    text="".join(t for t,_ in seg)
                    rendered,_=encode_prompt(session.tok,text,"qwen3")
                    prompts.append(dict(family=f["id"],owner=owner,rule=rule,prompt=text,
                                        rendered_prompt=rendered,expected=expected))
        save(root/"prompts.json",prompts)
        with torch.inference_mode():
            passed=gate(session,families,root)
        records=rows(root/"generations.jsonl")
        summary=json.loads((root/"gate.json").read_text())
        summary.update(individual_correct=sum(parse(r["raw"],COLORS)==r["expected"] for r in records),
                       individual_total=len(records),unparseable=sum(parse(r["raw"],COLORS) is None for r in records))
        save(root/"uncertainty.json",clustered_summary(records,families))
        save(root/"summary.json",summary)
        save(root/"status.json",dict(status="behavior_complete",passed=passed))
    except Exception as exc:
        logging.exception("Behavioral comparison failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","worker"))
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--suite",choices=("pilot","independent"),default="pilot")
    parser.add_argument("--seed",type=int,default=20261211)
    parser.add_argument("--variants",type=int,default=8)
    args=parser.parse_args()
    if args.variants < 1:
        parser.error("--variants must be positive")
    from huggingface_hub.constants import HF_HUB_CACHE
    cache=Path(HF_HUB_CACHE)
    if args.action=="prepare":
        prepare(args.manifest,cache)
        return
    specs=json.loads(args.manifest.read_text())
    if not args.run_dir:
        parser.error("--run-dir is required")
    if args.action=="worker":
        if not args.model:
            parser.error("--model is required")
        run_one(args.model,specs[args.model],args.run_dir,cache,args.suite,args.seed,args.variants)
        return
    root=args.run_dir.resolve()
    root.mkdir(parents=True,exist_ok=False)
    save(root/"manifest.json",specs)
    save(root/"protocol.json",dict(suite=args.suite,seed=args.seed,variants=args.variants,
         paired_threshold=0.8,thinking=False))
    results=[]
    for model in MODELS:
        # Process exit releases all model allocations before loading the next checkpoint.
        command=[sys.executable,"-m",__spec__.name,"worker","--model",model,
                 "--manifest",str((root/"manifest.json")),"--run-dir",str(root/model),
                 "--suite",args.suite,"--seed",str(args.seed),"--variants",str(args.variants)]
        with (root/(model+"-console.log")).open("w") as stream:
            completed=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        if completed.returncode:
            results.append(dict(model=model,status="error"))
        else:
            results.append(dict(model=model,status="complete",**json.loads((root/model/"summary.json").read_text())))
        save(root/"comparison.json",results)
        print(model,results[-1],flush=True)
    fields=list(dict.fromkeys(k for row in results for k in row))
    with (root/"comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    save(root/"status.json",dict(status="comparison_complete" if all(r["status"]=="complete" for r in results) else "comparison_incomplete"))
    if any(r["status"]=="error" for r in results):
        raise SystemExit(1)


if __name__=="__main__":
    main()
