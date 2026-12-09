"""Run the boxes behavioral gate, then trace a qualifying Llama checkpoint."""
import argparse
import csv
import json
import logging
import re
import shutil
from collections import defaultdict
from pathlib import Path

from ..datasets.boxes import BOXES, COLORS, generate, questions
from ..inference import PROFILES, encode_prompt


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def parse(text, choices):
    labels = "|".join(choices)
    match = re.fullmatch(rf"\s*(?:(?:the (?:answer|color|box) is|box)\s+)?({labels})[.!]?\s*",
                         text, re.IGNORECASE)
    return next((v for v in choices if match and v.lower() == match[1].lower()), None)


class Session:
    def __init__(self, profile, offline, revision=None):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id, self.style = PROFILES[profile]
        self.snapshot = snapshot_download(model_id, revision=revision, local_files_only=offline,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "merges.txt", "tokenizer*","pytorch_model*.bin"] if offline else ["*.json","*.safetensors","*.model","*.jinja","merges.txt","tokenizer*"])
        self.tok = AutoTokenizer.from_pretrained(self.snapshot)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.snapshot, torch_dtype=dtype,
            attn_implementation="eager").eval().to("cuda")

    def tokens(self, q):
        prompt = q["prompt"].replace("Use only the facts in this scenario.",
            "Use only the facts in this scenario. Answer with one word.")
        return encode_prompt(self.tok, prompt, self.style)[1].input_ids.to("cuda")

    def answer(self, ids):
        out = self.model.generate(ids, attention_mask=ids.new_ones(ids.shape), do_sample=False,
            max_new_tokens=8, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def pairs(scenes):
    groups = defaultdict(dict)
    for s in scenes:
        for q in questions(s):
            if q["kind"] == "two_hop":
                key = (s["family_id"], s["color_swap"], q["person"])
                groups[key][s["name_swap"]] = (s, q)
    for key, group in groups.items():
        yield key, group[False], group[True]


def gate(session, scenes, root):
    predictions = {}
    controls = defaultdict(list)
    for i, scene in enumerate(scenes, 1):
        for q in questions(scene):
            raw = session.answer(session.tokens(q))
            predicted = parse(raw, BOXES if q["kind"] == "person_to_box" else COLORS)
            ok = predicted == q["answer"]
            if q["kind"] == "two_hop":
                predictions[scene["scene_id"], q["person"]] = ok
            else:
                controls[q["kind"]].append(ok)
            append(root/"generations.jsonl", dict(**q, scene=scene["scene_id"], raw=raw, predicted=predicted))
        logging.info("validation scene %d/%d", i, len(scenes))
    changed = []
    for (family, color_swap, person), (a, qa), (b, qb) in pairs(scenes):
        ok = predictions[a["scene_id"], person] and predictions[b["scene_id"], person]
        differs = qa["answer"] != qb["answer"]
        (changed if differs else controls["unchanged_pair"]).append(ok)
        append(root/"pairs.jsonl", dict(family=family, color_swap=color_swap, person=person,
                                        changed=differs, fully_correct=ok))
    report = dict(correct=sum(changed), total=len(changed), passed=5*sum(changed)>=4*len(changed),
                  controls={k:dict(correct=sum(v),total=len(v)) for k,v in controls.items()})
    save(root/"gate.json", report)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--model", choices=["pythia-160m","llama3.1-8b-instruct","qwen3-8b","qwen3.5-4b"], required=True)
    run.add_argument("--offline", action="store_true")
    run.add_argument("--dataset-config", type=Path, default=Path("configs/datasets/boxes-v1.json"))
    run.add_argument("--smoke", action="store_true", help="One family per split; pipeline check only")
    for p in (run, sub.add_parser("archive")):
        p.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.action == "archive":
        if not (root/"status.json").is_file():
            parser.error("Expected a run directory with status.json")
        print(shutil.make_archive(str(root) + "-results", "zip", root))
        return
    root.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(root/"progress.log"),
                        logging.StreamHandler()], format="%(asctime)s %(levelname)s %(message)s")
    try:
        import torch
        config = json.loads(args.dataset_config.read_text())
        if args.smoke:
            config["families_per_split"] = dict.fromkeys(["train","validation","test"], 1)
        save(root/"config.json", dict(model=args.model, dataset=config, smoke=args.smoke, threshold=.8))
        generate(config, root/"dataset")
        logging.info("Loading %s", args.model)
        session = Session(args.model, args.offline)
        save(root/"checkpoint.json", dict(model=PROFILES[args.model][0], revision=Path(session.snapshot).name,
             gpu=torch.cuda.get_device_name(), torch=torch.__version__))
        with torch.inference_mode():
            passed = gate(session, rows(root/"dataset/validation.jsonl"), root)
            status = "gate_failed"
            if passed:
                status = "behavior_only"
                if args.model in {"llama3.1-8b-instruct", "qwen3.5-4b"} and not args.smoke:
                    from .transfer import trace
                    trace(session, root, PROFILES[args.model][0])
                    status = "trace_complete"
        save(root/"status.json", dict(status=status))
        logging.info(status)
    except Exception as exc:
        save(root/"status.json", dict(status="error", error=str(exc)))
        logging.exception("Run failed")
        raise


if __name__ == "__main__":
    main()
