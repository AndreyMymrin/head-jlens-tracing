"""Run one answer-position forward pass on a Hugging Face causal LM."""

import argparse
import json
from pathlib import Path


# Hub checkpoint, prompt format. Qwen's template has a dedicated thinking switch.
PROFILES = {
    "pythia-160m": ("EleutherAI/pythia-160m", "completion"),
    "pythia-1b": ("EleutherAI/pythia-1b", "completion"),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "qwen3"),
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5","qwen2.5"),
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "qwen3"),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "qwen3"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "qwen3"),
    "gemma2-9b-it": ("google/gemma-2-9b-it", "chat"),
    "llama3.1-8b-instruct": ("meta-llama/Llama-3.1-8B-Instruct", "chat"),
}

EXAMPLE = """Use only the facts below.
Box A contains red.
Box B contains green.
Alice has box B.
Bob has box A.
Question: What color is in Alice's box?
Answer:"""


def encode_prompt(tokenizer, prompt, style):
    if style == "completion":
        rendered = prompt
    else:
        messages = [{"role": "user", "content": prompt}]
        options = {"enable_thinking": False} if style == "qwen3" else {}
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **options
        )
    # Chat templates supply their own control tokens.
    inputs = tokenizer(rendered, add_special_tokens=style == "completion", return_tensors="pt")
    return rendered, inputs


def run(profile, prompt, revision="main", top_k=5, offline=False, load_in_4bit=False):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and PyTorch wheel.")
    device = torch.device("cuda")
    major, minor = torch.cuda.get_device_capability(device)
    dtype = torch.bfloat16 if major >= 8 else torch.float32
    # Eager attention works on Pascal and exposes standard attention modules for hooks.
    model_id, style = PROFILES[profile]
    hub = dict(revision=revision, local_files_only=offline)
    source = model_id
    if offline:
        from huggingface_hub import snapshot_download

        source = snapshot_download(model_id, revision=revision, local_files_only=True)
        revision = Path(source).name
    tokenizer = AutoTokenizer.from_pretrained(source, **hub)
    rendered, inputs = encode_prompt(tokenizer, prompt, style)
    model_options = {"torch_dtype": dtype, "attn_implementation": "eager"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )
        model_options["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(source, **model_options, **hub)
    if not load_in_4bit:
        model = model.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs.to(device), use_cache=False).logits[0, -1].float()
        values, ids = logits.topk(min(top_k, logits.numel()))
    predictions = [
        {"id": i, "text": tokenizer.decode([i], skip_special_tokens=False), "logit": v}
        for i, v in zip(ids.tolist(), values.tolist())
    ]
    return {
        "model": model_id, "revision": getattr(model.config, "_commit_hash", None) or revision,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(device), "compute_capability": [major, minor],
        "dtype": str(dtype), "quantization": "nf4" if load_in_4bit else None,
        "prompt_format": style, "rendered_prompt": rendered,
        "input_tokens": inputs["input_ids"].shape[-1], "generated_tokens": 0,
        "next_tokens": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PROFILES, required=True)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path, help="UTF-8 prompt, used verbatim")
    parser.add_argument("--revision", default="main", help="Hub revision or commit SHA")
    parser.add_argument("--offline", action="store_true", help="Use cached files only")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load NF4 weights on GPU")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if prompt is None:
        prompt = EXAMPLE
    if not prompt.strip() or args.top_k < 1:
        parser.error("Provide a nonempty prompt and a positive --top-k.")
    print(json.dumps(run(args.model, prompt, args.revision, args.top_k, args.offline, args.load_in_4bit), indent=2))


if __name__ == "__main__":
    main()
