# Run Qwen head J-lens tracing on RunPod

Use one L40S (48 GB), a CUDA 12.8-compatible NVIDIA driver, Python 3.11 with venv, Git and curl. Run the Bash blocks in order. The first three blocks prepare and verify the pod. They do not start an experiment. A replacement pod may lose /root; mount the same persistent /workspace volume to reuse verified downloads and results.

## 1. Prepare the checkout and interpreter

The editable build writes metadata into the checkout. The previous installation failed on the mounted volume, and later shells picked up /usr/local/bin/python. Keep the checkout in /root and use the explicit venv interpreter in every command. This block works for a fresh clone or an existing main checkout. Resolve any Git conflict before continuing.

~~~bash
(
  set -euo pipefail
  repo=/root/head-jlens-tracing
  if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/AndreyMymrin/head-jlens-tracing.git "$repo"
  fi
  cd "$repo"
  test "$(git branch --show-current)" = main
  git pull --ff-only origin main
  test -f src/head_jlens_tracing/experiments/replication.py
  unset PYTHONPATH
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  export PIP_CACHE_DIR=/root/.cache/pip
  mkdir -p /workspace/results /workspace/.cache/huggingface
  bash scripts/runpod/setup.sh
  .venv/bin/python -m pip install 'transformers>=5.8,<6' 'jlens @ git+https://github.com/anthropics/jacobian-lens.git'
  .venv/bin/python -m pip check
  .venv/bin/python -c 'import sys, torch, transformers; from jlens import JacobianLens, from_hf; assert torch.cuda.is_available(); print(sys.executable, torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))'
  .venv/bin/python -m pytest -q
)
~~~

## 2. Verify and repair the persistent cache

The Hub reported completed transfers even though the snapshot contained unreadable JSON, missing or incomplete shards, a nonfunctional chat template and an empty lens. The underlying storage or transport cause was not established. The following block checks files against pinned upstream metadata and downloads only missing or mismatched content via HTTPS. Allow space for a temporary copy of the largest file. Do not run two repairs against the same snapshot at once. The model and lens are public.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH HF_HUB_OFFLINE
  export HF_HOME=/workspace/.cache/huggingface
  export HF_HUB_CACHE="$HF_HOME/hub"
  .venv/bin/python -u - <<'PY'
import fnmatch
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

from huggingface_hub import HfApi

hub = Path(os.environ["HF_HUB_CACHE"])
model = "Qwen/Qwen3.5-4B"
model_rev = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
lens = "fmerlo/head-level-jlens"
lens_rev = "31a6a7de1c381ebe3afebcbf0d7dd5e7aca519d6"
lens_file = "qwen3.5-4b_Jzfit_n1000.pt"

def verified(path, meta):
    if not path.is_file() or path.stat().st_size != meta.size:
        return False
    if meta.lfs:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == meta.lfs.sha256
    data = path.read_bytes()
    header = f"blob {len(data)}".encode() + bytes([0])
    return hashlib.sha1(header + data).hexdigest() == meta.blob_id

def prepare(repo, revision, patterns):
    cache = hub / ("models--" + repo.replace("/", "--"))
    snapshot = cache / "snapshots" / revision
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    assert info.sha == revision
    for meta in info.siblings:
        name = meta.rfilename
        if "/" in name or not any(fnmatch.fnmatchcase(name, p) for p in patterns):
            continue
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if verified(path, meta):
            print("Verified", name)
            continue
        print("Repairing", name)
        fd, tmp = tempfile.mkstemp(dir=path.parent)
        os.close(fd)
        try:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(name)}?download=true"
            subprocess.run(["curl", "-fL", "--retry", "3", "-o", tmp, url], check=True)
            if not verified(Path(tmp), meta):
                raise ValueError(f"Download failed integrity check: {name}")
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return snapshot

snapshot = prepare(model, model_rev, ["*.json","*.safetensors","*.model","*.jinja","merges.txt","tokenizer*"])
for p in snapshot.glob("*.json"):
    json.loads(p.read_bytes())
index = json.loads((snapshot/"model.safetensors.index.json").read_bytes())
assert all((snapshot/name).is_file() for name in set(index["weight_map"].values()))
lens_dir = prepare(lens, lens_rev, [lens_file])
assert (lens_dir/lens_file).is_file()
# The project requests this lens via main. Bind its offline cache to the verified revision.
ref = lens_dir.parents[1] / "refs" / "main"
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(lens_rev)
PY
)
~~~

## 3. Test the actual offline loaders before paying for validation

The standard CUDA preflight did not exercise the tokenizer, chat template or lens. Replication normally loads the lens only after the behavioral gate. This check also loads the model on the GPU and releases it when Python exits.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  .venv/bin/python - <<'PY'
from head_jlens_tracing.experiments.pipeline import Session
from head_jlens_tracing.inference import encode_prompt
from head_jlens_tracing.jlens.merlo.config import LENSES, jz_path
from head_jlens_tracing.jlens.merlo.model import load_jz

s = Session("qwen3.5-4b", False, revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
question = "What color is grass?"
rendered, inputs = encode_prompt(s.tok, question, s.style)
assert question in rendered and inputs.input_ids.shape[-1] > 0
spec = LENSES["qwen3.5-4b"]
lens = load_jz(spec, jz_path(spec, n_prompts=1000))
assert len(lens.source_layers) == 8
print("Model, non-thinking prompt and eight-layer lens verified.")
PY
)
~~~

## 4. Run, monitor and archive

Run this block after preflight succeeds. It records the directory in a persistent text file so a second terminal or a later login can find the same run. The pipeline creates the directory itself. A fresh name avoids mixing a failed run with a successful one.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/qwen-replication-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-qwen-replication.txt
  .venv/bin/python -m head_jlens_tracing.experiments.replication --run-dir "$run_dir"
)
~~~

In another terminal:

~~~bash
run_dir=$(cat /workspace/results/latest-qwen-replication.txt)
tail -F "$run_dir/progress.log"
~~~

After the process exits, this independent block checks the outcome and creates and tests the ZIP. Inspect the printed directory if several jobs were launched. To archive an older run, replace the first assignment with its exact absolute path.

~~~bash
(
  set -euo pipefail
  run_dir=$(cat /workspace/results/latest-qwen-replication.txt)
  echo "$run_dir"
  cat "$run_dir/status.json"
  tail -n 5 "$run_dir/progress.log"
  unset PYTHONPATH
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  ls -lh "${run_dir}-results.zip"
)
~~~

Download the printed ZIP before stopping the pod. A completed replication reports replication_complete and includes interventions.jsonl, positive_controls.jsonl and summary.csv. A gate_failed run has a valid behavioral result; inspect gate.json. An error run has a traceback in progress.log. The program currently restarts from validation after an error.

## Other runs

For the original head-selection pilot, use the same verified environment and run the following from the repository root. This older entry point requests the model via main; offline pilot runs require the matching cached model refs/main. On a fresh cache, use the replication entry point above for the pinned experiment.

~~~bash
cd /root/head-jlens-tracing
unset PYTHONPATH
export HF_HOME=/workspace/.cache/huggingface CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_CACHE="$HF_HOME/hub"
run_dir="/workspace/results/qwen-pilot-$(date -u +%Y%m%dT%H%M%SZ)"
.venv/bin/python -m head_jlens_tracing.experiments.pipeline run --model qwen3.5-4b --run-dir "$run_dir"
~~~

Add --smoke for a short behavioral check using one family per split. Reference-kernel warnings can increase runtime; they did not prevent the earlier Qwen run from completing. Generated data are created automatically. For a separate generator check use /root/head-jlens-tracing/.venv/bin/python scripts/datasets/generate_boxes.py from the repository root.
