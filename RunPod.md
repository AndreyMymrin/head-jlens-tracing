# Running the three-hop series on Runpod

For a fresh pod, follow sections 1–3, then launch three_hop using section 4. Section 5 covers monitoring and archiving. Sections 7–8 describe sequential and resident GPU sessions; the sequential example uses earlier two-hop stages. For the three-hop series, use the resident worker or standalone command in section 4.

Use one L40S (48 GB), a CUDA 12.8-compatible NVIDIA driver, Python 3.11 with venv, Git and curl. Run the Bash blocks in order. Keep the checkout and virtual environment under /root and cache and results on persistent /workspace storage. A replacement pod may lose /root. Mount the same persistent volume to reuse verified downloads.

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

## 4. Launch with the resident worker

From a second terminal, while the worker is idle, update the exact checkout it uses:

    git -C /root/head-jlens-tracing pull --ff-only origin main

If you already see qwen>, enter the stage name:

    three_hop

To start a new resident worker in Bash:

    cd /root/head-jlens-tracing
    unset PYTHONPATH
    export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
    export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
    .venv/bin/python -m head_jlens_tracing.experiments.resident

Enter three_hop at its prompt. Use tmux if disconnecting. For one standalone run after setting the same environment:

    run_dir="/workspace/results/three-hop-$(date -u +%Y%m%dT%H%M%SZ)"
    .venv/bin/python -m head_jlens_tracing.experiments.three_hop --run-dir "$run_dir"

## 5. Watch and archive

Set run_dir to the directory printed by resident in a separate terminal:

    tail -F "$run_dir/progress.log"

After completion:

    cat "$run_dir/status.json" "$run_dir/gate.json"
    py=/root/head-jlens-tracing/.venv/bin/python
    "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
    "$py" -m zipfile -t "${run_dir}-results.zip"

## 6. Experimental design

The stage generates 12 validation, 60 development and 32 test families with disjoint IDs. Facts give all three mappings in shuffled order. The question asks only for the final color. A shared validation set yields 24 ownership-swap pairs and 24 rule-swap pairs with distinct colors. Each check requires at least 20 fully correct pairs. A failed gate saves raw answers and stops before lens loading.

Development selects A at the queried name across all attention layers with room for two later attention layers. The fitted locker centroids define a direction; amplitude is the mean distance between distinct centroids. For each family, both rule contexts get exactly the same signed perturbation. B is selected by the rule-oriented item-margin change at the subject or answer boundary, with at least one later attention layer. Selection also records the unrestricted best receiver and a reachable downstream item readout C. The independent linear readout uses item centroids from clean development B activations. All sites and parameters are frozen before test. C is a readout of propagation; changes at B alone do not identify where the item lookup was computed.

Test uses answer-preserving and answer-changing assignments, both rule orientations, an equal-norm random sender direction, clean B restoration and same-layer control-head restoration. Inspect both raw rule orientations in test.jsonl: the primary hypothesis predicts opposite signs in the fixed item contrast. summary.json averages the signed effect across rule orientations and bootstraps whole families. A positive oriented mean alone can arise from an effect in only one orientation. For mediation compare the free-minus-restored change at C with the matched-head control. The color margin is behaviorally interpretable primarily on distinct-color trials; same-color trials track the same diagnostic color contrast although the correct answer stays fixed. test.jsonl includes clean generated answers; patched output is measured by color margin. Successful status is three_hop_complete.

## 7. Run several experiments with one GPU model load

After the environment and cache preflight, start one process for the desired stages in order:

~~~bash
cd /root/head-jlens-tracing
unset PYTHONPATH
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
py="$PWD/.venv/bin/python"
"$py" -c 'from scipy.stats import spearmanr' || "$py" -m pip install scipy
batch="/workspace/results/qwen-sequence-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$batch"
"$py" -m head_jlens_tracing.experiments.sequence --run-dir "$batch" mechanism value_positions
~~~

Available stages are replication, mechanism and value_positions. Weights and tokenizer stay resident by default. Each stage still verifies its behavioral gate and loads its own lens. A failed gate or exception stops the sequence. Add --release-between to unload weights between stages for memory diagnostics. Process exit releases the model after the last stage. A separate shell invocation starts a new process and loads weights again.

Follow progress.log in the current numbered stage directory. To archive a stage, pass that directory to the usual archive command, for example:

    "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$batch/02-value_positions"

## 8. Keep Qwen on the GPU while designing the next experiment

Use the same running pod and checkout throughout. Billing continues while it waits. After setup and cache verification, open a persistent terminal:

    tmux new -s qwen

Inside tmux:

    cd /root/head-jlens-tracing
    unset PYTHONPATH
    export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
    export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
    .venv/bin/python -m head_jlens_tracing.experiments.resident

At the qwen> prompt enter a stage such as value_positions. The first stage loads Qwen. After it returns to the prompt, leave the process running. Copy the printed run directory for monitoring and archiving using section 5. Detach with Ctrl+B then D. After publishing new experiment code, update from a second shell while the worker is idle:

    git -C /root/head-jlens-tracing pull --ff-only origin main
    tmux attach -t qwen

Enter the new experiment module name. Each stage must accept main(argv, session_factory=...) and use the factory for the shared checkpoint. The worker imports project modules afresh; the resident model, tokenizer and original session methods stay live. Restart the worker for runtime, dependency, loader or model implementation changes. Use release to unload the model, or quit to exit. Stopping the pod loses GPU memory.


## 9. Compare Qwen3-8B and Qwen3.5-9B on the original three-hop gate

Run this stage in a separate terminal. In an existing resident worker, enter release first to free the 4B model. Install the environment using section 1. This behavioral stage needs no fitted lens. It evaluates exactly the original 12 validation families, 48 prompts and two sets of 24 pairs. The prompt, parser, greedy decoding and eight-token generation limit match the 4B run. Both Qwen templates receive enable_thinking=False.

### Download and verify

The first prepare invocation resolves current Hub revisions and saves them in the manifest. Later invocations reuse those exact revisions and repair only invalid files. It checks upstream SHA-256 for large files and Git blob hashes for metadata, then verifies JSON, tokenizer, chat template and shard inventory. It leaves the model on disk. Keep the manifest on /workspace along with the cache.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH HF_HUB_OFFLINE
  export HF_HOME=/workspace/.cache/huggingface
  export HF_HUB_CACHE="$HF_HOME/hub"
  .venv/bin/python -m head_jlens_tracing.experiments.compare_three_hop prepare     --manifest /workspace/results/three-hop-models.json
)
~~~

### Run the comparison offline

Each model runs in a separate child process, releasing GPU allocations before the next loads. A failed gate is a valid result and the second model still runs. A technical error is recorded as comparison_incomplete and the other model is still attempted. Use a new run directory on retry.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/three-hop-comparison-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-three-hop-comparison.txt
  .venv/bin/python -m head_jlens_tracing.experiments.compare_three_hop run     --manifest /workspace/results/three-hop-models.json --run-dir "$run_dir"
)
~~~

Follow the active model from a second shell (replace qwen3-8b with qwen3.5-9b for the second model):

~~~bash
run_dir=$(cat /workspace/results/latest-three-hop-comparison.txt)
tail -F "$run_dir/qwen3-8b-console.log"
~~~

The parent saves comparison.json and comparison.csv. Model subdirectories contain checkpoint metadata, exact prompts and rendered templates, raw generations, gate.json and summary.json. Report both paired accuracies and individual accuracy. Each gate requires 20/24 fully correct pairs. The existing 4B baseline is 16/24 ownership pairs, 17/24 rule pairs and 39/48 individual answers. This comparison selects a model; confirm the selected model on additional reserved families before fitting its lens.

Archive after completion, including an incomplete comparison for diagnosis:

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  run_dir=$(cat /workspace/results/latest-three-hop-comparison.txt)
  cat "$run_dir/comparison.json"
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~


## 10. Independent larger behavioral confirmation: Qwen3-8B and Qwen3.5-9B

Use this after the pilot comparison. Keep the section 9 model manifest to preserve checkpoint revisions. No head J-lens is loaded. Release any resident model first (`release` at its prompt), then run from a shell, not from the resident prompt. The comparison loads each model once and releases it before loading the next.

The original task admits 144 canonical assignment families. The existing validation/development/test splits reserve 104; this suite uses all 40 remaining families, excluding every reserved family. Each gets eight deterministic new color/order variants (seed 20261211): 320 scenes, 1,280 generated answers per model, and 640 ownership plus 640 rule pairs. Both models receive identical scenes. The question, facts, parser, greedy eight-token generation and disabled thinking are unchanged. Each paired endpoint must reach at least 512/640 (80%); both answers in each pair must be correct. This gate still uses point accuracy, not a confidence-bound threshold.

Variants of the same assignment are dependent. `uncertainty.json` reports 95% percentile bootstrap intervals resampling the 40 whole assignment clusters, including all their variants and paired answers. It does not claim 320 independent assignments or generalization to new vocabulary. Do not select a favorable seed after seeing results. The mechanistic development/test assignments remain untouched.

### Update and verify cached checkpoints

Use sections 1–3 for a fresh environment. If the manifest is missing, recover `manifest.json` from the pilot comparison archive as `/workspace/results/three-hop-models.json`; do not silently resolve newer checkpoints for this confirmation.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH HF_HUB_OFFLINE
  export HF_HOME=/workspace/.cache/huggingface
  export HF_HUB_CACHE="$HF_HOME/hub"
  test -s /workspace/results/three-hop-models.json
  .venv/bin/python -m head_jlens_tracing.experiments.compare_three_hop prepare \
    --manifest /workspace/results/three-hop-models.json
)
~~~

### Run both models

Run inside tmux if the terminal may disconnect. Use a new directory on retry; partial raw generations are retained for diagnosis but not resumed.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/three-hop-independent-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-three-hop-independent.txt
  .venv/bin/python -m head_jlens_tracing.experiments.compare_three_hop run \
    --manifest /workspace/results/three-hop-models.json \
    --run-dir "$run_dir" --suite independent --seed 20261211 --variants 8
)
~~~

### Monitor from a separate terminal

The model console records download verification/loading and then numbered progress through 320 scenes. Each model also writes `progress.log` and appends every generated answer to `generations.jsonl` immediately. Switch the model name below when the second model starts.

~~~bash
run_dir=$(cat /workspace/results/latest-three-hop-independent.txt)
tail -F "$run_dir/qwen3-8b-console.log"
# After the first model finishes:
# tail -F "$run_dir/qwen3.5-9b-console.log"
~~~

### Collect and archive

The root contains `protocol.json`, the pinned manifest, comparison JSON/CSV and final status. Each model directory contains the full families, dataset digest, exact rendered prompts, checkpoint metadata, raw answers, gate, summary and cluster uncertainty. A failed behavioral gate is a completed result; a technical error makes the comparison incomplete and returns a nonzero exit code.

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  run_dir=$(cat /workspace/results/latest-three-hop-independent.txt)
  cat "$run_dir/status.json" "$run_dir/comparison.json"
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~


## 11. Fit and audit head J-lens for Qwen3.5-9B

This stage estimates a new lens; it does not fine-tune the language model. It reuses the vendored [Merlo estimator](https://github.com/filippo-merlo/head_level_jlens) at the input of `o_proj`, after Qwen's attention output gate. The pinned 9B checkpoint has eight full-attention layers (3, 7, ..., 31), each with 16 heads of width 256. Each fitted matrix is 4096 x 4096; each head uses its corresponding 256 columns. DeltaNet blocks are traversed by gradients but do not get ordinary attention-head lenses.

Fitting is much more expensive than behavioral inference. Start with the smoke run below. Default `--dim-batch 4` limits replicated backward graph memory, but fit feasibility/throughput on A40 has not been measured. A100/H100 80 GB offers more memory headroom. There is no automatic quantization or CPU offload. On CUDA OOM, resume with `--dim-batch 2` or `1`; on a larger card, a larger batch can reduce loop overhead. This changes execution batching, not the estimator. Do not infer completion time from inference speed; `convergence.csv` records seconds per prompt and the log reports backward-batch progress.

### Update environment and freeze the corpus

First release/quit any resident model. Use sections 1–3 for a new pod and retain `/workspace/results/three-hop-models.json` from the behavioral comparison. This stage requires the exact 9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` and rejects another checkpoint. Do not update the Python environment midway through a resumable fit.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH HF_HUB_OFFLINE
  export HF_HOME=/workspace/.cache/huggingface
  export HF_HUB_CACHE="$HF_HOME/hub"
  py="$PWD/.venv/bin/python"
  "$py" -m pip install -e '.[lens-fit]'
  "$py" -c 'import torch, jlens, pyarrow; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported()'
  "$py" -m pip check
  test -s /workspace/results/three-hop-models.json
  "$py" -m head_jlens_tracing.jlens.fit_9b prepare \
    --corpus /workspace/data/qwen9b-jlens-corpus.json
)
~~~

Preparation downloads the Wikitext parquet with curl, checks the upstream hash, deduplicates texts and freezes its dataset revision and exact draw. An existing corpus JSON is reused. Training uses the first 1,000 texts; validation and numerical preflight use separate texts. Disjointness is checked again after tokenization/truncation. This is a new deduplicated corpus draw, not a byte-identical reproduction of the published 4B fit. The JSON, model manifest and token IDs are copied into every run for provenance. If checkpoint cache files need repair, use section 9's `prepare` command before going offline; the fitting command verifies the pinned 9B files before loading.

### Smoke run: two training texts

Use tmux for long runs. Enter these commands in the shell, not at `qwen>`. The fitting process loads the model once and keeps it through preflight, fitting and validation.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/qwen9b-jlens-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-qwen9b-jlens-smoke.txt
  .venv/bin/python -u -m head_jlens_tracing.jlens.fit_9b run \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --run-dir "$run_dir" --train-prompts 2 --validation-prompts 1 --dim-batch 4
)
~~~

The smoke artifact is explicitly marked `smoke_only: true`. It checks actual backward compatibility and serialization on the installed runtime, but it is not a production lens. Inspect `preflight.json`, `status.json`, `convergence.csv`, `fit_resources.json` (peak GPU memory and fit-loop time) and validation outputs before committing to the full budget. The fitted matrix remains position-pooled, not a learned head-to-head map.

### Full fit: 1,000 training texts

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/qwen9b-jlens-fit-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-qwen9b-jlens-fit.txt
  .venv/bin/python -u -m head_jlens_tracing.jlens.fit_9b run \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --run-dir "$run_dir" --train-prompts 1000 --validation-prompts 4 --dim-batch 4
)
~~~

The model is frozen, in evaluation mode, BF16, eager attention, no KV cache and no explicit thinking. Raw corpus fitting uses no chat template or forced extra BOS; task validation uses the existing chat template with `enable_thinking=False`. Source/target estimator positions are 16 through the penultimate token of 128-token inputs. The fit averages Jacobians in FP32, with a fixed budget rather than an early-stopping convergence claim. `head_jlens.pt` is saved in FP32 in the standard JacobianLens format (about 512 MiB), with a SHA-256/checkpoint sidecar. A separate accumulator checkpoint is similar in size and is saved atomically after every completed prompt. Keep several GB of free persistent storage including archive space.

### Monitor and resume

From a second terminal:

~~~bash
run_dir=$(cat /workspace/results/latest-qwen9b-jlens-fit.txt)
tail -F "$run_dir/progress.log"
# In another terminal:
# watch -n 10 "cat '$run_dir/status.json'; tail -n 3 '$run_dir/convergence.csv'; nvidia-smi"
~~~

For smoke monitoring, read `latest-qwen9b-jlens-smoke.txt` instead. `progress.log` reports verification, preflight, backward batches within each prompt, completed prompts and each validation layer. `status.json` identifies the stage; it is not a live process heartbeat. A forcibly killed process can leave its last stage status. Completed validation items are saved atomically and reused on resume. The CSV may contain a replayed row if interruption occurred between logging and checkpointing; `fit.ckpt.pt` is authoritative for accumulated counts.

Resume the same run with exactly the same prompt budgets, corpus and runtime. Only `--dim-batch` may change; a source/protocol/runtime identity mismatch is rejected. Do not run two workers against the same directory.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir=$(cat /workspace/results/latest-qwen9b-jlens-fit.txt)
  .venv/bin/python -u -m head_jlens_tracing.jlens.fit_9b run \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --run-dir "$run_dir" --train-prompts 1000 --validation-prompts 4 \
    --dim-batch 2 --resume
)
~~~

### What validation establishes

- Structural preflight checks model geometry, head-write additivity and the local chain rule `grad_z = grad_xmid @ W_O` at every full-attention layer. Structural failure stops fitting. Thresholds are numerical tolerances, not scientific quality thresholds.
- Held-out validation uses four Wikitext texts and four original mechanistic **development** scenes, never mechanistic test scenes. Each prompt audits four heads per layer, rotating so all 16 heads are covered across four prompts. These development scenes are now used for lens diagnostics and must not be described as untouched final evaluation data.
- Each audit perturbs a head in a deterministic random direction at two positions. At the middle position the target is the sum of valid final residual positions, matching the estimator's target pooling. At the answer boundary the target is the last final residual only: this separately measures extrapolation to a position excluded from fitting. Do not combine these modes as one accuracy measure.
- Central differences at relative perturbation scales 0.1 and 0.2 are compared with `J_head @ v`, direct `W_O_head @ v` and a deliberately wrong-head lens. Raw metrics include cosine, relative error, response norm, step-size stability and a projected finite-difference comparison against exact local autograd. BF16 cancellation/nonlinearity can limit this audit; unstable differences must not be interpreted as accurate derivatives.
- `validation.json` and `validation_summary.json/.csv` preserve domain/layer/position distinctions. This validates transport, not vocabulary calibration or successful concept transfer. Four prompts per domain give limited directional coverage. No universal quality threshold is invented: completion status is `fit_and_audit_complete`, with `quality_approved: false` until results are reviewed. A lens can pass structural checks and still be poor at early layers or task positions.

### Save all artifacts and download one ZIP

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  run_dir=$(cat /workspace/results/latest-qwen9b-jlens-fit.txt)
  cat "$run_dir/status.json"
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~

Use the smoke pointer to archive the smoke run. Keep both `head_jlens.pt` and `head_jlens.json` together. Future local consumers can call `head_jlens_tracing.jlens.fit_9b.load_artifact(path)` to verify checkpoint, dimensions, prompt count and checksum; no HF upload is required. This stage does not silently replace the existing 4B mechanistic pipeline or select 9B circuit heads. Review this fit's diagnostics before connecting its artifact to the next mechanistic experiment.


## 12. All-layer structural validation and concept VJP comparison

Use section 1 for the environment and only the **Update environment and freeze the corpus** block in section 11. Reuse the behavioral manifest and verified 9B cache from section 9. Skip the section 11 smoke and production fits for this experiment. Release any resident model. The two stages below are standalone shell commands. Each loads the pinned model once. The comparison also runs structural validation so it can run on its own.

### Experiment 1. Structural checks only

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/structural-9b-$(date -u +%Y%m%dT%H%M%SZ)"
  echo "$run_dir" | tee /workspace/results/latest-universal.txt
  .venv/bin/python -u -m head_jlens_tracing.jlens.universal structural \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json --run-dir "$run_dir"
)
~~~

Expect structural_complete and two structural_*.json files. Each covers 8 attention and 24 DeltaNet projections, 896 head slices and 32 dense MLPs. Checks compare reconstructed writes, residual additions and both local chain rules against actual activations and gradients. Numerical relative error limits are 1e-4 for FP32 head recomposition and 0.03 for mixed precision checks. These tolerances are engineering choices. The MLP check sums neuron writes in chunks. No recurrent state attribution is implied.

### Experiment 2. Compare independent projected and full estimates

Run in tmux. Allow at least 12 GiB free disk for the run and full archive, plus adequate host RAM for the 3.94 GiB CPU accumulator and checkpoint loading. GPU capacity and runtime have not been measured on 9B. Start with two prompts. Lower --dim-batch to 2 or 1 on OOM and use a new directory. This pilot has no mid-fit resume. Completed stages save independently.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/vjp-9b-$(date -u +%Y%m%dT%H%M%SZ)"
  echo "$run_dir" | tee /workspace/results/latest-universal.txt
  .venv/bin/python -u -m head_jlens_tracing.jlens.universal compare \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json --run-dir "$run_dir" \
    --prompts 2 --dim-batch 4
)
~~~

### Monitor either stage from another terminal

~~~bash
run_dir=$(cat /workspace/results/latest-universal.txt)
cat "$run_dir/status.json"
tail -F "$run_dir/progress.log"
~~~

The pointer tracks the most recently started stage. Save the printed directory if running both. The log shows completed direction batches within each prompt. The comparison uses the same token IDs, positions 16 through the penultimate token, equal prompt weights and FP32 accumulation. Each key ("A", layer) is the post-mixer residual and ("B", layer) the block output. B31 is the implicit identity. Full matrices have output rows and input columns. Projected rows equal U @ J in exact arithmetic, where U contains 16 space-prefixed unembedding rows multiplied by final RMSNorm gains. Direct BF16 VJPs can differ from FP32 postmultiplication. Inspect errors.json per anchor and concept before deciding on practical equivalence.

The comparison writes directions.pt, projected.pt, full.pt and separate resource JSONs. Timing includes graph creation, backward and CPU accumulation, excluding model load and serialization. Peak reserved memory can include cached allocations. These are single-run measurements, projected first. Rankings compare signed within-category contrasts at the answer boundary of two development families under both rule orientations. The projected and normalized rankings are each compared with the full linear reference. Normalization uses the full transported vector. The normalized ranking cannot be recovered exactly from the 16 projections alone. See rankings.json for per-layer orders and summary.json for descriptive top-1 agreement. This pilot does not test causal circuit recovery or lens convergence.

### Export metrics and logs, or save the complete run

Run after each stage. The first command makes a small diagnostics archive for analysis, including failure logs. Tensor files stay on persistent storage.

~~~bash
run_dir=$(cat /workspace/results/latest-universal.txt)
/root/head-jlens-tracing/.venv/bin/python - "$run_dir" <<'PY'
from pathlib import Path
import sys, zipfile
root = Path(sys.argv[1])
archive = str(root) + "-diagnostics.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for path in root.iterdir():
        if path.suffix in {".json", ".log"}:
            z.write(path, path.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(archive)
PY
~~~

For a full backup including matrices use the following command after completion.

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  run_dir=$(cat /workspace/results/latest-universal.txt)
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~


## 13. Experiment 3 - projected VJP convergence

Use the section 12 environment, verified model cache, behavioral manifest and frozen corpus. Release the resident model first. Use a shell inside tmux. The new stages each load the model once and repeat structural checks. Experiment 3 does not require the full matrices.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH
  .venv/bin/python -c 'from scipy.stats import spearmanr' || .venv/bin/python -m pip install scipy
  .venv/bin/python -m pytest -q tests/jlens
  test -s /workspace/data/qwen9b-jlens-corpus.json
  test -s /workspace/results/three-hop-models.json
)
~~~

Run this block for a fresh fit. To resume, change resume=0 to resume=1 and rerun the block after the old process has stopped.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  resume=0
  pointer=/workspace/results/latest-convergence.txt
  extra=()
  if (( resume )); then
    run_dir=$(cat "$pointer")
    extra=(--resume)
  else
    run_dir="/workspace/results/convergence-9b-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir" | tee "$pointer"
  fi
  .venv/bin/python -u -m head_jlens_tracing.jlens.universal convergence \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --run-dir "$run_dir" --dim-batch 4 "${extra[@]}"
)
~~~

Expect convergence_complete. Nested means are saved at 2, 4, 8, 16, 32, 64, 128, 256, 512 and 1000 prompts. running.pt checkpoints alternating odd/even sums every ten texts and at each budget. The two disjoint 500-text halves provide a stability check independent of nested overlap. Each stability_N.json reports anchor changes, per-direction cosines, raw scores and top-1, top-5 overlap and Spearman versus the final and preceding fits. Inspect split_half.json too. Scores average owner-swap changes oriented toward the donor locker or item over both rules on development families [2:10], at subject and answer boundary. Groups include all heads, each mixer type separately and 32 MLP block writes. B31 is identity. No convergence threshold is assumed.

## 14. Experiment 4 - causal readout benchmark

Use the original section 12 comparison directory on persistent storage, including full.pt, directions.pt, concepts.json, protocol.json and status.json. The small diagnostics ZIP lacks the tensors. Restore the complete backup or rerun section 12 compare with two prompts if needed. The command finds the newest matching full run. Set full_run manually if another run should be used. The program checks corpus, token prefixes, revision, directions and projected checksum. Keep the same inputs and options on resume.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  resume=0
  pointer=/workspace/results/latest-causal.txt
  vjp_run=$(cat /workspace/results/latest-convergence.txt)
  full_run=$(find /workspace/results -maxdepth 2 -path '*/vjp-9b-*/full.pt' -printf '%h\n' | sort | tail -1)
  echo "Full reference $full_run"
  test -s "$full_run/full.pt"
  test -s "$vjp_run/n1000.pt"
  extra=()
  if (( resume )); then
    run_dir=$(cat "$pointer")
    extra=(--resume)
  else
    run_dir="/workspace/results/causal-9b-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir" | tee "$pointer"
  fi
  .venv/bin/python -u -m head_jlens_tracing.jlens.universal causal \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --full-run "$full_run" --vjp-run "$vjp_run" --run-dir "$run_dir" \
    --families 12 --top-k 3 "${extra[@]}"
)
~~~

The benchmark ranks locker senders on development [2:10] by mean donor-minus-clean contrast. Compare linear2 and normalized2 on the same full matrices to isolate RMSNorm. vjp1000 changes fit budget too. Direct uses linear unembedding with fixed gains. Norm uses the head activation difference norm. Random is one seeded ranking. Each method selects three distinct heads across subject and boundary, limited to layers 0 through 27 to leave a common downstream B28 probe. Shared sites are executed once. Read selection.json before interpreting results.

On development [10:22] each patch replaces one head at one site with its opposite-owner activation under the same rule. Both owners and rules are evaluated. The primary metric is the change in first-token donor versus clean color log-mass. Positive values favor the donor. The switch indicator requires a correct clean generation followed by the donor color. All-case rates include clean failures as zero. The correct_pairs subset requires both clean answers. Secondary locker and item shifts use the 1000-text projected B28 readout at both positions and can favor that readout. A boundary patch cannot affect an earlier subject. No mechanistic test families are used. This is a sender benchmark, not evidence of compensation.

Expect causal_complete. items/ contains raw answers, margins and probe scores per family/rule, saved atomically for resume. summary.json reports individual ranks. by_method.json averages separate single-head interventions within families and then across families. These are not joint patches. Use paired family means for analysis.

### Monitor and archive either experiment

Choose stage=convergence or stage=causal in each shell. Use Ctrl+C to stop tail. Resume rechecks the protocol and repeats setup and ranking. Do not edit the checkout or change the environment during a run.

~~~bash
stage=convergence
run_dir=$(cat "/workspace/results/latest-$stage.txt")
cat "$run_dir/status.json"
tail -F "$run_dir/progress.log"
~~~

The full archive includes all new outputs of the selected stage. Keep the source section 12 matrices separately.

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  stage=convergence
  run_dir=$(cat "/workspace/results/latest-$stage.txt")
  cat "$run_dir/status.json"
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~


## 15. Expanded three-hop dataset and Qwen3.5-9B qualification

Run this before any expanded head search. The earlier 16-direction lens lacks E, F, pen and cup. This stage verifies tokenization and generated answers only. It does not fit directions, search heads or touch the old splits. After a pass, fit the extra directions before using expanded contrasts.

Each scene still has four people, four lockers, four objects and four colors, with 12 shuffled facts and the original question. Draw four lockers from A-F and four objects from key, coin, book, ring, pen, cup. Every assignment includes a new locker or object. Canonicalization removes both swap symmetries before sampling without replacement. Seed 20261214 fixes 225 validation, 450 selection, 225 evaluation and 225 test families. Each split covers 225 focal locker-pair/item-pair strata. Selection has two assignments per stratum. Split independence is at the full assignment level. Focal pairs recur across splits. Cluster selection uncertainty by stratum as a sensitivity check. The four variants per family are paired observations.

Use the existing environment, cache and manifest from section 9. Release the resident model first. Validation generates the complete dataset automatically. On interruption set resume=1 and rerun the same block. Only completed family files are reused.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  py="$PWD/.venv/bin/python"
  pointer=/workspace/results/latest-expanded-gate.txt
  resume=0
  extra=()
  if (( resume )); then
    run_dir=$(cat "$pointer")
    extra=(--resume)
  else
    run_dir="/workspace/results/expanded-gate-9b-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir" | tee "$pointer"
  fi
  "$py" -m head_jlens_tracing.experiments.expanded validate \
    --manifest /workspace/results/three-hop-models.json \
    --run-dir "$run_dir" "${extra[@]}"
  "$py" -m head_jlens_tracing.experiments.expanded check --run-dir "$run_dir"
)
~~~

From another terminal monitor the 225 families.

~~~bash
run_dir=$(cat /workspace/results/latest-expanded-gate.txt)
tail -F "$run_dir/progress.log"
~~~

The gate requires at least 360/450 fully correct ownership pairs AND 360/450 rule pairs from 900 greedy generations with thinking disabled. Unparseable answers count as failures. A behavioral failure exits 2 with gate_failed. Do not select heads on a failed run. Future expanded experiments should load their split via expanded.approved_split(run_dir, "selection"), which checks the frozen dataset, checkpoint, status and raw scores. Old experiments still reproduce the original dataset.

Archive either outcome with this dedicated block.

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  run_dir=$(cat /workspace/results/latest-expanded-gate.txt)
  py=/root/head-jlens-tracing/.venv/bin/python
  cat "$run_dir/status.json"
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~

For a CPU-only preview, use a separate new directory with
`python -m head_jlens_tracing.experiments.expanded generate --run-dir results/expanded-preview`.


## 16. Frozen vocabulary and positional Jacobian pilot

Use the section 15 environment, original 1000-text corpus, successful expanded gate directory and cached pinned 9B model. Release any resident model. The two independent stages below do not change the earlier fits. Start with omega. Set stage=vocab256 for the longer standard fit on 128 texts. Run in tmux. Each invocation needs a fresh output directory and has no mid-stage resume.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  git pull --ff-only origin main
  unset PYTHONPATH
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  stage=omega
  gate=$(cat /workspace/results/latest-expanded-gate.txt)
  run_dir="/workspace/results/$stage-9b-$(date -u +%Y%m%dT%H%M%SZ)"
  echo "$run_dir" | tee "/workspace/results/latest-$stage.txt"
  .venv/bin/python -u -m head_jlens_tracing.jlens.universal "$stage" \
    --manifest /workspace/results/three-hop-models.json \
    --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --gate-run "$gate" --run-dir "$run_dir" --dim-batch 4
)
~~~

Monitor from another terminal. Use the same stage name as above.

~~~bash
stage=omega
run_dir=$(cat "/workspace/results/latest-$stage.txt")
tail -F "$run_dir/progress.log"
~~~

Archive after completion. Change stage for the second run.

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  stage=omega
  run_dir=$(cat "/workspace/results/latest-$stage.txt")
  cat "$run_dir/status.json"
  py=/root/head-jlens-tracing/.venv/bin/python
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~

Both stages verify the gate and token IDs, then save vocabulary.json with unembedding norms and directions.pt. The frozen manifest has the original 16 rows followed by E, F, pen, cup, 60 hand-selected associations (including symbolic/name associations), 60 same-category controls, 56 background words and 60 approximately frequency-matched words. Use group and reference fields. Counts are space-prefixed token counts in the 1000 encoded fit texts. Zero counts for Alice, Carol and pen give weak frequency controls. Background words are a fixed comparison pool without a guarantee of semantic independence. Adding rows leaves existing linear contrasts unchanged. Vocabulary ranks only cover this panel.

The omega stage uses just A, coin, blue and pen on two texts truncated to 49 tokens. Positions 16 through 47 give 32 valid sites. A coordinate sweep provides the reference for each of 63 anchors. Compare iid signs and randomized Hadamard rows at budgets 1, 4, 8, 16 and 32. Each lag bin uses the same divisor 32. The bins cover 0, 1-4, 5-16 and 17+ (up to 31 here). Sum the last three for future-only. The pooled check compares the exact bin sum with one standard VJP. Inspect omega_summary.json and omega.json, including absolute errors and small reference norms. omega.pt retains the reference and estimated bins keyed by prompt, direction index, anchor, method and optional budget. Full orthogonal coverage is a precision check with the same probe count as the exact sweep. These masks make no assumption about functional roles. The stage does not fit answer-conditioned lenses.

The vocab256 stage writes projected256.pt containing standard pooled matrices [256,4096] keyed by A/B and layer, with implicit identity transport at B31. Use the matching directions for B31. The 128-text fit is exploratory. Hold selection, evaluation and test scenes out of both fits.

For the reproducible float64 CPU check without a GPU or downloads use a new directory and run
`python -m head_jlens_tracing.jlens.omega --run-dir results/omega-cpu-check`.

## 17. Full semantic selection and improved Omega audit

After section 16, retain the successful gate and vocab256 runs and their latest pointers. Run on one idle GPU.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s semantic9 "bash scripts/runpod/semantic.sh > /workspace/results/semantic9.log 2>&1"
tail -f /workspace/results/semantic9.log
~~~

Ctrl+C stops tail only. To repeat one stage use bash scripts/runpod/semantic.sh semantic or replace semantic with omega64. A failure stops the queue. Each stage creates a fresh directory, progress.log, status.json and a sibling -results.zip containing diagnostics and, for semantic, families.pt. Keep raw tensors on disk.

~~~bash
for stage in semantic omega64; do
  dir=$(cat "/workspace/results/latest-$stage.txt") || continue
  cat "$dir/status.json"
  ls -lh "$dir-results.zip"
done
~~~

Semantic uses the pooled 128-text fit on selection only. delta files store owner 1 minus owner 0 in axes family (offset in filename), rule, position, component, token. families.pt averages the two rules within family. Contrast is the new minus old concept in the delta. Rank averages descending new and ascending old midranks among all 256 tokens. Frequency and neighbor scores apply the same contrast to matched triples. Specificity subtracts the frequency contrast. Category absolute magnitude is descriptive. Summary SE uses families as units, without selection correction. These scores do not establish causal mediation.

Omega64 uses three 81-token prefixes, four directions and three randomized orthogonal seeds per prefix. Budget zero compares pooled minus exact diagonal with coordinate future. Other budgets estimate diagonal with 4/8/16 nested probes. Errors exclude zero norms from relative metrics. Overlap compares the largest nonzero anchor norms (floor of 10 percent), repeated per anchor within a comparison. This audit concerns anchor geometry, not head rankings. audit.pt contains pooled and paired same/future vectors.

## 18. Omega decomposition, causal tracing and specialization

Use one idle A40, section 16 gate and vocab256 pointers, original corpus and pinned cached model. Start once. All stages share one model. Rerunning creates a new directory and starts from scratch. Keep the Pod running through archive verification.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s circuits9 'bash scripts/runpod/circuits.sh > /workspace/results/circuits9.log 2>&1'
~~~

Watch in any terminal. Ctrl+C only stops tail.

~~~bash
tail -f /workspace/results/circuits9.log
~~~

~~~bash
dir=$(cat /workspace/results/latest-circuits.txt)
cat "$dir/status.json"
tail -5 "$dir/progress.log"
for stage in trace specialization; do
  echo "$stage / 225 families"
  find "$dir/$stage" -name '[0-9]*.json' 2>/dev/null | wc -l
done
ls -lh "$dir-results.zip"
~~~

Wait for Archive ready in circuits9.log. The automatic ZIP includes rank.pt, both intervention directories, JSON and logs. Preserve omega_16.pt separately for reuse. If packaging alone fails after circuits_complete, run from the project directory with dir set above.

~~~bash
.venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"/*.json "$dir"/*.log "$dir"/commit.txt "$dir"/rank.pt "$dir"/trace "$dir"/specialization
.venv/bin/python -m zipfile -t "$dir-results.zip"
~~~

1. omega_fit uses 16 WikiText prefixes, 64 sites, 16 orthogonal probes, all 32 post-mixer anchors and 16 locker/item/color directions. The first two texts also have coordinate references. omega_rank compares all 896 heads on 450 selection families. rank.pt axes are family, method, field, subject/last, head. Rankings use signed ownership contrasts without frequency correction. Exact comparisons use matched two-text fits only.
2. trace uses 225 evaluation families, both rules and both swap directions. The first 24 also have same-answer controls. Patch L23H0 or L27H11 at subject or last. Use full donor, projection onto the pooled locker contrast in pre-output-projection head coordinates, or equal-length orthogonal noise. Restore clean last-position L27H6/H5/H0 individually and jointly for L23H0, or L29H9 and L31H14 singly and together for L27H11. Monitor both positions. Restoration measures downstream dependence and cannot isolate a direct edge.
3. specialization uses the same evaluation pairs. Compare last-position full swap and zero ablation of L27H6/H5/H0 and L23H7 individually, the L27 trio and all four. Primary comparison is L27H6 on coin versus remaining pairs. Secondary comparisons cover book and key. Cluster by family. Keep test sealed.

Both intervention stages use the frozen 128-text standard readout. Each schedule lists mode, edited sites, position and restored sites. Each batch starts with the clean owner pair, then six plan pairs in schedule order. Ignore trailing padding beyond schedule length. Scores follow design.json site, position and field order using owner 1 minus owner 0 directions. Margin is the first-token log mass difference for color forms in that same orientation. Reverse the sign for owner 1 when measuring donor transfer. Same-answer controls retain the original alternate color as foil. Top is a token ID, not a generated-answer accuracy metric.

## 19. Global downstream response, bypass, intervention sweep and positive control

One GPU and one model load. Use section 1 on a replacement Pod with the original persistent volume. This run used torch 2.11.0+cu128 and transformers 5.27.0. Keep latest-expanded-gate.txt and latest-vocab256.txt pointing to the verified section 16 inputs. Use a fresh tmux session only if no run is active.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s pathways9 'bash scripts/runpod/pathways.sh > /workspace/results/pathways9.log 2>&1'
~~~

Watch from another terminal. Ctrl+C stops tail only.

~~~bash
tail -f /workspace/results/pathways9.log
~~~

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-pathways.txt)
echo "$d"
cat "$d/status.json"
for pair in response:450 bypass:225 comparison:60 positive:60; do
  stage=${pair%:*}
  n=$(find "$d/$stage" -maxdepth 1 -type f \( -name "*.pt" -o -name "*.json" \) 2>/dev/null | wc -l)
  echo "$stage $n / ${pair#*:}"
done
tail -3 "$d/progress.log"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

The pilot runs family 000 of every stage first. Subsequent loops start at 001. Each directory is independent of older runs. No mid-run resume. Wait for Archive ready in pathways9.log. The automatic compact ZIP includes design, vocabulary, per-family scalar outputs, owner/rule-averaged metrics and generated responses. Keep the four subdirectories on the volume for full tensors. To retry packaging alone after pathways_complete:

~~~bash
cd /root/head-jlens-tracing
dir=$(cat /workspace/results/latest-pathways.txt)
.venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"/*.json "$dir"/*.log "$dir"/commit.txt "$dir"/positive "$dir"/*_???.pt
.venv/bin/python -m zipfile -t "$dir-results.zip"
~~~

The four stages reuse the standard pooled 256-direction lens. See design.json for plan order, controls, receiver mask and family identities. Test remains sealed. Treat evaluation as exploratory. Each family contains (rule,owner) in order 00,01,10,11. Positive margin changes favor the donor. Use family-level uncertainty.

1. response uses 450 selection families. Seven senders at subject and last, each compared with a seeded different same-layer head whose donor delta is rescaled to match the sender norm in head space. A zero control delta stays zero. Filter by valid for each sender before ranking. Metrics axes are plan, four prompts, receiver position, site and metric. The last axis contains donor-oriented locker/item/color changes, activation change norm and cosine to donor delta. Vocab stores signed owner-1 minus owner-0 oriented changes averaged over directions and rules (plan, position, site, token). Since the item and color labels reverse, use per-rule metrics for their oriented contrasts. Responses include indirect paths.
2. bypass uses 225 evaluation families. Last-position L23H0, L27H11, L27H6. Compare full edits and clean restoration of every later write, MLPs, attention, DeltaNet or all mixers. The sender layer MLP counts as downstream. Downstream-only uses the full row with the sender mixer delta removed before final norm. parts contains full rows only (sender, prompt, alternating mixer/MLP from L23 to L31, residual coordinate). Compare their sum to delta using roundoff. Margin effects need not add.
3. comparison uses the first 60 evaluation families. Last-position L23H0 and L27H11 locker, L27H6 item. Clean is alpha zero. Six positive strengths through 2 for full, 1D, 2D, normalized source removal and target addition, plane remainder and a plane-orthogonal noise vector matching the 2D norm. Coordinates store clean, donor and realized patched scores. Compare at matched measured strengths where possible.
4. positive uses the same 60 families. An Anthropic-inspired swap with alpha one acts at all prompt positions once per selected layer during prefill. Compare L27 single head, exploratory L27 trio (locker H11/H1/H14 or item H6/H5/H0), post-block L27 and inclusive L25/23/19 through L27. Each has a local norm-matched random direction control. Record greedy generations up to eight tokens, donor hits, clean correctness, first-token margin and residual contrasts after L19-L30. Use clean-correct pairs for conditional swap rates and report unconditional rates too. This is a task-specific control, not an exact replication.

## 20. Matched Jacobian parity and country swaps

Use the section 1 environment, cached 9B checkpoint, original corpus and pinned official package. Run once on an idle GPU. This separate factual benchmark does not open the boxes test split.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
.venv/bin/python -m pip install 'jlens @ git+https://github.com/anthropics/jacobian-lens.git@581d398613e5602a5af361e1c34d3a92ea82ba8e'
tmux new-session -d -s parity9 'bash scripts/runpod/parity.sh > /workspace/results/parity9.log 2>&1'
tail -f /workspace/results/parity9.log
~~~

The official 4096-row fit can run silently for several minutes. Ctrl+C stops tail. Wait for Archive ready.

~~~bash
d=$(cat /workspace/results/latest-parity.txt)
cat "$d/status.json"
wc -l "$d/trials.jsonl"
.venv/bin/python scripts/runpod/report_parity.py "$d"
~~~

The script writes summary.json next to the raw data. It also works on an extracted ZIP. Expect 232 rows per task that passes the gate. Each row has seven target countries. Use clean-correct source and destination prompts only. Do not treat 56 directed pairs as independent observations. Primary condition uses 32 WikiText prompts, unit directions, post-block L10-24 and alpha one. The second template asks for a capital via a different city without naming the country. No target capital is injected.

The official jacobian_for_prompt and local full calculation use the same first 49 tokens and 32 valid sites. The matched projected calculation and recombined same/future estimate use those exact sites too. Pooled32 changes sample count and length and is not a parity control. The official package provides fitting and transport. Our swap implements the paper's pseudoinverse coefficient exchange, with a separate reflection check for unit vectors. Raw vectors, the previous source-only edit, matched random edits, other bands and doubled displacement are exploratory. Use all prefill positions and greedy decoding with thinking off. Do not compare Claude success rates directly.

## 21. Localizing the country intervention

Use the section 20 Pod and original parity-9b-20261215T133227Z directory. The script checks the exact directions.pt hash. On a replacement Pod, restore that file from the original parity ZIP at the same path. Run once on one idle GPU.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s localize9 'bash scripts/runpod/localize.sh > /workspace/results/localize9.log 2>&1'
tail -f /workspace/results/localize9.log
~~~

~~~bash
d=$(cat /workspace/results/latest-localize.txt)
cat "$d/status.json"
wc -l "$d/trials.jsonl"
tail -5 "$d/progress.log"
~~~

Wait for Archive ready. Run this on the completed directory or extracted ZIP.

~~~bash
.venv/bin/python scripts/runpod/report_localize.py "$d"
~~~

Protocol. Recheck all clean generations. Use the one-sided source projection edit with unit directions, strength one, applied at every prompt position during prefill. Reuse pooled32 B directions, refit A on the same tokens, and check B relative error. Compare post-block residuals, mixer writes, MLP writes and independently edited pre-output-projection heads at L10 through L24 singly and together. Also test attention-only and DeltaNet-only mixer writes. The two types of mixer edits are distinct operations. A random residual direction matches the local edit norm on its own trajectory.

Rank heads by the pairwise country contrast of position-averaged clean head writes on implicit prompts. Development includes both directions within each of two groups (France, Italy, Japan, Portugal) and (Germany, Spain, China, Canada). Cross uses 32 directed between-group swaps on the same eight source prompts. These are held-out combinations, not unseen prompts or independent examples. Evaluate global top sets and per-layer fractions against three seeded layer/count-matched draws. Individual tests cover the highest-ranked head of each layer. Norms sum mean per-position residual write changes across edited layers. Random head sets are not norm matched. Generated target hits measure sufficiency under this intervention, not necessity.

### 21.1 Exploratory subset and magnitude checks

After localization use the same inputs. This run reloads the model. The first 15 conditions enumerate every nonempty subset of the four highest-ranked heads. The two repeated top sets are compared with three random head groups and three random orientations per set. For scaled controls the random group's projected change is rescaled at each position to the norm the selected set would write at that layer on the current trajectory. For noise controls randomize direction inside the selected heads before rescaling. Norms are measured after the output projection in float32, before activation rounding. These local controls need not match cumulative norms across different trajectories.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s subsets9 'bash scripts/runpod/subsets.sh > /workspace/results/subsets9.log 2>&1'
tail -f /workspace/results/subsets9.log
~~~

After Archive ready:

~~~bash
d=$(cat /workspace/results/latest-subsets.txt)
.venv/bin/python scripts/runpod/report_localize.py "$d"
~~~

## 22. Frozen country heads, mediation and ablation

Use the verified 9B environment, manifest and corpus from section 21. The CLI accepts the previous panel path for compatibility. This stage refits all directions from the 32 corpus texts and uses frozen head IDs. It runs all conditions in one process.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s factual9 'bash scripts/runpod/factual.sh > /workspace/results/factual9.log 2>&1'
tail -f /workspace/results/factual9.log
~~~

After Archive ready, verify the archive and create a derived summary (also works on an extracted directory).

~~~bash
d=$(cat /workspace/results/latest-factual.txt)
.venv/bin/python -m zipfile -t "$d-results.zip"
.venv/bin/python scripts/runpod/report_factual.py "$d"
sha256sum "$d-results.zip"
~~~

The zip includes the gate, exact masks, prompt text, generated trials and CPU score tensors. The report writes summary.json alongside the raw files. Tensor dimensions are condition, ordered target, semantic axis, position reduction and component. See design.json for ordering. Scores use raw projected target minus source readouts. Capital axes average space-prefixed token unembeddings when necessary. Margins use the first generated token without a leading space. Interpret margins only for the original distinct capital initials.

A, B, C and D are L20H4, L23H8, L23H9 and L24H30. All edits, restorations and zero masks act on every prefill position only. The pruning curves use three nested orders per scope with paired plain and swap masks, and one shared endpoint. Clean prompts repeat across targets. Count distinct sources, not repeated rows. New tasks require at least 80% correct ordered pairs with distinct answers, then use only passing pairs. No country heads are reselected.

## 23. Entity-disjoint factual panels and isolated paths

Use the verified offline 9B environment with the manifest and corpus from section 21. No previous lens files are required.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s expanded9 'bash scripts/runpod/expanded.sh > /workspace/results/expanded9.log 2>&1'
tail -f /workspace/results/expanded9.log
~~~

After Archive ready, verify the zip and generate the derived report. The same report command works locally on the extracted directory.

~~~bash
d=$(cat /workspace/results/latest-expanded.txt)
.venv/bin/python -m zipfile -t "$d-results.zip"
.venv/bin/python scripts/runpod/report_expanded.py "$d"
sha256sum "$d-results.zip"
~~~

The generator in src/head_jlens_tracing/datasets/factual.py makes 156 prompts. It adapts the categories and web example from [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/). These are original prompts, not the authors' benchmark. Each split and task must reach 80% both-correct ordered pairs among distinct answers. Mechanistic trials use both-correct pairs only. Capital tasks sample two eligible targets per source with distinct first tokens from the source. Other panels exhaust eligible pairs. The country heads stay fixed across categories. Readouts average space-prefixed tokens for multi-token concepts. No new family-specific heads are selected.

The city development split selects three positive source-oriented normalized head or MLP responses after each deletion, with median-ranked controls. The pruning pass proposes ten shuffled blocks of 40 outside Top 16 in L10-24. Accept a cumulative mask if both clean accuracy and swap success drop by at most five points and both margins deteriorate by at most two logits relative to intact baselines. This greedy search is order dependent. The city test split evaluates the frozen mask and controls. The random groups match all 16 heads by layer.

Path rows inject A's projected difference into the clean L23 input, then only B, C or their joint difference into the clean L24 input, then only D's difference into the clean L25 input. The null path drops B and C. Use first-token margins here since decode caches can carry other information. All edits are prefill-only. Restore rows clamp receivers during A edits. Only rows transplant receivers from A into a clean run. Bootstrap intervals resample source means and condition on the sampled targets. They are descriptive and unadjusted for multiple comparisons.

## 24. Compensation validation, controls and dose response

Use section 23's offline environment, verified model manifest and corpus. The three experiments share a single model load. They do not require the previous results directory. This is a follow-up on the same 40 test sources, not an independent replication.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s compensation9 'bash scripts/runpod/compensation.sh > /workspace/results/compensation9.log 2>&1'
tail -f /workspace/results/compensation9.log
~~~

Monitor from another terminal. Each completed source adds 265 records at five doses.

~~~bash
watch -n 5 'd=$(cat /workspace/results/latest-compensation.txt); cat "$d/status.json"; tail -3 "$d/progress.log"; wc -l "$d/trials.jsonl" 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv'
~~~

After Archive ready, verify the zip and derive summary.json. The report also runs locally on an extracted directory. Pull the reporting script after completion if the run started before its publication.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
d=$(cat /workspace/results/latest-compensation.txt)
.venv/bin/python -m zipfile -t "$d-results.zip"
.venv/bin/python scripts/runpod/report_compensation.py "$d"
sha256sum "$d-results.zip"
~~~

The city gate keeps both-correct pairs at an 80% threshold in each split. Scale prefill Top 4 writes by 1 minus dose with doses 0, .25, .5, .75 and 1. Clamp each nonempty subset of E (L25H8), F (L31H12) and G (L31H15) to its clean output. Each row uses the same two target capitals as section 23. Positive local shifts indicate a worse correct-versus-target margin after clamping. The five nearest control groups per subset exclude EFG and match layers exactly. Their distance sums squared log ratios of mean and last-position projected change norms at full deletion on development. Inspect actual distances in design.json. Controls may overlap and are not independent replicates.

For F, G and FG, compare final position, earlier positions and all positions. The fixed_mlp arm holds the final MLP write at the attenuated baseline, leaving residual addition, final normalization and unembedding active. Compare first-token margins, not subsequent generation. Subtracting this effect from total is a conditional contrast, not a unique decomposition. L31 cannot send information to another mixer within the same prefill. Semantic readouts use normalized head directions and source minus mean of two targets. Source bootstrap intervals condition on targets and are exploratory.

## 25. Internal compensation and L31H14

Start with section 1 on a fresh pod. Reuse the verified 9B manifest, model cache and 32-text corpus from section 23. One offline process runs all four analyses.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
.venv/bin/python -m pip install --no-cache-dir transformers==5.27.0
tmux new-session -d -s internal9 'bash scripts/runpod/internal.sh > /workspace/results/internal9.log 2>&1'
tail -f /workspace/results/internal9.log
~~~

Monitor from another terminal.

~~~bash
watch -n 5 'd=$(cat /workspace/results/latest-internal.txt); cat "$d/status.json"; tail -3 "$d/progress.log"; wc -l "$d/components.jsonl" 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv'
~~~

After Archive ready, verify the zip and create the derived summary.json. The report can run locally against the extracted directory.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
d=$(cat /workspace/results/latest-internal.txt)
.venv/bin/python -m zipfile -t "$d-results.zip"
.venv/bin/python scripts/runpod/report_internal.py "$d"
sha256sum "$d-results.zip"
~~~

The 60 city prompts repeat section 24. The 80% pair gate precedes fitting. Top 4 are either zeroed or edited toward another country using the source-only swap. Both are prefill-only. Rank L25-30 heads and MLPs separately for each perturbation on development, using mean last-position change along the unit country contrast after projecting out the unit capital contrast. Choose up to three positive heads and one positive MLP. Compare clean restorations with three same-layer groups nearest by development mean last-position projected change norm. Controls may overlap. The cross condition uses heads selected under the other perturbation. L31H14 deletion and clean restoration are separate output controls.

Trajectory rows measure perturbed minus clean residual scores after L20 through L30 at the last prompt position. Local axes change across layers. Fixed axes reuse B30 directions throughout. Source and target are individual country scores. Orthogonalization removes a single linear capital contrast only. The report orients clamp effects so positive means losing source evidence at B30 or worsening the source logit margin. Inspect both effects and the matched controls. Bootstrap intervals are exploratory and resample source cities with two fixed targets. No fresh holdout is implied.

## 26. Global three-task pilot on all 32 layers

Use section 25's offline model, environment and manifest. One process performs the behavioral gate, pooled and positional fitting, atlas and all-site scan.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
tmux new-session -d -s global_scan9 'bash scripts/runpod/global_scan.sh > /workspace/results/global_scan9.log 2>&1'
tail -f /workspace/results/global_scan9.log
~~~

Monitor the 180 atlas and 36 scan files in another terminal.

~~~bash
watch -n 5 'd=$(cat /workspace/results/latest-global_scan.txt); tail -3 "$d/progress.log"; for stage in atlas scan; do echo "$stage"; find "$d" -name "${stage}_*.pt" | wc -l; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv'
~~~

After Archive ready, verify both files and create the summary bundle.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only origin main
d=$(cat /workspace/results/latest-global_scan.txt)
.venv/bin/python -m zipfile -t "$d-atlas.zip"
.venv/bin/python -m zipfile -t "$d-results.zip"
.venv/bin/python scripts/runpod/report_global_scan.py "$d"
.venv/bin/python -m zipfile -c "$d-summary.zip" "$d"/*summary.json "$d"/atlas_means.pt "$d"/design.json "$d"/gate.json
sha256sum "$d-"*.zip
~~~

The three tasks are city to country, country to capital, and city to capital. All 60 triples are gated by task and split at 80% both correct. Atlas tensors cover every prompt and have dimensions band, position, label, site. Bands are pooled, same and future. The last two labels are literal country and capital tokens. Mean token unembeddings handle multi-token labels. Raw J-scores are descriptive, with no cross-concept calibration. The pilot uses 32 valid positions on each of four independent corpus texts, 16 randomized orthogonal probes per text and one pooled VJP per label. Future equals pooled minus same. Additivity checks arithmetic only.

Scan the first four development and eight test triples with clean-correct matched donors and equal prompt lengths across each corresponding task. The first different eligible cyclic donor is used. Intervene at all prefill positions in one component at a time. Mean replacement averages correct development examples and positions. Semantic edits use country directions for all tasks. Each scan file includes first-token IDs and deltas of shape [928,4,67]. Column zero measures donor minus source first-token margin relative to an intact row of the same batch. Remaining columns track donor minus source city, country and capital J-scores at the final prompt position in design.json readout order. Upstream components should not respond. Development ranks are frozen for descriptive test summaries. Each list entry contains site, development mean and test mean. The pilot is exploratory and shares entities with earlier studies.

For two optional figures, extract both archives into one directory and run the following after generating the summaries. Matplotlib is only required for plotting.

~~~bash
.venv/bin/python -m pip install matplotlib
.venv/bin/python scripts/runpod/plot_global_scan.py "$d"
~~~

The figures use development-selected rows and test means. The atlas shows the final 24 positions, right aligned across prompts. A future-only score at the final position applies a corpus-average lens and cannot establish actual future transfer on that prompt.

## 27. Multi-city causal benchmark

Requires the environment above, the original global scan maps.pt and words.json, and the same corpus and model manifest. Use a fresh tmux session. The published J++ artifact is checked by SHA-256. The R approximation modifies backward propagation through residual RMSNorm and gated MLP only. J and R use four fitting texts, released J++ uses 64. Compare post-block residuals L0-30 on implicit questions with a fixed 60-country vocabulary. Mean and final-position MRR and Recall@10 are descriptive, without vocabulary filtering or full-vocabulary decoding.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only
.venv/bin/python -m pip install --no-cache-dir scipy
curl -fLsS --retry 3 https://huggingface.co/koayon/jpp-lenses/resolve/main/qwen3.5-9b/lens.pt -o /root/jpp9.pt
tmux new -ds citybench 'bash scripts/runpod/citybench.sh > /root/citybench.log 2>&1'
tail -f /root/citybench.log
~~~

After Archive ready, verify the run and regenerate the CPU report if needed.

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-citybench.txt)
cat "$d/status.json"
.venv/bin/python scripts/runpod/report_citybench.py "$d"
.venv/bin/python -m zipfile -t "$d-results.zip"
~~~

The same report accepts the previous global scan folder with atlas_means.pt and all scan files. Head layer scores are z-scored within each layer after development aggregation. MLPs are ranked across layers. Norm is the native pre-projection head norm or MLP output norm. Logit scores use raw linear projections with final gain and no RMS denominator. BRS uses development patch effects, not mask gradients.

Each country has two additional city prompts and one original prompt. Gate new cities with 80% changed-answer pair accuracy per task and split. Explicit questions are reused once per country. Choose one new eligible source per country, preferring length-matched same-country controls. Donors can repeat within split. The primary metric uses absolute first-token margin change on implicit cross-country patches. Same-country controls use the same competing answer. Specificity is a secondary positive-part difference in magnitudes on matched sources. These controls do not establish causal mediation. Countries overlap previous runs.

## 28. Semantic Circuit Discovery I (crossed, stages 1-6)

Use one available BF16 GPU with no resident worker. The full run loads the pinned Qwen3.5-9B once. The optional memory check is a separate process. Both commands use the same persistent model cache and corpus as Citybench. No earlier atlas or fitted maps are required. Allow at least 32 GB host RAM (48 GB preferred) and 20 GB of additional working space on the volume. Actual peaks depend on hardware and the container.

### Prepare a new pod

~~~bash
(
set -euo pipefail
cd /root
test -d head-jlens-tracing/.git || git clone https://github.com/AndreyMymrin/head-jlens-tracing.git
cd head-jlens-tracing
git pull --ff-only
test -x .venv/bin/python || bash scripts/runpod/setup.sh
py=.venv/bin/python
"$py" -m pip install --no-cache-dir 'transformers==5.27.0' pyarrow scipy 'jlens @ git+https://github.com/anthropics/jacobian-lens.git@581d398613e5602a5af361e1c34d3a92ea82ba8e'
"$py" -m pip check
export HF_HOME=/workspace/.cache/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
unset HF_HUB_OFFLINE
mkdir -p /workspace/data /workspace/results
test -s /workspace/results/three-hop-models.json
"$py" -m head_jlens_tracing.jlens.fit_9b prepare --corpus /workspace/data/qwen9b-jlens-corpus.json
hash=2b7e99817e66393a444e73d808a5ae79fadf87a2d085db789afb96b76d1d6e37
if ! echo "$hash  /root/jpp9.pt" | sha256sum -c -; then
  curl -fLsS --retry 3 https://huggingface.co/koayon/jpp-lenses/resolve/main/qwen3.5-9b/lens.pt -o /root/jpp9.pt.part
  echo "$hash  /root/jpp9.pt.part" | sha256sum -c -
  mv /root/jpp9.pt.part /root/jpp9.pt
fi
"$py" -c 'import torch,jlens; assert torch.cuda.is_bf16_supported(); print(torch.cuda.mem_get_info())'
nvidia-smi
)
~~~

If the persistent manifest is absent, recover it from the previous comparison archive (section 10). Section 9 covers cache repair. Every run checks the pinned revision, model files and J++ digest. Use the same volume. Stop on any preparation error.

### Optional memory check

~~~bash
cd /root/head-jlens-tracing
VRAM=24 bash scripts/runpod/crossed.sh check
~~~

Profiles 24, 32, 48 and 80 set fit/edit batches to 1/1, 4/4, 8/8 and 8/8. FIT_BATCH=2 EDIT_BATCH=1 is an intermediate option. Fit batches 1 and 2 keep the completed lens bank on CPU. The check runs both structural checks, one 64-concept fit on one text, a simulated 512-label bank, a position atlas and generation with extra intact rows. Discard these diagnostic maps. A pass cannot guarantee the longest prompt or all downstream interventions will fit. Inspect the peak and leave headroom. The earlier 23.11 GiB peak was for a different fitting workload. Use a smaller profile or a larger GPU if needed. No quantization or CPU offload of model weights is used.

### Launch and monitor

~~~bash
cd /root/head-jlens-tracing
tmux new -ds crossed 'VRAM=32 PER_CELL=4 bash scripts/runpod/crossed.sh run > /root/crossed.log 2>&1'
tail -f /root/crossed.log
~~~

Set VRAM to match the profile before launching. In a second terminal:

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-crossed-run.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/crossed.log
for k in atlas response; do
  printf "%s files: " "$k"
  find "$d" -maxdepth 1 -name "${k}_*.pt" | wc -l
done
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
'
~~~

Watch /root/crossed.log during model verification and packaging. Wait for Report ready. The last two messages before it give both verified archive paths. If packaging alone fails, rebuild without loading the model:

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-crossed-run.txt)
.venv/bin/python scripts/runpod/report_crossed.py "$d"
ls -lh "$d-results.zip" "$d-atlas.zip"
~~~

The results ZIP contains JSON, JSONL, CSV, logs and downstream tensors. The atlas ZIP contains maps, atlas and metadata. No automatic resume. A rerun creates a new directory. Logs and incremental records remain available after an interruption.

### Protocol and interpretation

1. Generate 1,320 city and explicit-country prompts over 60 countries, three cities each, two orders, capitals, selected currencies and continents. Keep the Citybench country split. Gate each task/order/input type/split at 80% of changed-answer ordered pairs with both generations correct. Also check same-answer and within-country pairs separately. Inspect gate.json for excluded cells, aliases, coverage and actual texts. Currency answers allow the short unit name. Shared names such as peso can be ambiguous. Language is excluded. Countries are reused from prior experiments.
2. Fit four texts, 32 positions, 16 orthogonal probes, 512 labels. Residual J/R/J++ cover L0-30. Component pooled/same/future cover all 928 sites. Each atlas stores target scores and top five labels by token. Inspect groups in gate.json. Final overlaps the chat suffix. Labels and axes are indexed in words.json. R uses modified gradients. J++ uses released post-block maps only.
3. Decompose L2 MLP differences at the entity, its last token, outside it and all aligned positions. Compare full, city, country, answer, joint, unique country, remainder, random controls and unit pseudoinverse coefficient swap. Geometry includes Gram matrices, principal angles in degrees and rank. Each random edit matches the full or country edit norm. Interventions apply once during prefill. Generation runs up to eight tokens.
4. Cross relation, city and explicit country donors. Target is the donor country evaluated under the source relation. The explicit donor has no city axis. Its entity is the country. Map tokens by relative offset within roles. Missing roles remain unchanged. The all-position intervention can overwrite relation information. Treat entity-only edits as the primary transfer test. Entity-first prompts share the same causal prefix up to the relation for a fixed entity. PER_CELL caps source countries in stages 3-4 per split, order, relation and condition. Four is exploratory. Increase to 40 for all eligible source countries. Inspect design.json for actual selected jobs. Cells do not necessarily share source countries. Pair comparisons on their intersection.
5. For relation-first capital questions use one eligible source per country with a cross-country donor, independently of PER_CELL. Test ten specified senders and layer-matched random heads under full and country edits. Response shape is flattened sender/edit, position, site, band, concept. Groups retain separate sender/edit axes. Concept order is entity, country, target answer. Position tensors use FP16, group means FP32. Masks exclude same-layer parallel heads. Responses include indirect effects.
6. Freeze receivers on development only. Screen pooled country and answer changes over sites and groups, separately per sender/edit. Use 2,048 source sign flips, a two-sided maximum statistic, 75% sign consistency and upper 5% magnitude. Multiplicity control is within each sender/edit only. Shared donors and distributional assumptions make these exploratory. If no site passes, flag the strongest diagnostic as exploratory with null p. On test, restore full, country, answer, orthogonal remainder, matched random direction, matched site and groups when available. Model selection never uses test responses. Removed effect equals patched minus restored margin. This measures dependence, not direct edges.

For stages 3-4 the primary behavioral outcome is the generated answer. In JSONL, response vectors give donor-minus-source changes then source changes for entity, country and target answer at L23H8, L26 MLP and L31 MLP. When answers or first tokens coincide, the margin uses the saved alternative rival. Use KL and answer preservation in these cases. Filter or report clean_ok failures separately. Restoration uses first-token margins only. Retain the raw data for paired analysis.

## 29. Serial mediation, semantic reinjection and cross-relation validation

Reuse the environment from section 28, the cached Qwen3.5-9B checkpoint, manifest, corpus and the completed crossed run below. The model loads once. No new lens fit or J++ download is required. If the original directory is missing, extract its atlas ZIP into the panel directory first. The compact ZIP lacks crossed_maps.pt.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only
export PANEL=/workspace/results/crossed-run-9b-20261222T151343Z
ls -lh "$PANEL/crossed_maps.pt"
tmux new -ds serial 'EDIT_BATCH=8 bash scripts/runpod/serial.sh >/root/serial.log 2>&1'
tail -f /root/serial.log
~~~

Monitor from another terminal. Ctrl+C exits the monitor only.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-serial.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/serial.log
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

The log reports jobs, while wc counts interventions. Expect 40 serial jobs (360 records), 40 reinjection jobs (400 records), a fresh behavioural gate, then 16 variants per eligible relation job. Wait for Report ready. Verify or repackage without the GPU using

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-serial.txt)
cat "$d/counts.json"
.venv/bin/python scripts/runpod/report_serial.py "$d"
ls -lh "$d-results.zip"
~~~

The ZIP contains raw greedy responses, margins, semantic contrasts, source scores, gate, lens fingerprint, summary.csv and logs. A new launch creates a new run. Keep the parent atlas for replication.

### Frozen protocol

* A is L20H4, B is L23H8, C is L26 MLP. Replace A across aligned positions. Intervene at B and C only at the last prompt token during prefill. Reuse 40 previous capital test pairs for stages 1 and 2. These are follow-ups on known examples.
* Serial mediation compares A alone against clean B, its country or answer projection, country-norm noise, L23H0 and C clamps. Compare block_country removal with block_country_C minus block_C to measure how much attenuation survives the C clamp. Use the same contrast for full B. This tests functional dependence including indirect paths.
* Reinjection starts from clean B with A edited. Add only the country projection of B(A) minus B(clean), the answer projection, noise or the orthogonal remainder. Compare add_country to block_B and add_country_C to block_B_C. Inject variants omit A entirely. Compare inject_country with clean, inject_noise and inject_country_C. Replaying the remainder also checks the country block.
* Fresh implicit prompts reuse test entities with new wording and both orders. Require 80% changed-pair joint correctness per order and relation. Within-country and same-answer controls have additional pair gates. Prefer matched city pairs across three relations (paired=true). Cross donors come from a different relation. Always evaluate their country with the source relation. Inspect gate.json for missing strata. Currency aliases can overlap.
* Each batch includes clean and sender-only generations. Removed is sender minus result margin, delta is result minus clean. B_country and C_answer are changes in donor-minus-source pooled J-lens contrasts. When labels coincide the contrast is zero by construction. Use the source score, KL and answer preservation instead. The margin uses an alternative rival for shared first tokens. Separate target_margin=false and clean failures in analysis. Aggregate by source country, accounting for repeated donors, orders and relations. No direct-edge inference from restoration alone.

## 30. Cooperation, direct residual paths and global country receivers

Use the section 29 environment and the same completed crossed panel. A single Qwen3.5-9B load runs all three analyses for each pair. The runner reuses the behavioural gate and lens maps. No J++ download or generation pass is needed. Stop other GPU jobs before launch.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only
tmux new -ds cooperate 'EDIT_BATCH=12 bash scripts/runpod/cooperate.sh >/root/cooperate.log 2>&1'
tail -f /root/cooperate.log
~~~

Monitor in another terminal. Each development pair scans 926 partners, with two edited rows per partner. Test uses the frozen shortlist. Shared first tokens are skipped.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-cooperate.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/cooperate.log
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

Wait for Report ready and download the verified archive. The runner creates a new directory each time.

~~~bash
d=$(cat /workspace/results/latest-cooperate.txt)
ls -lh "$d-results.zip"
unzip -tq "$d-results.zip"
~~~

* Use the original relation-first capital panel (20 development, 40 test before exclusions). A is L20H4, B is L23H8, C is L26 MLP. Inject the A-induced country projection at B's final token. All effects use donor minus source first-token margin. This reused panel supports exploratory mechanism tests only.
* cooperation.jsonl measures joint minus partner minus country plus control with B fixed clean or injected. D is replaced at all aligned positions. Through layer 20 mixer inclusive use donor D. Later sites use D from the A run. Separate these regimes and treat downstream D as a joint replay. Select five extremes per sign direction by development mean and add nearest-layer same-kind controls.
* paths.jsonl adds only the projected source write to the receiver norm input and replays its final output in a clean run. Q/K/V and the output gate use the isolated change in one projection with the others held clean. A_B_C replays the isolated B response through C. B_C and B_MLP routes use country injection. A_stop_B clamps final B only. Sham routes check numerical drift. B and C vectors follow city, country, answer order.
* response files contain group means across 928 sites, three bands and three contrasts plus activation change norms. Design records axis order. For each later site rank the strongest absolute group mean retaining sign, separately by band and country or answer, plus maximum group norm. Freeze both tails and controls on development. restore.jsonl compares clean restoration at all positions and final only on test. L31 is a separate output-stage diagnostic. Compare controls and report uncertainty before attributing cooperation or compensation.

## 31. Token values, necessity, opposition, cooperation and numerical audit

Use the section 30 environment and original crossed panel. A single Qwen3.5-9B session interleaves all five studies per pair. Requires the original maps, model cache, corpus and manifest. Use an A40 or equivalent. No resident process is required.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only
tmux new -ds value_audit 'bash scripts/runpod/value_audit.sh >/root/value_audit.log 2>&1'
tail -f /root/value_audit.log
~~~

Monitor from a second terminal. The test panel skips shared first tokens. A fresh launch creates a new directory.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-value_audit.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/value_audit.log
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

Wait for Report ready. Download the verified ZIP.

~~~bash
d=$(cat /workspace/results/latest-value_audit.txt)
ls -lh "$d-results.zip"
unzip -tq "$d-results.zip"
~~~

1. values.jsonl reconstructs the isolated L20H4 to L23H8 route at the final prompt position with RoPE, grouped KV and output gate. Each only row replays one value difference with clean attention and gate. Subtract leave_out from v for necessity within this route. Compare signed country score, absolute score, clean scaled QK, attention, V and delta V norms against margin effects within each prompt. QK and attention share a ranking.
2. Compare full, V only, no_v (changed QK and gate with clean V), QK only, gate only and sham. Top and exclude use one or three positions by absolute country contribution, attention or clean V norm.
3. opposition.jsonl restores L23 MLP, L24H23 and L24H30 individually and jointly with controls. Responses are changes along normalized source and donor country and answer axes. Negative removal indicates opposition. Reverse swap starts from the donor with reversed endpoints. Country replays A-induced projected change. Swap exchanges coefficients, remove subtracts the two-axis projection. Full replaces final B from the donor.
4. partners.jsonl screens sites strictly downstream of A excluding B, using A-induced replay only. B is clamped clean or country-injected. Freeze both tails on dev, test individuals, pairs and groups of five plus nearest controls. Check actual group membership because controls can coincide. Earlier-than-B partners are evaluated conditional on the B clamp.
5. Fixed evaluation batches of 18 include controls. audit.jsonl checks native and BF16 reconstruction against FP32 attention arithmetic on captured projections, and token summation. The model stays BF16. Check sham scales before interpreting small effects. generation.jsonl records greedy answers for 16 main conditions per pair. Filter clean failures. The 20 dev and 39 eligible test sources reuse previous capital questions. This is exploratory.

## 32. Semantic specificity, dose response and causal blocking

Use the section 31 environment and the same completed crossed panel. A single Qwen3.5-9B load runs all three analyses. The runner defaults to the original panel and accepts PANEL as a directory override. No new lens fit is needed.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only
tmux new -ds specificity 'bash scripts/runpod/specificity.sh >/root/specificity.log 2>&1'
tail -f /root/specificity.log
~~~

Monitor in another terminal. Capital jobs run slower because they include generation and blocking. The other relations only update specificity.jsonl.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-specificity.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/specificity.log
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

Wait for Report ready and download the ZIP. A new launch creates a new directory.

~~~bash
d=$(cat /workspace/results/latest-specificity.txt)
ls -lh "$d-results.zip"
unzip -tq "$d-results.zip"
~~~

* Specificity uses 72 dev and 158 test relation-first jobs from the previous behavioural gate. Keep one eligible source per country, relation and condition. Include same-answer currency and continent pairs where available. Rows contain all 512 unit-axis scores for unit activation changes and the original change norm. Inspect city, country, capital, currency and continent pairs, broad related terms and 32 random distractors using design.json. Missing facts are omitted. For identical answers use the source score because the contrast is zero by construction. Compare unrestricted L20H4, isolated full and V-only L23H8 replay, sham and token contributions. Token indices refer to source ids. Do not rank near-zero changes without a norm filter.
* Dose and blocking use the 59 capital pairs with distinct first tokens. Dose replays the A-induced final L23H8 country projection at ten signed strengths plus five norm-matched noise doses. Record greedy answers and source/donor country and answer score changes at eight sites. Use design.json for ordering and report clean failures.
* Blocking edits final L23H8 with country, coefficient swap, country removal, zero, noise or sham. Restore L24H23, L24H30, their pair, L23 MLP, all three and control groups. Compare full, country, answer, country-orthogonal remainder, sham and five country-norm random projections per group. Paired is the frozen edited group margin minus the restored margin. Removed uses the unclamped edit baseline. Joint clamps can interrupt serial effects. Negative values indicate opposition. Blocking uses first-token margins only. Fixed comparison batches use 18 rows. Expect 885 dose and 24,780 blocking records. Average seeds within prompt and account for repeated countries. This panel is exploratory.

## 33. Recovery sources, serial mediation, dose blocking and independent replication

Use section 28 preparation through the Python dependency check. This study needs the cached model, manifest, corpus and original crossed panel from section 29. No J++ download or resident process. Transformers 5.27.0 is required for the DeltaNet instrumentation. The four experiments share one model load.

~~~bash
cd /root/head-jlens-tracing
git -c http.version=HTTP/1.1 pull --ff-only
tmux new -ds recovery 'bash scripts/runpod/recovery.sh >/root/recovery.log 2>&1'
tail -f /root/recovery.log
~~~

In another terminal:

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-recovery.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/recovery.log
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

Wait for Report ready, then download the ZIP. A rerun creates a fresh directory.

~~~bash
d=$(cat /workspace/results/latest-recovery.txt)
ls -lh "$d-results.zip"
unzip -tq "$d-results.zip"
~~~

**Frozen replication.** Use independent.py with 24 cities and countries disjoint from the crossed panel. Generate 24 capital and 22 continent questions. Require at least 80% both correct on ordered changed-answer pairs separately per relation. Use one cyclic eligible donor per source. Skip shared initial tokens. Freeze L23H8, L23 MLP and L24H23/H30 before generation. Fit new axes from the first four training texts only. Primary endpoint on independent capitals is negative country minus mean of five country-norm random removals for the joint L24 pair after L23H8 country removal. Compare within source. Report full-answer log likelihood, source preservation and target generation separately. Continent and old test panel are secondary. Never pool them. If a gate fails report it and omit those interventions. Inspect independent.json and design.json.

**Trace.** For L24H23 and H30 reconstruct the final step from observed DeltaNet inputs. Compare native_distance under native/full before interpreting gate isolation. Replace or remove the previous state, skip designated prefix state updates and isolate or restore Q, K, V, decay, update and output gate. Compare edited and clean under the same prefix intervention. Skipping state updates leaves convolution features intact. Replay both heads into a clean context. Bypass rows instead replace the final L23 input or parallel heads with donor values with L23H8 clamped to its removal state. Their baseline is removal.

**Serial.** After removal, zero or natural country edit restore L23 MLP fully or in country, answer, orthogonal and random directions. Compare natural vs restored scores at MLP and both heads. L22 MLP is an upstream negative control. Multiple clamps need not add.

**Dose.** Ten signed strengths plus removal and zero. Compare natural, joint full, country, answer, remainder, sham, five randoms and control heads. Negative removal means opposition. Use sham minus restored when matching joint clamps. Scores are pre-blocking changes. Sum teacher-forced token log probabilities for canonical answers with edits fixed at the last prompt position. No EOS term. Check clean generations and use paired estimates. Each evaluated pair produces 62 trace, 60 serial and 144 dose records. Logs report jobs rather than records.

## 34. Gate mediation, state lens, conflict, distributed intervention and neurons

Use the section 33 environment and unchanged cached Qwen3.5-9B checkpoint. Keep the original crossed panel and /workspace/results/recovery-9b-20261222T195752Z (including design, protocol, status and independent JSON files). One model load. Use one free A40. No resident worker.

~~~bash
cd /root/head-jlens-tracing
git -c http.version=HTTP/1.1 pull --ff-only
tmux new -ds mechanism 'bash scripts/runpod/mechanism.sh >/root/mechanism.log 2>&1'
tail -f /root/mechanism.log
~~~

Monitor in a second terminal. Development writes selection.json after ranking. Expect 20 development jobs, 39 valid prior test pairs out of 40, a four-text VJP refit and 45 previously gated replication jobs (24 capital and 21 continent). Do not pool panels. These are exploratory follow-ups using known examples.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-mechanism.txt)
echo "$d"
cat "$d/status.json"
tail -5 /root/mechanism.log
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
'
~~~

Wait for Report ready after count and ZIP integrity checks. Each launch creates a new directory.

~~~bash
d=$(cat /workspace/results/latest-mechanism.txt)
ls -lh "$d-results.zip"
unzip -tq "$d-results.zip"
~~~

The main five journals record greedy answers and first-token donor margin shifts relative to same-batch clean rows. Filter clean failures. Scores follow design.json site and axis order. All interventions edit the final prompt token during prefill. The dose anchor is two-axis country removal from L23H8. Gate clamps affect L24H23/H30 only.

1. mediation.jsonl (10 per pair). Compare natural, MLP clamp, gate clamp, both, gate reinjection during MLP clamp, remainder restoration and isolated MLP-to-gate effects. The isolated path adds or subtracts the MLP residual difference before L24 input RMSNorm feeding the output gate projection.
2. state.jsonl (16). Differentiate the final local FP32 DeltaNet step through gated RMSNorm against normalized pooled head axes. Freeze this Jacobian at the removal condition. Replay final receiver outputs under modified prefix states in clean and removal contexts. This does not change the live decode cache. Compare source/donor country subspace deletion with retained subspace, empty state, matched answer and random controls. audit.jsonl (one) records source directional finite differences, prefix projections onto the fixed gradients, native reconstruction errors and neuron scores. Check errors before interpreting large edits.
3. conflict.jsonl (18). Match clean B source removal norm for donor addition, coefficient swap direction, country-orthogonal noise, an unrelated country axis and its removal direction, norm-preserving rotation and random noise. Compare gate clamp on/off. Check actual BF16 norms and degenerate projections. The unrelated country is the first other country in the panel vocabulary.
4. distributed.jsonl (49). Rank all L0-23 heads by development mean signed donor-minus-source country projection of the final activation difference. Replay top 1,2,4,8,16,32,64 full or country-only changes. Combine country edits with MLP, gate or projected state blocking. Include state sham and random controls. Compare generation and margins at equal k.
5. neurons.jsonl (24). Rank L23 post-activation MLP channels by mean absolute local gradient times activation change along the two-head gate change on development. Restore or replay selected down-projection contributions at six sizes vs random subsets. Use held-out responses for inference. These are local first-order rankings. No additive attribution is assumed.

## 35. Signed doses, neuron J-lens and sparse gate mediation

Reuse the prepared 9B environment and volume from section 34. Keep the crossed panel and maps, recovery run and mechanism run named in the launcher. Use one process and one GPU model load. Do not start a second copy while the tmux session exists.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
bash -n scripts/runpod/sparse_gate.sh
tmux new -ds sparse_gate 'bash scripts/runpod/sparse_gate.sh >/root/sparse_gate.log 2>&1'
```

Follow the launcher through archive creation. Ctrl+C stops tail only.

```bash
tail -f /root/sparse_gate.log
```

Check progress in another terminal.

```bash
d=$(cat /workspace/results/latest-sparse_gate.txt)
echo "$d"
cat "$d/status.json"
tail -5 "$d/progress.log"
wc -l "$d"/{dose,path}.jsonl
nvidia-smi
```

- Atlas runs first. atlas.pt stores cosine readouts for all 12,288 L23 down-projection columns against 512 concepts for pooled, same and future maps. Restricted J-share uses 25 nonnegative matching pursuit steps for each sign separately and 2,048 random directions appended after the neurons. Interpret as a vocabulary-dependent proxy. groups.json stores development gate gradient magnitude, activation and weight controls.
- dose.jsonl has 4,992 records. The four signed directions are source removal (negative doses amplify), natural donor difference, its country projection and orthogonal noise. Each uses 12 doses and logs Top-128 activation deltas, B/M/H/J contrasts via raw score changes, gate displacement projected onto the unit-dose response and first-token margin. fits.json compares zero-intercept linear, two-slope and cubic models trained on 20 development pairs against held-out panels. The additional small-dose linear fit uses absolute doses up to 0.5. Inspect zero-dose offsets and between-source heterogeneity. Curvature alone cannot establish adaptation.
- path.jsonl has 2,772 records across 84 reused evaluation pairs. Hold the full residual computation fixed within condition and change only the inputs used to recompute the two output gates. Compare exclude to recompute, replay to no_m and alone to sham. Compare the frozen 128 channels to all channels, four individually matched sets and three random sets. Inspect matching quality before interpreting the contrasts.
- The launcher verifies row counts and ZIP integrity. Wait for Report ready, then download the printed archive. Check the digest with the following command.

```bash
d=$(cat /workspace/results/latest-sparse_gate.txt)
sha256sum "$d-results.zip"
```

Deferred experiment 5: if sparse mediation replicates, freeze the same channels for cross-task generalization to capital, continent, currency, animal properties and synthetic locker tasks. Apply a behavioral gate per family first.

## 36. Sparse path controls and cross-task transport

Use the prepared 9B environment with the crossed panel and sparse_gate files from sections 34-35. The launcher checks references, runs one GPU process with a single model load and creates a verified results ZIP. Do not launch again while the session is running.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
bash -n scripts/runpod/transport.sh
tmux new -ds transport 'bash scripts/runpod/transport.sh >/root/transport.log 2>&1'
```

Follow startup, gate decisions, VJP fitting, transfer, independent and original panels and packaging. Ctrl+C exits tail only.

```bash
tail -f /root/transport.log
```

```bash
watch -n 5 '
d=$(cat /workspace/results/latest-transport.txt)
echo "$d"
cat "$d/status.json"
tail -4 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
echo "Expected path 9156, dose 5040. Transfer counts depend on the gate."
'
```

- behavior.json stores 96 no-thinking greedy responses. Each family has four development and four test pairs fixed before generation. Require both answers correct on at least 7/8 pairs per family. Both directions of each correct pair are evaluated together. Count the unordered pair once. This is a screened pilot with few independent units. Currency uses ISO codes. Legs uses animal clues, class uses warm/cold labels and locker uses the object as intermediate concept.
- ranking.jsonl scores 896 heads and 32 MLPs at the final position on development. Choose the largest signed donor-minus-clean intermediate score change with a later layer available. Select the most opposing later component after two-axis removal. Report the sign even if no component opposes. rediscovered.jsonl compares sender removal and clean receiver restoration on test. frozen.jsonl tests the original sender, gate pair and neuron groups on the same passing test pairs. The frozen country groups retain their original labels across tasks.
- path.jsonl logs two-axis changes at L23H8. For each of exclude, replay and alone, compute top minus content minus other plus zero for the interaction. The 29 country winners and remaining 99 are descriptive subsets. Compare each to the corresponding control subset. Upscale controls to Top-128 and downscale Top-128 to controls before gate recomputation. Report capped rows separately (maximum 8x). Inspect actual norms. Matched groups control one variable at a time.
- dose.jsonl compares natural, recomputed, Top-128 excluded, whole MLP excluded and Top-128 replayed gates at each of 12 signed source doses. Use recompute minus exclude and replay minus no_m, subtract the zero-dose offsets, and assess curvature separately from overall response.
- activation.jsonl stores signed activations in groups.json top order. Null alpha denotes two-axis removal. This row provides pooled, same and future unit readout dot products with raw down-projection columns for the source and donor intermediate and answer concepts. Multiply by clean or edited activation for each channel. pooled_delta is the precomputed difference. Join by split, relation and source.
- Wait for Report ready, then download the ZIP displayed by the launcher.

```bash
d=$(cat /workspace/results/latest-transport.txt)
sha256sum "$d-results.zip"
```

## 37. Expanded validation first, serial mediation and control gradients

Use the prepared A40 environment and the frozen transport panel files from section 36. One process loads Qwen3.5-9B once. Do not start a duplicate session.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
bash -n scripts/runpod/chain.sh
tmux new -ds chain 'bash scripts/runpod/chain.sh >/root/chain.log 2>&1'
tail -f /root/chain.log
```

Ctrl+C exits tail only. Follow the run in a second terminal.

```bash
watch -n 5 '
d=$(cat /workspace/results/latest-chain.txt)
echo "$d"
cat "$d/status.json"
tail -5 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
'
```

Inspect the gate after behavior finishes.

```bash
d=$(cat /workspace/results/latest-chain.txt)
python -c 'import json,sys; b=json.load(open(sys.argv[1])); print(b["stats"]); print("Expected traces",len(b["jobs"]))' "$d/behavior.json"
```

- Experiment 4 runs first. 672 prompts cover capital, ISO 4217 currency, language, continent, animal legs, animal class and locker tasks. Each has 8 development and 40 test pairs with two templates. Development is diagnostic. The frozen circuit advances per family with at least 32/40 fully correct test pairs. Trace one predetermined direction per passing correct pair. Countries are split across development and test within this run but can overlap prior panels and are shared across relations. Animal names and locker scenes are the sampling units, with recurring class and object labels. Inspect aliases and report errors before interpreting generalization.
- Fit pooled VJPs at the frozen sites on the four standard texts. effects.jsonl records semantic changes in design.json order. delta is the change in summed donor minus source canonical answer log likelihood without EOS. margin compares first tokens only and is uninformative for shared prefixes. Teacher forcing edits only the final prompt position. Generation is for behavioral qualification.
- Experiments 1 and 2 compare native L23H8 removal, MLP Top-128 reset, isolated gate replay and clean L29H23 restoration. Compare replay minus no_m with the same contrast under _R and _ctrl. The same-layer control matches receiver displacement norm per example. serial128 vs serial0 injects the sparse change into clean gates. Compare individual H23/H30 gate clamps, head restorations, injections and ablations.
- Experiment 3 records derivatives.pt in channels.jsonl order with four rows per job: direct content contrast, clean H23 and H30 control derivatives and the observed MLP activation change. Each row has 12,288 entries. Four per-prompt groups of 64 maximize joint high/low absolute rank combinations. Validate predictions using restore, replay and gate edits. Compare the central difference (fd1 minus fd-1) / 0.5 of the mean receiver contrast with fd_expected. These local groups are exploratory.
- Experiment 5 compares L23H8, L23H0 and a frozen family sender at a unit donor-minus-source intermediate shift. Check actual scores after BF16 rounding. Early senders allow sparse branch exclusion. Later senders use their downstream receiver only. Geography uses L24H30 to L29H23, lockers use L23H0 to L28H12, class uses L29H9 to L30H25, and legs use L30H20 to terminal L31H12.
- Wait for Report ready after the launcher checks record counts and ZIP integrity.

```bash
d=$(cat /workspace/results/latest-chain.txt)
sha256sum "$d-results.zip"
```

## 38. Upstream routes, Jacobians, receivers, complement masks and positions

Use the prepared 9B environment (section 28) and the frozen transport files from section 36. One GPU process loads the model once. Do not start a duplicate run.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
bash -n scripts/runpod/routes.sh
tmux new -ds routes 'bash scripts/runpod/routes.sh >/root/routes.log 2>&1'
tail -f /root/routes.log
```

Ctrl+C stops tail only. In another terminal:

```bash
watch -n 5 '
d=$(cat /workspace/results/latest-routes.txt)
echo "$d"
cat "$d/status.json"
tail -5 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
'
```

Repeat the chain gate first (32/40 test pairs). All eligible geographic pairs get upstream tracing. The costlier scans, pruning and positional interventions use a seeded pilot of 12 correct pairs per passing family, one direction per pair. Development rankings use both-correct development pairs. Read plan.json for exact jobs, axes, sites and position groups. Omega fits use four texts and 16 orthogonal probes per text in vocabulary chunks of 64.

1. upstream.jsonl compares full aligned L20H4 donor replacement, intermediate projection, norm-matched noise and isolated value replay at L23H8. Compare clean restoration of B, the frozen 128 MLP channels, H23, H30 and both. Delta is the change in summed donor minus source answer log likelihood without EOS. Inspect V reconstruction errors. Value replay directly replaces B, so B reset there is a sanity check.
2. jacobian.jsonl stores exact local VJP contributions per sender token for five candidate edges and random sender/receiver controls. Compare alpha times predicted with actual at -0.125, 0.125, 0.25, 0.5 and 1. Report correlations, signs, errors and receiver ranks separately.
3. Per-family scan.pt tensors are example by sender by metric by site. Metrics are central directional difference at +/-0.125, half patch and full patch. Only downstream sites including the same-layer MLP are populated. Freeze the union of top three later receivers by development mean absolute derivative and full response separately before and at L31. mediation.jsonl tests clean restoration on this union and available same-layer head controls. Compare to sender-only delta. MLPs have no other same-layer MLP control. The finite difference scan approximates total responses, not direct edges.
4. pruning.jsonl uses prefill-only masks at every prompt position, retaining all MLPs. Compare frozen Top-16 extended by development semantic ranking, semantic-only, first-token attribution and three layer-count-matched random permutations. Keep 16/32/64/128/256/448/672 or delete 16. Verify clean generations. This tests task retention, not general model quality.
5. positions.jsonl contains sender-group interventions and per-token receiver changes along pooled, same and future donor-minus-source axes. Compare actual later positions and same-position readouts separately. Alignment is relative within roles. Token spans for animal clues can include multiple words.

Wait for Report ready after the launcher checks counts and ZIP integrity.

```bash
d=$(cat /workspace/results/latest-routes.txt)
sha256sum "$d-results.zip"
```

## 39. Nonlinear transfer, serial mediation, balanced masks and independent discovery

Use the prepared offline Qwen3.5-9B environment from section 28. Stop any resident GPU worker first. The launcher needs the verified HF cache, /workspace/results/three-hop-models.json and /workspace/data/qwen9b-jlens-corpus.json. The 128 channel IDs from transport-9b-20261222T214234Z are committed in frozen_channels.py. No earlier experiment directory is needed. Use one GPU. All five tests share one model load and one bank of projected lenses. The separate ZIP check uses no model.

### Launch once

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only &&
bash -n scripts/runpod/transfer_map.sh &&
tmux new-session -d -s transfer-map 'bash scripts/runpod/transfer_map.sh >/root/transfer-map.log 2>&1'
tail -F /root/transfer-map.log
~~~

Ctrl+C stops tail only. In a second terminal, after the launcher prints the new run path:

~~~bash
watch -n 5 '
d=$(cat /workspace/results/latest-transfer-map.txt)
echo "$d"
cat "$d/status.json"
tail -5 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
'
~~~

The run starts with structural checks and greedy generation without explicit thinking. The 672 existing prompts and 24 additional capital prompts are gated by family. Require both answers correct on at least 80% of test pairs. Skip failed families and record them in behavior.json. Use both-correct development pairs (minimum two), then 12 eligible test pairs per original family, seed 921. Fresh is test-only and uses all eligible pairs if at least 10 of 12 pass. Its cities and two question forms are new relative to the chain panel. Countries can recur. Each pair is tested in one predetermined direction. Read plan.json for the actual sample and axis order. The four fitting texts and 16 orthogonal probes per text follow section 38.

The five tests interleave by family and pair. The done/total fields count completed test pairs. A fresh row only runs the serial test. Skipped families do not count as evidence. All log likelihood shifts use the canonical donor minus source full answers without EOS. Also inspect generated strings, clean_ok, sham and raw scores before interpreting small effects.

1. Nonlinear transfer. curve.jsonl uses the aligned all-position L23H8 donor difference. At 26 doses from -0.5 to 1.5, store the exact local autograd slope of final L24H23 intermediate contrast, intermediate and answer shifts, generation and likelihoods. Compare vjp_score with prefill_score to check numerical agreement across execution modes. Crossings bracket observed sign changes at positive doses. Check sensitivity to numerical noise. Each curve_PAIR.pt stores native final-position changes [dose, downstream site, intermediate/answer] in plan order.
2. Localization. Repeat the same measurements with the final prompt token's L23 MLP channels clamped to clean values. Conditions cover native, frozen Top-128, all channels, random 128 and another disjoint 128 with the lowest mean signed first-order contributions on development at alpha 0.25. Earlier positions remain free. A sign reversal alone does not establish behavioral recovery.
3. Multi-hop validation. serial.jsonl compares full L20H4 patch, individual and joint boundary restorations, sequential replay with indirect paths open, and direct residual writes into each next receiver's normalization input. Carry the boundary change through L23H8 and L24H23 to MLP26 and MLP27 as separate endpoints. Compare the alternative heads and three fixed layer-matched random paths. The full row contains direct step norms and contrasts. Do not sum single-reset effects.
4. Layer-balanced prefill retention. pruning.jsonl compares pooled, same, future, first-token attribution, activation norm, hybrid percentile rank and three random rankings. Retain 10/25/50/75/87.5/95 percent rounded separately in each 16- or 32-head layer. Repeat with L0-3 protected. Each mask row includes its batch baseline. Decode normally. Report actual counts from FAMILY_selection.json and results conditional on clean correctness.
5. Rediscover Locker and Capital separately. On development, take the best pooled sender and best distinct attribution sender with a later preterminal layer available. Scan all downstream sites and freeze the highest and lowest mean signed intermediate-response heads before L31 plus a same-layer control. Inspect the signs before calling a head suppressive. discovery.jsonl tests five doses, clean restores and five sender position groups. by_token uses [receiver position, target, intermediate/answer]. FAMILY_discovery.pt stores test changes [pair, sender, site, contrast] in plan order. tokens_PAIR.pt stores clean donor-minus-source scores [position, site, intermediate/answer] with an extra locker-letter contrast for Locker. These data support comparing depth and concentration across tasks.

### Verify and save

Wait for Report ready and the SHA-256 line in /root/transfer-map.log. The launcher checks unique records per pair, required tensors and ZIP CRC. Download the ZIP before releasing storage.

~~~bash
d=$(cat /workspace/results/latest-transfer-map.txt)
tail -10 /root/transfer-map.log
ls -lh "$d-results.zip"
sha256sum "$d-results.zip"
~~~

If only packaging failed after transfer_map_complete, retry without loading the model:

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-transfer-map.txt)
.venv/bin/python scripts/runpod/report_transfer_map.py "$d"
~~~

## 40. Locker L19H11 replication, decomposition, mediation and independent MLP controls

Use the prepared A40 environment from section 28 with no resident worker. The pinned 9B cache, manifest and corpus are required. No previous results directory is needed. One model load serves the full suite. Do not start a second session while the first is running.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only &&
bash -n scripts/runpod/locker_study.sh &&
tmux new-session -d -s locker-study 'bash scripts/runpod/locker_study.sh >/root/locker-study.log 2>&1'
tail -F /root/locker-study.log
~~~

Ctrl+C only stops tail. In another terminal:

~~~bash
watch -n 5 '
d=$(cat /workspace/results/latest-locker-study.txt)
echo "$d"
cat "$d/status.json"
tail -4 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
'
~~~

Read behavior.json for all 904 prompts. Both greedy answers must be correct in at least 80% of test pairs per family. Only qualified pairs advance. Stage test counts directions, not independent samples. Use plan.json for actual denominators, group by pair for uncertainty, and check matched clean generation. Each Locker batch includes two clean controls. Delta measures the first-token target versus source logit contrast combining lower and title case. Use generated colors as the primary outcome. For identical answers target is a foil. Report retention rather than donor hits in those cases.

1. replication.jsonl tests L19H11 full, suffix excluding the final token, final token alone, L23H0 and three fixed same-layer suffix controls. Sizes 3/4/5 each have 12 development and 80 test pairs across four templates. Evaluate both directions.
2. concepts.jsonl compares projected and complementary suffix changes for name, letter, object and color against joint projection and norm-matched random. Each control family has 32 test pairs. A changes name, B name and locker, C name through object, D all four, E only the queried color by swapping two color facts. D uses the deep subset below. Scores are [read site, suffix mean or final, source and donor for each field]. Identical labels share a direction. The projections can overlap.
3. Up to eight aligned D pairs per qualifying size are sampled with seed 1911. attention.jsonl tests each suffix token alone and omitted, post-RoPE query, key, pattern, value, gate, QKV and full reconstructed changes, plus four individual value sources ranked by change norm. trace_SOURCE.pt stores QK, causal weights, per-key gated value contributions and their J projections, gate, native output and reconstruction errors. Verify residual errors before interpreting replay. Query tokens index the chat positions. Key tokens index the entire prompt.
4. Development scans rank downstream sites by mean peak absolute object or color response. Freeze L23H0 plus 12 heads and six MLPs before L31, then order by mean reduction in donor margin after clean restoration. See development.jsonl and receivers.json. Test individual and cumulative all-position restorations at 1/2/4/8/12, controls, head and MLP sets, and last-token versus full L23H0 restoration. The scan tensor includes L31 and has shape [position, site, four semantic changes plus norm]. Cumulative tests search a fixed ordering and do not certify global minimality.
5. suppression.jsonl uses 16 city pairs per relation (capital, continent, ISO alpha-2). Cities differ from the preceding panels, countries can recur. Compare frozen L23 channel prefixes 32/64/128, three random sets, three sets matched to absolute clean boundary activation within each example, all boundary channels and native. Subtract the alpha-zero score in each condition. Compare batch sizes four and eight, local VJP slopes and teacher-forced full-answer log likelihood shifts. Each relation has its own gate.

Wait for Report ready and check for SKIPPED lines. Verify and save the archive before releasing the volume.

~~~bash
d=$(cat /workspace/results/latest-locker-study.txt)
tail -12 /root/locker-study.log
sha256sum "$d-results.zip"
~~~

After locker_study_complete, retry packaging alone if necessary:

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-locker-study.txt)
.venv/bin/python scripts/runpod/report_locker_study.py "$d"
~~~

## 41. Frozen query position, upstream QK-J, matched scenes and receiver coalitions

Use the offline 9B environment in section 28. No resident worker or previous output directory is needed. One model process shares the same projected lens bank and model across five experiments.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only &&
bash -n scripts/runpod/query_study.sh &&
tmux new-session -d -s query-study 'bash scripts/runpod/query_study.sh >/root/query-study.log 2>&1'
tail -F /root/query-study.log
~~~

Ctrl+C stops tail only. In a second terminal:

~~~bash
watch -n 5 '
d=$(cat /workspace/results/latest-query-study.txt)
echo "$d"
cat "$d/status.json"
tail -4 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
'
~~~

Read behavior.json for the 832 prompts. All scenes have three lockers. Each family must reach 80% both-correct test pairs. Only both-correct pairs advance. Analyze both directions clustered by world. Use matched clean-correct generations as the primary denominator. For A/B/C report retention, not donor hits. The margin is the first-token logit contrast of donor versus source color (lower and title case). Equal answers use a foil. Check clean and sham differences. Semantic tensors contain shifts at each read site, with position 4, suffix mean and last token along the source and donor axes for name, letter, object and color. See plan.json for exact ordering and token offsets.

1. Replication uses two held-out D families (128 scenes with facts grouped by relation, 64 fully shuffled). Freeze L19H11 and zero-based suffix index 4, the newline after assistant. Swap normalized Query before rotary embedding at that token only. Compare clean Query, head output there, suffix, suffix except that token, full output, all-position restoration of six receivers and layer-matched controls. Keys, values and gate remain native under query-only edits.
2. For each D family use 16 development pairs before filtering. Score donor versus source object tokens in the respective locker facts, using scaled post-RoPE QK differences. Also save attention mass for both whole facts. dev_gradients.pt and grad_SOURCE.pt store [total or fixed-key derivative, token, upstream head, metric]. Metrics are gradient dotted with aligned donor change, gradient norm and four cosines to pooled concept contrasts. selection.json freezes four senders by mean signed fixed-key directional effect on development plus layer-matched controls. upstream.jsonl includes actual full and projected upstream edits and clean Query clamps.
3. Worlds 37201–37248 share assignments, order, templates and distractors across A–E except the manipulated facts. A changes the queried name, B also changes the locker, C also changes the object, D changes all fields and E swaps color facts with a fixed query. Restrict direct comparisons to common eligible worlds. concepts.jsonl tests single and joint output projections and removal of individual projections at index 4.
4. Up to 12 eligible scenes per D family enter the intensive tests in both directions (seed 812). game.jsonl covers all 64 clean restoration masks under donor Query, separately for six frozen heads and six controls. Bits follow plan.sites after L19H11 or plan.controls, least significant first. summary.jsonl gives exact Shapley values of margin attenuation, pair interactions and inclusion-minimal masks returning the source. Condition restoration claims on successful switches. A mask is a joint intervention and does not identify a direct edge.
5. Test joint upstream edits with clean Query, L19H11 output or six-head restoration in upstream.jsonl. In chain.jsonl isolate the resulting Query and replay it on a clean prompt with or without the receiver group. Compare behavioral, QK and downstream semantic changes.

Check for Report ready, SKIPPED lines and the digest before releasing storage.

~~~bash
d=$(cat /workspace/results/latest-query-study.txt)
tail -12 /root/query-study.log
sha256sum "$d-results.zip"
~~~

If only packaging failed after query_study_complete, retry without loading weights:

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-query-study.txt)
.venv/bin/python scripts/runpod/report_query_study.py "$d"
~~~

## 42. Semantic circuit discovery, causal subspaces and bypass routes

Use section 28 for the offline Qwen3.5-9B cache and Python environment. Stop any resident GPU worker. The following launches all five tests in one Python process with one model load. Do not start another copy while it is running.

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only &&
bash -n scripts/runpod/trace_study.sh &&
tmux new-session -d -s trace-study 'bash scripts/runpod/trace_study.sh >/root/trace-study.log 2>&1'
tail -F /root/trace-study.log
~~~

Ctrl+C leaves the detached job running. Check progress in another terminal.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-trace-study.txt)
echo "$d"
cat "$d/status.json"
tail -4 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
'
~~~

Behavior uses 3,008 prompts. Each A-H and R condition has 32 development and 128 test worlds, with both fact orders and four question templates. Lookup and explicit are development controls. Each main family needs 80% both-correct test pairs. Retain solved scenes in both directions, check clean_ok again and resample by world. Use the same world and side for comparisons across conditions. Intensive tests use 32 randomly selected eligible scenes per condition or all if fewer. The model, projected bank and selected development rankings stay fixed across experiments. Jobs are interleaved by source.

1. transfer.jsonl records the normalized L19H11 Query swap at suffix index 4 and unchanged Query sham. A-D change the queried name and successively the locker, object and color. E changes color facts. F swaps contents at fixed name, locker and color. G and H change assignments, preserving the object only in G. R uses the D worlds with two new colors. Only interpret directional QK when the queried locker differs. Equal-answer conditions measure retention and use a foil margin. In generated rows semantic axes are [plan.read site, Query or last prompt position, name/letter/object/color], signed pooled donor minus source shifts. Identical labels give structural zeros. maps_*.pt stores each source's natural and Query changes as [2,349,3,4,3] in FP16, ordered by plan.sites, pooled/same/future, field, then final value/signed maximum absolute value/peak position.
2. development.jsonl and selection.json freeze receiver scores before any test interventions. Use absolute peak object response over all positions, gradient times change, direct logit approximation, clean score, norm and difference. QK, attention and standardized QK plus pooled change use the 48 full-attention heads only. Restrict competing rankings to this same pool. BRS uses standardized absolute donor patch effects on lookup plus implicit minus explicit among common qualified development pairs. benchmark.jsonl records exhaustive single-site clean resets under the donor Query. Use D for the color margin and C/D for the L30H21 object probe, restricting the latter to strictly earlier sites. Compare joint top 1/3/8/18/35 resets in circuit.jsonl.
3. subspace.jsonl compares replay on clean inputs with removal under Query edits. Prefixes 0/1/2/3 denote L23H0/H9/H6/joint in corrected runs. Historical run fa6d69a used L23H0/L23H6/L27H1/joint for edits. See the intervention_triple and matched_triple fields in new plans. The readout order is separate. The activation baseline projects onto the natural donor difference at each token. remap.jsonl replays D displacements in aligned R worlds with new color bindings. Evaluate against the R donor color.
4. upstream.jsonl records frozen senders in plan.up order, per-position groups, semantic projections and layer controls on D. Other A-H conditions use all-position and control patches. fixed_shift holds clean keys fixed, qk_shift uses recomputed keys. Inspect plan.locations before interpreting offsets.
5. circuit.jsonl tests all subsets of the L23 triple and controls, upstream leave-one-out, Query clamp, bypass ranking, replay, joint recovery and downstream complements. Bypass scores use pooled object responses with the Query clamped. Whole-site interventions can include multiple paths. Complement tests concern induced changes downstream of the Query, not whole-model pruning.

Wait for both archives and verify the final status before releasing the pod. The full archive includes all maps. The compact one excludes only the PT files.

~~~bash
d=$(cat /workspace/results/latest-trace-study.txt)
cat "$d/status.json"
tail -12 /root/trace-study.log
sha256sum "$d-results.zip" "$d-compact.zip"
~~~

If packaging failed after trace_study_complete, repeat without model loading.

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-trace-study.txt)
.venv/bin/python scripts/runpod/report_trace_study.py "$d"
~~~

### Offline analysis for section 42

Extract the full or compact archive into its own directory. From the repository root, set d to that directory or use the original results on the pod. With NumPy and SciPy installed, run the following without reloading Qwen.

~~~bash
d=$(cat /workspace/results/latest-trace-study.txt)
python scripts/runpod/analyze_trace_study.py "$d"
~~~

The script produces receiver_metrics.csv, generation_metrics.csv and incremental.csv when D qualifies. The last file compares exploratory five-fold logistic predictions grouped by world. Bootstrap intervals condition on fixed predictions. Rank metrics use world means of absolute single-site effects. Read signed generation shifts separately. For equal-answer conditions, donor and source labels coincide. The object-probe benchmark is conditional on the readout at L30H21. Set the local path explicitly if using an extracted archive.

## 43. Semantic roles, preterminal replay and within-layer opposition

Prepared for a future run on Qwen3.5-9B. Use section 28 for the offline environment and cached weights. No earlier experiment directory is needed. Stop any resident model before launch. All five experiments run in one process, with a single checkpoint load, one behavioral panel and one fit of the pooled, Same and Future readouts. Packaging runs separately on CPU.

### Launch once on the pod

~~~bash
cd /root/head-jlens-tracing
git pull --ff-only &&
bash -n scripts/runpod/role_study.sh &&
tmux new-session -d -s role-study 'bash scripts/runpod/role_study.sh >/root/role-study.log 2>&1'
tail -F /root/role-study.log
~~~

Ctrl+C stops the log viewer only. In a second terminal, monitor the current working directory and task counts. The counts refer to different interventions per direction, so individual test jobs have different costs.

~~~bash
watch -n 10 '
d=$(cat /workspace/results/latest-role-study.txt)
echo "$d"
cat "$d/status.json"
tail -4 "$d/progress.log"
wc -l "$d"/*.jsonl 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
'
~~~

After behavior.json and plan.json appear, inspect gates and sample counts.

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-role-study.txt)
.venv/bin/python - "$d" <<'PY'
import json, pathlib, sys
p = json.loads((pathlib.Path(sys.argv[1]) / "plan.json").read_bytes())
for name, row in p["stats"].items():
    print(name, row["correct"], "/", row["n"], "PASS" if row["passed"] else "FAIL")
print("Worlds per analysis", {k:len(v) for k,v in p["worlds"].items()})
PY
~~~

### Design and output

The main question is whether named concept responses explain what changes in a component. Discovery ranking is secondary. Use 3,200 prompts, 32 development and 128 fresh test worlds per condition, both directions, deterministic generation and no explicit thinking. A family requires at least 80% both-correct test pairs. Only solved pairs advance. The intensive samples use up to 32 worlds each. Matched analyses intersect eligible worlds before sampling. The D sample is chosen independently of R success. Check plan.json for actual groups and test jobs, selection.json for development-only fits, and basis.pt for the empirical axes. Missing eligibility can skip individual tests. A skipped test has no effect estimate.

1. **Preterminal validation.** boundary.jsonl compares joint upstream donor intervention with all-position reset and replay, stopping the selected set at L23, L27, L29 or including MLP31. The rest of the model continues to run. Compare each boundary with layer-matched heads, MLP31 alone and the historical group. The all-sites control retains MLP31. replicate.jsonl measures every nonempty reset subset and joint replay under the L19H11 Query swap for the intended triple L23H0/H9/H6, the historical mixed group L23H0/L23H6/L27H1 and both control groups. Their masks use least significant bit first. Check replicate_paired.csv for the direct comparison.
2. **Semantic versus causal subspaces.** spaces.jsonl uses the intended L23 triple. Apply or subtract signed doses -1, 0.5, 1 and 1.5 of the Query-induced change projected onto each tested space. Clean and Query provide zero-dose references. Compare the object contrast, complement, centered eight-object span, color contrast, natural difference, gradient and rank-at-most-four SVD bases fitted on development F and E suffix differences. norms.csv records displacement energy and BF16 rounding. Random controls match each token and head norm. Full-norm rescaling and extrapolation can move off distribution. remap.jsonl transfers D edits to aligned R with two new colors. The R Query is a positive control.
3. **Position dependence.** position.jsonl moves a neutral sentence from before to after the same question in two length conditions. Inspect actual name offsets in plan.locations. Compare the queried name, old offset -14, Query position, other question tokens and all positions for L15H1 and L17H5. Include layer controls and clean Query clamps. position_paired.csv reports the back minus front change in the gap between the anchor and comparison position. Moving text may affect context as well as distance.
4. **Semantic interpretation.** G, F and E change the locker, object and color respectively. Use the same oriented alternatives from the corresponding D world for every field, including unchanged fields. features.jsonl records natural changes for G/F/E and induced Query changes for D, at the Query and final token, for all 16 L23 heads. Columns are three signed letter/object/color responses per pooled, Same and Future lens, followed by activation difference norm, absolute gradient attribution and centered QK change. roles.csv is the direct interpretation check. identification.csv tests three-way classification by standardized nearest development centroids on held-out worlds. Start with the fixed L23H0/H9/H6 group (frozen) and compare single-channel controls with single-channel object scores. The all variant supplies all three lens axes. This test predicts which field changed in a controlled pair. It cannot establish causal use or exclude sensitivity to fact location. matched.jsonl measures single-position clean restoration for every head and development top 1 and 3 at identical positions. Gradient attribution uses the D color contrast. Report it as answer informed.
5. **Opposition.** opposition.jsonl tests individual and joint clean resets, replay and dose changes for L23H14/H15 and L23H2/H3 controls in C (same answer) and D (changed answer). L30H21 and L27H6 are measured along pooled, Same, Future and natural donor displacement axes at the final prompt token. opposition_paired.csv reports opposite signs, the prespecified negative/positive order and joint minus summed individual attenuation. Parallel heads cannot directly respond to each other's same-layer writes. Opposite signs alone do not establish Hydra recovery.

CSV attenuation uses the stage-specific reference minus the edited response. Reference jobs are joint for boundary, native_query for remap, query_swap for position and query for the remaining generated tests. Restore and replay counts are conditional on reference donor hits. Use answer retention for C, where both answers coincide and the margin uses a foil. The paired summaries require valid same-batch clean rows. Percentile intervals resample worlds with fixed candidate selections. Raw JSONL files retain clean failures.

### Verify and save

Wait for role_study_complete, check SKIPPED messages and wait for Report ready and the SHA-256 line. Copy the ZIP off the pod before releasing storage.

~~~bash
d=$(cat /workspace/results/latest-role-study.txt)
cat "$d/status.json"
tail -15 /root/role-study.log
sha256sum "$d-results.zip"
~~~

If only the report failed after role_study_complete, rebuild it without loading the checkpoint.

~~~bash
cd /root/head-jlens-tracing
d=$(cat /workspace/results/latest-role-study.txt)
.venv/bin/python scripts/runpod/report_role_study.py "$d" &&
sha256sum "$d-results.zip"
~~~

## 44. L23 blind identification, structural controls and attention decomposition

Use the existing offline Qwen3.5-9B environment, verified three-hop manifest and fitting corpus from section 43. One process loads the checkpoint once. Start only on an idle GPU.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds identification 'bash scripts/runpod/identification.sh >/root/identification.log 2>&1'
```

In a separate shell:

```bash
d=$(cat /workspace/results/latest-identification.txt)
echo "$d"
cat "$d/status.json"
tail -F /root/identification.log
```

After Ctrl+C, check the gate, individual records and archive:

```bash
d=$(cat /workspace/results/latest-identification.txt)
python -c 'import json,sys; print(json.load(open(sys.argv[1]))["stats"])' "$d/behavior.json"
wc -l "$d"/*.jsonl
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

Expect 3,744 generated prompts, 4 x 17 VJP progress messages, variable eligible pair counts, then up to 64 directional mechanism jobs. A family must reach 80% fully correct pairs in its split. Natural differences are computed once per pair since reversing negates the scores and swaps endpoints. The original 256 panel excludes missing-endpoint pairs from accuracy. Use the union and 1024 panels for complete coverage. The 20-word task panel is a restricted comparison. Development SD uses standard prompts. Relevance effects require both queries in the same world. The final token readout and all-position replay are distinct tests.

Summary keys give stratification. Mean and percentile intervals use worlds as clusters. Identity columns are endpoint top-1, top-5, MRR and joint exact match. Structure gives accuracy and signed target contrast. Relevance gives the paired relevant minus irrelevant contrast. Mechanism gives donor margin shift, attenuation relative to the Query edit, donor hit and source hit. Conditional rows restrict the last two metrics to Query switches. Inspect individual token ranks in attention.jsonl and mechanism.jsonl. The automatic ZIP omits maps.pt and responses.pt, which remain on the volume. To regenerate a missing archive after identification_complete, run `.venv/bin/python scripts/runpod/report_identification.py "$d"` from the repository. Existing ZIPs are protected.

## 45. Color-source binding, Query mediation and letter versus digit controls

Use the prepared offline Qwen3.5-9B environment, checkpoint manifest and corpus from sections 43–44. Start once on an idle GPU. One process loads the model and fits pooled maps shared by all three experiments.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds binding 'bash scripts/runpod/binding.sh >/root/binding.log 2>&1'
```

Follow the run from another shell. Ctrl+C stops tail only.

```bash
tail -F /root/binding.log
```

```bash
watch -n 5 '
d=$(cat /workspace/results/latest-binding.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Expect 1,312 generated prompts, four pooled VJP texts, then dev (up to 32 pairs), test (64), lex (288) and edits (144). Dev and test run both directions. Per-family, per-split eligibility requires at least 80% fully correct pairs. Only correct pairs enter the analysis. Compare the same world IDs across conditions. Check actual coverage in design.json. No previous run artifacts are needed.

```bash
d=$(cat /workspace/results/latest-binding.txt)
cat "$d/design.json" | head -80
cat "$d/selection.json"
tail -5 /root/binding.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

Wait for binding_complete, Archive verified and SHA-256. The script saves raw JSONL records, behavior, geometry, selection and summary in the ZIP. To rebuild a missing archive after the stage completes, run `.venv/bin/python scripts/runpod/report_binding.py "$d"` in the repository. Existing ZIPs are protected.

- writers records signed Head J-lens and MLP scores, residual changes, isolated QK effects and reconstruction diagnostics. Head order is H0/H9/H6. Top four per discovery criterion freeze on dev using the H0 boundary logit contrast or a signed semantic score. Low-score controls use the same head layer where possible or another MLP.
- routes records post-RoPE donor minus source logit changes per head and destination. effects replays each isolated path at the L23 head outputs from assistant boundary through the end of prefill. patch changes upstream components with intervening computation enabled. Positive shifts favor the donor. Restore shifts are relative to the changed background.
- lexical compares object and initial ranks for two readouts and four head selections in 1,024 candidates. spelling is a separate changed-answer causal test. In collision trials the initial difference is zero by definition. Inspect geometry.json for embedding, unembedding, residual, direct and head-map similarities.
- summary uses 2,000 world bootstrap draws. Lexical and paired columns are joint accuracy, endpoint top-1, top-5, initial top-1, signed object and initial scores. Paired differences use digit minus letter trials on shared worlds. Effects and spelling give margin shift, donor and source hits, reference Query shift and hit. The Query reference is clean for source and spelling. Patch columns give margin shift, alignment, donor and source hits.

For short paths with too few disjoint MLPs, compare the *_matched subset with *_low whenever present. Keep the full discovery group as a separate estimate. The replacement run binding-9b-20261226T093238Z uses /root/binding-retry.log instead of /root/binding.log. The latest-binding.txt pointer and progress.log work unchanged.

## 46. Relay study — five experiments, one Qwen3.5-9B load

Use the verified offline model, manifest and fitting corpus from the previous sections on a free A40. On a rebuilt container with the persistent /workspace volume, if the repository or venv is absent:

```bash
cd /root
test -d head-jlens-tracing/.git || git clone https://github.com/AndreyMymrin/head-jlens-tracing.git
cd /root/head-jlens-tracing
export PIP_CACHE_DIR=/root/.cache/pip
bash scripts/runpod/setup.sh
.venv/bin/python -m pip install --no-cache-dir transformers==5.27.0 pyarrow scipy 'jlens @ git+https://github.com/anthropics/jacobian-lens.git@581d398613e5602a5af361e1c34d3a92ea82ba8e'
.venv/bin/python -m pip check
```

Launch once. Each invocation creates a new directory. A running session named relay prevents duplicate launches.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds relay 'bash scripts/runpod/relay.sh >/root/relay.log 2>&1'
```

Monitor from a separate terminal. Ctrl+C stops tail or watch without interrupting tmux.

```bash
tail -F /root/relay.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-relay.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -4 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Expect 640 generated prompts, 4 fitting texts, up to 16 dev and 24 test worlds. All four paired conditions must pass 80% by split. Only worlds with all four generations correct enter interventions. The first 8 test worlds are much slower (1,590 importance records per world). Receiver tests continue through world 12. Other interventions continue through the last world. The first two stages of a test world can take minutes. Check JSONL line counts before diagnosing a stall.

```bash
d=$(cat /workspace/results/latest-relay.txt)
head -50 "$d/design.json"
tail -6 /root/relay.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

Wait for relay_complete, Archive verified and the SHA-256 line. If only reporting failed, inspect the traceback and run `.venv/bin/python scripts/runpod/report_relay.py "$d"` from the repository after fixing the report. The reporter checks coverage and refuses to overwrite an existing archive.

### Output guide

- design.json stores the sample, arm ordering, feature names and scan ordering. frozen.json stores development selections. directions.pt holds unit-gradient averages from development.
- screen and importance give component features and isolated versus native changes in first-token margin. ranking.json compares signed and absolute scores with Spearman correlations and top 1/5/10/25% budgets. Matched differences use disjoint same-layer heads nearest in development write norm. MLPs have no same-layer MLP controls and are excluded from these paired differences.
- geometry and directions measure semantic, local and development-based VJPs, projection, removal and rescaling. The receiver is L23H0 at the assistant boundary.
- factorial and interaction compare 5 x 5 induced post-RoPE Q/K mixtures and other four-corner edits. Induced indices 0–4 correspond to doses 0, .25, .5, .75, 1. Other variants use indices 0 and 1. The double swap is evaluated against the source color.
- mediation, neural, neurons, groups and omega test restoration and replay. Row 0 restores clean on an edited background, row 1 replays on clean. Omega arrays are pooled/same/future by object/color by position.
- opposition, natural, recovery_scan and global measure dose effects, controls and downstream changes. Scan arrays use design.scan by suffix position by object/color. Filter to later layers for causal interpretation and report L31 separately. Natural uses the reverse question as baseline.
- summary.json reports eligible mean shifts, donor hits, source hits and L23H0 boundary QK change with percentile intervals. Preserve all JSONL files for paired analysis. The generation-free exhaustive benchmark uses logits only.

## 47. Flow — circuit completion, permutations, directional transfer, sparsity and compensation

Use the A40 offline setup in section 46 with the same verified Qwen3.5-9B cache, model manifest and corpus. One Python process owns the model throughout. The loader verifies the checkpoint before allocating GPU memory. Use a new shell on the pod. Start once only.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds flow 'bash scripts/runpod/flow.sh >/root/flow.log 2>&1'
```

Follow the run without attaching to tmux. Stopping tail or watch with Ctrl+C leaves the experiment running.

```bash
tail -F /root/flow.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-flow.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Expect 640 core generations, 2,592 family generations, four VJP fitting texts, up to 16 development worlds and 24 test worlds. Development starts with four slower 896-head ablation screens. Interventions run by world, so status cycles between completion_subsets, integrated (first 12), opposition and sparse (up to eight aligned worlds). Binding runs last on qualified families. See families.json for skipped panels. The process writes each journal row immediately. A new launch starts from scratch.

- completion and routing pair native upstream edits with isolated Q/K combinations. For synthetic output replacements read post-edit QK and attention in routing, not the generic pre-injection QK fields in completion. Use the four corners per world, requiring both single switches and source recovery under the double edit.
- binding/behavior.json stores original prompts. families.json is the gate for this experiment. Score binding.jsonl using success and expected for all 18 cells. Generic hit compares only with the second color. Permutations map each color position to an object index.
- quadrature compares endpoint differences with first-order and midpoint-integral predictions. integrated reports interventions on five sites. dev.pt contains the development vectors. Local and integral projections use the test contrast.
- subsets uses bit order H0, H9, H6. sparse contains real four-prompt generations after masking all prefill positions. Decode steps and MLPs remain intact. Group by world and mode before computing strict accuracy. frozen.json records rankings and donor IDs.
- opposition and reverse contain generated outcomes. scan and reverse_scan contain semantic responses at all components in design.scan order. Separate L31. Reverse uses the alternative question as its baseline.

Check the completed archive before stopping the pod. Wait for flow_complete, Archive verified and the checksum.

```bash
d=$(cat /workspace/results/latest-flow.txt)
tail -18 /root/flow.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

If only reporting failed after flow_complete, correct the reporter and run `.venv/bin/python scripts/runpod/report_flow.py "$d"` from the repository. It validates coverage before creating a new archive and refuses to overwrite an existing ZIP.

## 48. Prospective validation of the Flow circuit

Use section 46 to prepare a fresh container with the verified offline snapshot, manifest and corpus. Keep the A40 free. Launch once from a pod shell. One Python process loads Qwen3.5-9B for all five studies.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds prospective 'bash scripts/runpod/prospective.sh >/root/prospective.log 2>&1'
```

Follow from a second terminal. Ctrl+C leaves tmux running.

```bash
tail -F /root/prospective.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-prospective.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Loading includes snapshot checks before VRAM allocation. Expect 1,024 core generations, four fitting texts with 256 concepts, 1,920 benchmark generations, development selection and 96 test worlds. The first four development worlds include 1,590 importance rows each. The first 32 test worlds include all intervention panels. Later worlds run replication, subsets and controls. Large scan journals may take time to compress. No resume. Wait for prospective_complete, Archive verified and SHA-256.

```bash
d=$(cat /workspace/results/latest-prospective.txt)
tail -8 /root/prospective.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

The ZIP contains the run directory. Inspect design.json, frozen.json, words.json, benchmark/behavior.json and decode.jsonl. For attention plus identity, map attention entries to items or colors in list order and sum repeated colors. In completion compare native_q4_k64 against native_clean_clean and both single arms. Use routing for reconstructed attention. For reverse interventions, read adapt1 with the opposite margin sign. See experiments_history.md for endpoint definitions.

## 49. Selectivity and backup circuits

Use section 46 for a rebuilt A40 container with the persistent checkpoint, manifest and fitting corpus. Start once. The one process owns Qwen3.5-9B across all studies. Each launch creates a fresh run.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds selectivity 'bash scripts/runpod/selectivity.sh >/root/selectivity.log 2>&1'
```

Monitor in another shell. Stop tail or watch with Ctrl+C.

```bash
tail -F /root/selectivity.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-selectivity.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Loading verifies the snapshot before GPU allocation. Expect 864 generations, four fitting texts, development selection and evaluation by qualified task. Inspect design.json for passed tasks and paired row IDs. behavior.json contains all gate counts and raw prompts. frozen.json holds development orderings. First 16 color worlds include 768 backup rows each. Slow progress here is expected. No resume.

- dual contains fixed and rediscovered sites in the mode name. Compare matched world IDs across questions. Response columns follow intermediate, color and requested answer, with the final position for L30 and boundary elsewhere.
- tokens stores source indices, attention, signed object/color contributions and reconstruction error. sources records causal edits.
- calibration stores 49 points per query direction. matched contains available dose interventions and direct controls. Check realized semantic scores and common support before comparing clamps.
- masks maps bit indices for backup. Rows use group, mask, operation and triple-block flag. Donor ID is in donor.json.
- rank, domain and transport contain cross-domain screen, patch and integrated results. Use fresh locker and historical factual tasks separately. Factual data are reused.

Wait for selectivity_complete, Archive verified and the checksum.

```bash
d=$(cat /workspace/results/latest-selectivity.txt)
tail -10 /root/selectivity.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

## 50. Donor-free steering, group budgets and L27H4

Use the offline environment from section 46. One Qwen3.5-9B process on A40. Start once in a pod shell.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds steering 'bash scripts/runpod/steering.sh >/root/steering.log 2>&1'
```

Follow from another shell. Ctrl+C stops monitoring only.

```bash
tail -F /root/steering.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-steering.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Expect snapshot verification before GPU allocation, 1,536 generations, four VJP fitting texts and development selection. Check design.json for actual qualified sample sizes and frozen.json for scale and orders. H4 runs first, with extra upstream interventions for worlds 1–16. Steering then runs by paired world across all three tasks. No resume.

- h4 stores reconstructed attention and per-source signed object/color contributions on intact and blocked backgrounds. backup mix labels contain background and bitmask with bits Q=1, K=2, V=4 and gate=8. Set bits take the other background. upstream uses the same background convention. Use response.L27H4 for H4 changes. Use h4 attention for the two intact computations, not as a measurement of mixed states.
- single and multi store requested task margin, all three margins, generated text, donor hit, source correctness and sum of squared changes from clean head outputs. total divides each head dose by sqrt(k), each uses full per-head dose. Later head replacements may overwrite propagated effects. Natural and projection modes use donor activations as references only. Novel panels omit unavailable supervised object directions.
- Wait for steering_complete, Archive verified and the SHA-256 line. The ZIP contains the run directory.

```bash
d=$(cat /workspace/results/latest-steering.txt)
tail -10 /root/steering.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

## 51. Circuit audit (experiments 1, 3, 4 and 5)

Use the offline environment in section 46. One A40 process loads Qwen3.5-9B once. Start once from a pod shell. No resume.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds circuit_audit 'bash scripts/runpod/circuit_audit.sh >/root/circuit_audit.log 2>&1'
```

Monitor from a separate shell. Ctrl+C only stops monitoring.

```bash
tail -F /root/circuit_audit.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-circuit_audit.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Expect snapshot verification before GPU allocation, structural checks, behavioral gates, four VJP texts, development, mechanism (64 worlds, experiments 3 and 4), transfer (32 worlds with two mappings, experiment 1), then sparse panels (up to 24 worlds each, experiment 5). See design.json for gate counts and selected worlds and frozen.json for head lists and scale. Factual and paraphrase panels are conditional on qualification. Wait for circuit_audit_complete, Archive verified and the checksum before copying.

```bash
d=$(cat /workspace/results/latest-circuit_audit.txt)
tail -10 /root/circuit_audit.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

- transfer.jsonl stores responses at L23H0 and L27H4 at the boundary and L30H21 at the final input token. Compare only downstream readouts for each intervention. Color and answer entries duplicate each other. Group rows can overwrite changes at later sites.
- mediation.jsonl and damage.jsonl contain raw, clamped and factor-specific effects. Compare shifts relative to the appropriate background. factors.jsonl stores Q/K/V/gate change norms, H4 reconstruction errors and per-suffix-token H4 score changes.
- sparse.jsonl records full generated answers, eligibility, alternative margin shifts and final-position intermediate/answer score pairs (edited, clean) at H4, L30H21 and MLP31. Head masks apply to prefill only. Retain and remove are complementary. MLPs remain active. Report clean batch failures separately.

## 52. Signed response, damage matching and semantic edges

Start once in the offline environment from section 46. The three experiments share one Qwen3.5-9B load, one behavioral gate and the same fitted readouts. No resume.

```bash
cd /root/head-jlens-tracing
git pull --ff-only && tmux new-session -ds signed_response 'bash scripts/runpod/signed_response.sh >/root/signed_response.log 2>&1'
```

In another shell, Ctrl+C stops monitoring only.

```bash
tail -F /root/signed_response.log
```

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-signed_response.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -4 "$d/progress.log"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Expect loading and structural checks, 960 behavioral prompts, four VJP texts, calibration and discovery (up to 20 worlds each), response (experiments 1 and 2, up to 64 worlds), then edges (experiment 3, up to 32 worlds with four paired contrasts each). The progress index marks the start of a world. After discovery, inspect the frozen development choices.

```bash
d=$(cat /workspace/results/latest-signed_response.txt)
cd /root/head-jlens-tracing
.venv/bin/python - "$d" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
design = json.loads((root / "design.json").read_text())
frozen = json.loads((root / "frozen.json").read_text())
print("Grid", design["grid"])
for method, dose in frozen["doses"].items():
    values = frozen["averages"][method]
    print(method, "dose", round(dose, 4), "peak development damage", round(max(values), 3))
for name, sender in frozen["senders"].items():
    print(name, "scale", sender["scale"], "receivers", sender["receivers"])
print("Expected rows")
print("curves", 88 * len(design["test"]))
print("matched", 2 * len(design["test"]) * sum(len(set(design["grid"] + [a])) for a in frozen["doses"].values()))
print("edges", 24 * len(design["edges"]) * sum(len(v["receivers"]) for v in frozen["senders"].values()))
PY
```

- design.json records gate results and sample IDs. calibration.jsonl contains development shifts under H4 clamp. frozen.json stores selected doses, sender scales, winners and mean central differences in downstream layer order (heads then MLP, starting with the sender layer MLP), position order boundary/final, concept order object/color.
- curves.jsonl and matched.jsonl use fixed=true for clean L27H4 suffix clamp. Subtract the appropriate zero-dose baseline within world and clamp condition. Compare primary doses on test and report realized damage. Additional grid measurements are exploratory. A nearest dose can miss the target.
- edges.jsonl records free, receiver clamp and neighboring component control. Position 0 is the boundary, 1 the last input token. Read sender_score and receiver_score as changes from the same batch clean control. The response vectors in all journals use color, object, locker order and span boundary through last input. Edges log only L30H21 in response. q and gate are L27H4 suffix change norms (normalized query before RoPE and sigmoid gate). Check eligible and group by world before aggregation.

Wait for signed_response_complete, Archive verified and SHA-256.

```bash
d=$(cat /workspace/results/latest-signed_response.txt)
tail -10 /root/signed_response.log
ls -lh "$d-results.zip"
python -m zipfile -t "$d-results.zip"
sha256sum "$d-results.zip"
```

## 53. Thesis review replication

Use section 52's offline A40 environment. Allow one process to finish both stages.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
nohup bash scripts/runpod/review_pair.sh >/root/review_pair.log 2>&1 </dev/null &
tail -f /root/review_pair.log
```

Monitor in another terminal.

```bash
d=$(cat /workspace/results/latest-review_pair.txt)
cat "$d/status.json"
wc -l "$d"/*.jsonl
tail -5 "$d/progress.log"
cat "$d/checkpoint.json" 2>/dev/null
```

Check behavior.json per template before comparing. A template needs 80% fully correct pairs. Each qualifying scene contributes nine doses and six modes. Use complete stable scenes and pair templates by world for contrasts. The intervention is unchanged across templates. The random layer-27 head is drawn once per scene excluding H4. Q and gate restoration patch raw Q projection channels on the suffix before normalization and sigmoid. Fixed restores the entire clean H4 write.

The second stage recomputes a coordinate reference on the same prefixes as the Hadamard estimates (32 positions, 32 post-mixer anchors, blue minus red and key minus coin). Track 4/16/64/256/1000 training texts and nested 1/2/4/8/16/32 probes. Future uses an extra pooled VJP. Checkpoint elapsed includes audits and generation, not standalone speed. Agreement uses a separate fixed-length color edit on L23H0 over up to 32 original scenes with red or blue answers. Compare against the exact edit and clean output. Run after review_pair_complete and Archive verified on a machine with pandas, numpy and matplotlib.

```bash
python scripts/runpod/report_review_pair.py "$d"
```

## 54. Circuit mediation, semantic specificity and dense dose response

Same A40 environment as section 53. No previous result files required beyond the offline model, manifest and corpus. Launch once, with the GPU free.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q tests/test_review_circuit.py tests/test_review_pair.py
nohup bash scripts/runpod/review_circuit.sh >/root/review_circuit.log 2>&1 </dev/null &
tail -f /root/review_circuit.log
```

Monitor from another terminal. The index indicates the start of a world. Development calibration runs under fit.

```bash
watch -n 10 '
d=$(cat /workspace/results/latest-review_circuit.txt)
echo "$d"
cat "$d/status.json"
wc -l "$d"/*.jsonl 2>/dev/null
tail -5 /root/review_circuit.log
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
'
```

Wait for review_circuit_complete, Archive verified and SHA-256. Expect 6912 mediation, 4608 specificity, 2560 challenge and 16896 dense records. On the analysis machine with numpy, pandas and matplotlib, pass the extracted directory to:

```bash
python scripts/runpod/report_review_circuit.py results/review_circuit-9b-YYYYMMDDTHHMMSSZ
```

The report uses jointly stable scenes, paired world bootstraps and pointwise intervals. Each response is a batch-clean difference at the boundary and final input. The named head score is a color contrast. Suffixes _j and _direct store the full fitted vocabulary in design.json order. Validate actual challenge overlap before drawing specificity conclusions. Consult the history for planned contrasts.

Use cba90e8 or later. Fixed batches have 24 intervention slots with clean padding plus one clean reference. Check that the response for a clamped head is zero at the clamped position. Exclude the earlier variable-batch pilot.

## 55. Transfer, late mediation and source–target interchange

Use the verified 9B snapshot, corpus and manifest from section 54. Run once per new directory. The script loads the model once and archives all stages.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
tmux new-session -d -s transfer "bash scripts/runpod/review_transfer.sh > /root/transfer.log 2>&1"
tail -f /root/transfer.log
```

From another terminal:

```bash
d=$(cat /workspace/results/latest-review_transfer.txt)
cat "$d/status.json"
wc -l "$d"/*.jsonl
ls -lh "$d-results.zip"
```

Wait for review_transfer_complete and Archive verified. Inspect behavior.json and design.json for qualification and paired coverage before comparing conditions. A failed fiction gate leaves real tests enabled. Read counts.json for expected row counts. The two directions share a world and must stay together during bootstrap resampling.

For an isolated environment check before starting the expensive weight verification:

```bash
.venv/bin/python -c 'from transformers import Qwen3_5ForCausalLM; import torch,jlens; assert torch.cuda.is_available()'
```

Keep system torchvision out of the environment if its build targets another PyTorch version. After extraction run the following with pandas and NumPy installed.

```bash
python scripts/runpod/report_review_transfer.py "$d"
```

The report uses 5,000 paired world bootstrap draws. For transfer it subtracts random, for interchange it subtracts sham. Positive distributed attenuation means restoring the group reduced the fixed-minus-free effect. Intervals are pointwise.

## 56. Five interchange experiments with a single model load

Use the isolated 9B environment and verified inputs from sections 54–55. Run once in a fresh tmux session.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
.venv/bin/python -c 'from transformers import Qwen3_5ForCausalLM; import torch,jlens; assert torch.cuda.is_available()'
tmux new-session -d -s axes "bash scripts/runpod/review_axes.sh > /root/axes.log 2>&1"
tail -f /root/axes.log
```

In another terminal:

```bash
d=$(cat /workspace/results/latest-review_axes.txt)
watch -n 5 "cat $d/status.json; echo; wc -l $d/*.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
```

Wait for review_axes_complete and Archive verified. Verification of the snapshot may take several minutes before GPU allocation. Check the gates in behavior.json. Optional forms below 80% are skipped. The color dev and test gates are required. Selection and coverage are saved in design.json. Check the archive and download before terminating the pod.

```bash
d=$(cat /workspace/results/latest-review_axes.txt)
cat "$d/counts.json"
sha256sum "$d-results.zip"
```

After extraction, run with pandas and NumPy:

```bash
python scripts/runpod/report_review_axes.py "$d" > "$d-audit.txt"
```

Files benchmark, intermediate, positions, generalization and trace are JSONL. Position masks use bits 1/2/4 for the first, interior and final suffix positions. Head masks use 1/2/4 for H0/H9/H6 at L23. Rates are fractions. The report averages directions per scene before resampling, excludes unstable batch-clean worlds within form and stage and uses pointwise intervals. Intersect eligible worlds explicitly before comparing forms.

## 57. Circuit replay, semantic restoration and early counterfactual search

Use the isolated environment and verified 9B inputs from sections 54–56. One process loads the model once, checks behavior, fits the lens, screens early components and runs all three tests. Start only once per run.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
.venv/bin/python -c 'from transformers import Qwen3_5ForCausalLM; import torch,jlens; assert torch.cuda.is_available()'
tmux new-session -d -s paths "bash scripts/runpod/review_paths.sh > /root/paths.log 2>&1"
tail -f /root/paths.log
```

Another terminal can follow the status, record counts and GPU load. Snapshot verification can occupy several minutes before allocation.

```bash
d=$(cat /workspace/results/latest-review_paths.txt)
echo "$d"
watch -n 5 "cat $d/status.json; echo; wc -l $d/*.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
```

Wait for review_paths_complete and Archive verified. The script writes a sibling zip including behavior, protocol, design, development screen, replay, semantic and early logs. The first three record counts are screen = development worlds, replay = 76 per test world, semantic = 80 per test world. Early counts depend on overlap between frozen candidate lists.

```bash
d=$(cat /workspace/results/latest-review_paths.txt)
cat "$d/counts.json"
sha256sum "$d-results.zip"
```

After downloading and extracting, set d to the extracted run directory and use pandas and NumPy.

```bash
python scripts/runpod/report_review_paths.py "$d" > "$d-audit.txt"
```

Review batch-clean exclusions by experiment. Pointwise 95% intervals resample worlds 5,000 times. For early search, compare paired outcomes on paint and contents. New/new is compatible with locker or name transfer, new/old with object transfer and old/old with stale answer copying. Do not infer a unique representation from generation alone.

### Reusing a complete development screen after a test-stage interruption

If all development screens and design.json are present, a fresh run can reuse them. This reloads the model, repeats behavior and lens fitting and starts test from zero. It never appends to a failed run. Use only the same screening code and settings. A mismatch in protocol, behavioral data, screen coverage or selected design aborts the reuse.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
previous=/workspace/results/review_paths-9b-20270102T124245Z
tmux new-session -d -s paths_retry "PATHS_SCREEN_RUN=$previous bash scripts/runpod/review_paths.sh > /root/paths_retry.log 2>&1"
tail -f /root/paths_retry.log
```

The same latest-review_paths.txt pointer and progress commands apply. The new archive includes the reused screen and screen_source.json.

## 58. Early routing and downstream semantic benchmarks

Use the isolated Qwen3.5-9B environment and verified data from sections 54–56. The five experiments share one model load. Start only once.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
.venv/bin/python -c 'from transformers import Qwen3_5ForCausalLM; import torch,jlens; assert torch.cuda.is_available()'
tmux new-session -d -s links "bash scripts/runpod/review_links.sh > /root/links.log 2>&1"
tail -f /root/links.log
```

From a second terminal:

```bash
d=$(cat /workspace/results/latest-review_links.txt)
echo "$d"
watch -n 5 "cat $d/status.json; echo; wc -l $d/*.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
```

After snapshot verification, structural checks, behavioral gates, VJP fitting and development baselines, each world runs all tests. Per completed world expect 21 identity, 54 position, 90 factors, 504 directions, 108 bridge and 50 restoration rows. See design.json for the shared sample. Wait for review_links_complete and Archive verified.

```bash
d=$(cat /workspace/results/latest-review_links.txt)
cat "$d/counts.json"
sha256sum "$d-results.zip"
.venv/bin/python scripts/runpod/report_review_links.py "$d" > "$d-audit.txt"
```

The audit uses pandas and NumPy. Retain the sibling ZIP before pod termination. A matched-budget intervention can exceed a natural projection and is a sensitivity test. Use natural and equal budgets separately. Early projections use labels from the original pair. In bridge, new color restoration is diagnostic and knows the remapped label. In restoration the original and new donor coincide.

## 59. Early routing and delayed disclosure

Use the isolated environment and the verified Qwen3.5-9B snapshot, manifest and corpus from sections 54-56. One process runs all five tests. Do not launch a second copy while monitoring.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
tmux new-session -d -s prefix "bash scripts/runpod/review_prefix.sh > /root/prefix.log 2>&1"
tail -f /root/prefix.log
```

Monitor from another SSH terminal. Stopping tail or watch leaves tmux running.

```bash
d=$(cat /workspace/results/latest-review_prefix.txt)
echo "$d"
watch -n 5 "cat $d/status.json; echo; wc -l $d/*.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
```

Expect snapshot verification, model loading, structural checks, 1,792 behavioral generations, one shared VJP fit and two panels. Check design.json for eligible forms and matched worlds. A form needs 80% fully correct pairs. A panel requires its reference form and at least 24 jointly solved aligned worlds. Failed forms are omitted. A completed process can therefore have missing experiments. Inspect counts.json for zero counts and check both same-color arms.

- Standard panel runs routing, edges and invariant. Per scene expect 46 edges rows, 36 base and 33 same-color invariant rows. Routing depends on suffix length.
- Delayed panel runs disclosure and continuation. Expect 10 disclosure and 20 continuation rows per form per scene, with 16 continuation rows for tie. With five forms this gives 50 and 96 rows per scene.

Wait for review_prefix_complete and Archive verified. Keep the ZIP and hash before terminating the pod. The optional audit uses pandas and NumPy and writes outside the archive.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
d=$(cat /workspace/results/latest-review_prefix.txt)
cat "$d/counts.json"
sha256sum "$d-results.zip"
.venv/bin/python scripts/runpod/report_review_prefix.py "$d" > "$d-audit.txt"
head -n 8 "$d-audit.txt"
```

For the 2027-01-02 retry review_prefix-9b-20270102T175218Z use `tail -f /root/prefix-retry.log`. The first log belongs to an aborted reconstruction check.

## 60. Query mediation, serial replay and delayed global discovery

Use the isolated Qwen3.5-9B environment and verified manifest, weights and corpus from sections 54-56. Start one session only. One model load serves all five experiments.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
tmux new-session -d -s qstudy "bash scripts/runpod/review_query.sh > /root/qstudy.log 2>&1"
tail -f /root/qstudy.log
```

Monitor in a second terminal. Ctrl+C stops the viewer only.

```bash
d=$(cat /workspace/results/latest-review_query.txt)
echo "$d"
watch -n 5 "cat $d/status.json; echo; wc -l $d/*.jsonl 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"
```

Expect snapshot verification, one BF16 model load, structural checks, 1,536 behavioral generations, VJP fit and development Query means. All seven split/form gates must reach 80% both-correct. The test intersection must include 40-64 worlds. The query stage processes experiments 1-4 together on each test scene. Experiment 5 then scans eight development scenes, saves frozen.json and validates those sites on the test split. The earlier test diagnostics are never input to ranking.

| Journal | Rows per test world | At 64 test worlds |
| --- | ---: | ---: |
| mediation | 132 | 8,448 |
| serial | 48 | 3,072 |
| semantic | 14 | 896 |
| qlens | 123 | 7,872 |
| screen | 5,568 per development world | 44,544 |
| global_test | 92 | 5,888 |

Wait for review_query_complete and Archive verified. Check the sibling ZIP and audit before terminating the pod. Keep the ZIP and hash. No model load is required for the audit.

```bash
cd /root/head-jlens-tracing
git pull --ff-only
d=$(cat /workspace/results/latest-review_query.txt)
cat "$d/counts.json" "$d/frozen.json"
sha256sum "$d-results.zip"
.venv/bin/python scripts/runpod/report_review_query.py "$d" > "$d-audit.txt"
grep -E 'unstable|verified|maximum error|Total rows' "$d-audit.txt"
```

The semantic journal stores grouped scaled QK means, attention mass averaged over query positions and the count of visible pairs, in that order. Skip groups with zero visible pairs. Same-color hit is null. Use correct and internal readouts there. For rebind, the name block has an identical token prefix. Later blocks use context-specific donor differences.
