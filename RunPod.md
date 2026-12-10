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

## 5. Frozen-head mechanism experiments

After sections 1–3, run this block from Bash. It uses the same pinned Qwen snapshot, published lens, offline cache and behavioral gate. It can run independently of the replication results ZIP. SciPy supplies the rank correlation statistic.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  py="$PWD/.venv/bin/python"
  "$py" -c 'from scipy.stats import spearmanr' || "$py" -m pip install scipy
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/qwen-mechanism-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-qwen-mechanism.txt
  "$py" -m head_jlens_tracing.experiments.mechanism --run-dir "$run_dir"
)
~~~

In another terminal:

~~~bash
tail -F "$(cat /workspace/results/latest-qwen-mechanism.txt)/progress.log"
~~~

Archive after completion:

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  py=/root/head-jlens-tracing/.venv/bin/python
  run_dir=$(cat /workspace/results/latest-qwen-mechanism.txt)
  cat "$run_dir/status.json"
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~

Expect mechanism_complete on success. Development reuses 80 pilot training families. The 10 replication validation families serve as the behavioral gate. The 14 families untouched by either previous experiment supply 168 directional test contrasts. Average or resample whole families when estimating uncertainty. The primary condition swaps ownership and contents together, holding the correct answer fixed.

- **Locker direction.** On development examples, compute a mean subject-position L27H11 activation per locker. For each test contrast, subtract the recipient centroid from the alternate-locker centroid and normalize. Compare the full donor difference, its projection on this axis, its orthogonal remainder and a random direction matched to the projection norm. Contents-only swaps use the same alternate-locker convention. Read direction.json and effects.jsonl.
- **Attention and values.** At the L31H8 answer boundary, combine clean and source-patched attention probabilities, grouped-query values and the elementwise output gate in all eight combinations. Each row is a reconstructed receiver J-score change. Keep the gate fixed to isolate routing or value changes. Compare all-clean and all-patched endpoints before interpreting interactions. patterns.jsonl aligns both attention patterns with prompt tokens. Read mix_summary.json and mix.jsonl. Reconstruction errors stop the run.
- **Source ranking.** Rank the 16 L27 heads on development families by signed locker selectivity through the head J-lens, the same selectivity by direct logit readout, or the norm of the donor activation difference. On held-out families, patch every head at the same subject position. benchmark.json reports each rule's top head, its receiver effect and Spearman correlation with the observed ranking. Scores address receiver locker readout, not output mediation.

## 6. Projected sender patch and receiver value restoration by token group

Follow sections 1–3, then use this block instead of sections 4–5. The previous run ZIP is optional. The four frozen centroids from its development.json are bundled in configs/experiments/boxes/locker-centroids.json.

~~~bash
(
  set -euo pipefail
  cd /root/head-jlens-tracing
  unset PYTHONPATH
  py="$PWD/.venv/bin/python"
  export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
  export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
  run_dir="/workspace/results/qwen-value-positions-$(date -u +%Y%m%dT%H%M%SZ)"
  printf '%s\n' "$run_dir" | tee /workspace/results/latest-qwen-value-positions.txt
  "$py" -m head_jlens_tracing.experiments.value_positions --run-dir "$run_dir"
)
~~~

Monitor in another terminal:

~~~bash
tail -F "$(cat /workspace/results/latest-qwen-value-positions.txt)/progress.log"
~~~

Verify and archive the completed run:

~~~bash
(
  set -euo pipefail
  unset PYTHONPATH
  py=/root/head-jlens-tracing/.venv/bin/python
  run_dir=$(cat /workspace/results/latest-qwen-value-positions.txt)
  cat "$run_dir/status.json"
  "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
  "$py" -m zipfile -t "${run_dir}-results.zip"
  echo "${run_dir}-results.zip"
)
~~~

The fresh template paraphrases ownership, contents and the question, and shuffles both kinds of fact together within each family. Semantic assignments reuse the established four-locker vocabulary. Passing the generated-answer gate requires 32/40 changed-answer validation pairs. Testing uses 20 separate families, both directions and three swaps (240 contrasts). The double swap is primary.

The sender patch uses only the donor difference projected onto the frozen locker contrast. The receiver readout restores clean value vectors for one token group while keeping the projected run's attention and output gate. All-position restoration measures the total value contribution under these settings. Earlier fact positions precede the sender intervention and are causal negative controls. Read contexts.jsonl for exact token spans, clean and patched scores, and the all-restored endpoint. restorations.jsonl records restored indices and size-matched control indices. Controls match counts before and after the sender position; if a disjoint sample is infeasible, the control may overlap the group. In summary.json, removed is free minus restored receiver score and paired subtracts the control effect. Intervals bootstrap whole families. This measures receiver readout, not generated-answer mediation. Successful runs report value_positions_complete.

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

At the qwen> prompt enter a stage such as value_positions. The first stage loads Qwen. After it returns to the prompt, leave the process running. Copy the printed run directory for monitoring and archiving using section 4. Detach with Ctrl+B then D. After publishing new experiment code, update from a second shell while the worker is idle:

    git -C /root/head-jlens-tracing pull --ff-only origin main
    tmux attach -t qwen

Enter the new experiment module name. Each stage must accept main(argv, session_factory=...) and use the factory for the shared checkpoint. The worker imports project modules afresh; the resident model, tokenizer and original session methods stay live. Restart the worker for runtime, dependency, loader or model implementation changes. Use release to unload the model, or quit to exit. Stopping the pod loses GPU memory.

## 9. Paired templates and individual suffix values in resident mode

Use sections 1–3 and 8 for a fresh worker. If the worker already shows qwen>, leave it idle and update the same checkout from a second shell after publishing the commit:

    git -C /root/head-jlens-tracing pull --ff-only origin main

At the qwen> prompt enter the following stage name and press Enter:

    suffix_templates

Use the exact run directory printed by the worker. From another shell, set run_dir to that path and follow progress:

    tail -F "$run_dir/progress.log"

After the worker returns to qwen>, check and archive from that second shell:

    cat "$run_dir/status.json"
    /root/head-jlens-tracing/.venv/bin/python -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
    /root/head-jlens-tracing/.venv/bin/python -m zipfile -t "${run_dir}-results.zip"

Each of eight prompt cells must pass its own 32/40 validation gate. Cell bits are frame (fact wording, instruction and question/answer scaffolding), question wording, and fact order. Zero selects the old version and one the new version. The 240 matched test contrasts use the previous value-positions scenes and both directions, giving 1,920 cell measurements. templates.jsonl stores raw paired scores. summary.json reports the endpoint difference and each factor's paired effect averaged over the other factors, with family bootstrap intervals. The primary condition is the double swap.

On the all-new template, tokens.jsonl records restoration and insertion for every individual chat_suffix token, adjacent pair and the whole suffix. The final answer-boundary token is excluded. Both interventions hold the projected run's attention and output gate fixed; insertion starts with clean values at all positions. Removed and transferred scores are relative to their respective endpoints. Inspect repeated newline tokens by offset. Intervals for exploratory token comparisons are pointwise. Successful status is suffix_templates_complete.

For optional agent-side pod administration, see the [official Runpod agent setup](https://agents.runpod.io/setup). Its skills and authenticated MCP connection are separate from the Python environment running these experiments.

## 10. Repeat sender and receiver discovery across templates

Use sections 1–3 and 8. When the resident worker is idle at qwen>, update its checkout in a second shell:

    git -C /root/head-jlens-tracing pull --ff-only origin main

At qwen> enter:

    cross_search

Use the printed run directory. In the monitoring shell set run_dir to that path, then:

    tail -F "$run_dir/progress.log"

After the worker returns, check status and archive:

    py=/root/head-jlens-tracing/.venv/bin/python
    cat "$run_dir/status.json"
    "$py" -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
    "$py" -m zipfile -t "${run_dir}-results.zip"

Both endpoints use identical scenes and the paired generated-answer gate. Development uses 60 families, validation 10 and held-out testing 20. Families are disjoint within this run but the underlying assignment vocabulary has appeared in prior research. Discovery and test use the answer-preserving double swap in both directions. Each template independently ranks signed donor-versus-recipient locker selectivity for all 16 heads at each eligible sender layer and token. Layer 31 has no later receiver. Each of the top three sender sites plus the historical sender is patched on development; all heads in all later lens layers at causally reachable positions compete by mean signed locker-score change. Keep the top two receiver sites per sender. These are site rankings; the same head may occur at different positions.

Positions are keyed by semantic span (including the owner or locker identity for each fact) and fractional token offset inside that span. All native positions are scanned. Ranking requires coverage across all development comparisons. Cross-template transfer rounds to the nearest token in the matched span; this is approximate for different wording. Inspect source_position and receiver_position in test.jsonl, including causally_reachable when changed fact order reverses positions.

selection.json freezes the union before test. Both templates evaluate every frozen pair with the full donor head vector. The historical L31H8 answer-boundary readout for every sender permits direct comparison on a common target. summary.json contains family-bootstrap estimates. crossover.json measures the test interaction between template and development winner on that common target; identical winners imply zero interaction by construction. Discovery rankings remain available in sources-*.json and receivers-*.jsonl. Successful status is cross_search_complete.
