# Running head J-lens experiments on RunPod

Use one L40S (48 GB) and a Linux CUDA development image with Python 3.11. Run commands below in Bash. Keep the checkout and virtual environment on the container filesystem under /root. Store downloads, logs and results on the persistent /workspace volume. An editable installation under /workspace previously failed when setuptools tried to write package metadata.

## Get the code

For a new container:

    cd /root
    git clone https://github.com/AndreyMymrin/head-jlens-tracing.git
    cd /root/head-jlens-tracing

For an existing main-branch checkout:

    cd /root/head-jlens-tracing
    git status --short --branch
    git pull --ff-only origin main

If you previously used the detached /root/head-jlens-qwen worktree, use the main checkout above. The replication requires the files introduced in commit 045d3c6 to be available on GitHub. Verify the checkout before paying for a long run:

    git rev-parse --short HEAD
    test -f src/head_jlens_tracing/experiments/replication.py && test -f configs/experiments/boxes/pilot-family-ids.json && echo "Replication files present"

## Set up the environment

Run from the repository root on a new container. The setup script creates .venv, installs CUDA PyTorch and the editable project, and runs preflight. Install the separate J-lens dependency into the same environment.

    unset PYTHONPATH
    export HF_HOME=/workspace/.cache/huggingface
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    mkdir -p "$HF_HOME" /workspace/results
    nvidia-smi
    bash scripts/runpod/setup.sh
    source .venv/bin/activate
    python -m pip install 'transformers>=5.8,<6' 'jlens @ git+https://github.com/anthropics/jacobian-lens.git'
    python -m pip check

For each new shell, restore the environment and check which interpreter and GPU will run the experiment:

    cd /root/head-jlens-tracing
    unset PYTHONPATH
    source .venv/bin/activate
    export HF_HOME=/workspace/.cache/huggingface
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python -c 'import sys, torch, head_jlens_tracing as p; from jlens import JacobianLens, from_hf; print(sys.executable, p.__file__); assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
    python -m head_jlens_tracing.cli preflight --config configs/experiments/boxes/pilot.json --device cuda
    python -m pytest -q
    python -m head_jlens_tracing.experiments.replication --help

Qwen3.5-4B uses a public checkpoint and a matching published head J-lens. No Meta access approval is needed. The experiment generates its own data. To inspect the standalone dataset separately, run:

    python scripts/datasets/generate_boxes.py

## Run the fixed-head replication

This is the next experiment after the completed pilot. Start in the activated shell. Keep the shell open or use a tmux session on the pod. Use a fresh directory name for every invocation and let the program create that directory.

    run_dir="/workspace/results/qwen-replication-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir"
    python -m head_jlens_tracing.experiments.replication --run-dir "$run_dir"

The run first checks generated answers. At least 32 of 40 changed-answer validation pairs must be fully correct. A passing run proceeds to 240 test contrasts with frozen source L27H11 and receiver L31H8. The summary includes the three swap conditions, matched controls and receiver restoration.

## Reproduce the original pilot or run a smoke check

Run one of these alternatives only when needed. The pilot selects a head using training families; the replication above already fixes the head.

    run_dir="/workspace/results/qwen-pilot-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir"
    python -m head_jlens_tracing.experiments.pipeline run --model qwen3.5-4b --run-dir "$run_dir"

For a short environment and generation check:

    run_dir="/workspace/results/qwen-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "$run_dir"
    python -m head_jlens_tracing.experiments.pipeline run --model qwen3.5-4b --smoke --run-dir "$run_dir"

Smoke mode uses one family per split and ends after the behavioral check. Qwen3-8B can also run the behavioral pilot with --model qwen3-8b; the project has no fitted tracing lens for that checkpoint.

## Monitor from a second terminal

Copy the exact directory printed by the first terminal. Shell variables are local to each terminal.

    run_dir="/workspace/results/PASTE-THE-PRINTED-RUN-NAME"
    tail -f "$run_dir/progress.log"

Press Ctrl+C in the monitoring terminal to exit tail. The experiment continues in its original terminal. To inspect the gate after validation:

    cat "$run_dir/gate.json"

## Verify and archive the result

After the process exits, use the original terminal or set run_dir to the exact completed directory. Check the last log entries and status so an older error run is not archived by mistake.

    tail -n 8 "$run_dir/progress.log"
    cat "$run_dir/status.json"
    ls -lh "$run_dir"
    python -m head_jlens_tracing.experiments.pipeline archive --run-dir "$run_dir"
    python -m zipfile -t "${run_dir}-results.zip"
    ls -lh "${run_dir}-results.zip"

Download that exact ZIP from /workspace/results before stopping the pod. A completed replication reports replication_complete and includes interventions.jsonl, positive_controls.jsonl and summary.csv. A completed pilot reports trace_complete and includes transfer.jsonl, downstream.jsonl and summary.csv. A gate_failed run still contains useful behavioral results and can be archived.

## Troubleshooting

- **FileExistsError.** Inspect the existing status.json and progress.log. Choose a new timestamped directory for a fresh run.
- **Missing torch or jlens.** Repeat the interpreter and import check above from the activated environment. An error in an older archive describes the interpreter used for that older run.
- **Qwen kernel fallback warnings.** Transformers can use reference PyTorch implementations for causal convolution and Gated DeltaNet. Let a progressing run finish. For future speed comparisons, test optional kernels in a separate environment and run the smoke check first. Keep the backend fixed throughout each experiment.
- **Pod restarted or replaced.** Check whether /root still contains the checkout and environment. Repeat setup if needed and reuse the persistent /workspace cache and results.
