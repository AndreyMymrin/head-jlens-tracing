#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
base=/workspace/results
dir="$base/factual-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-factual.txt"
.venv/bin/python -u -m head_jlens_tracing.jlens.universal factual \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --panel-run "$base/parity-9b-20261215T133227Z" --prompts 32 --run-dir "$dir"
git rev-parse HEAD > "$dir/commit.txt"
.venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"/*.json "$dir"/*.log "$dir"/commit.txt "$dir"/trials.jsonl "$dir"/*.pt
.venv/bin/python -m zipfile -t "$dir-results.zip"
echo "Archive ready: $dir-results.zip"
