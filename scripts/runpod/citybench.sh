#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
echo '2b7e99817e66393a444e73d808a5ae79fadf87a2d085db789afb96b76d1d6e37  /root/jpp9.pt' | sha256sum -c -
base=/workspace/results
dir="$base/citybench-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-citybench.txt"
.venv/bin/python -u -m head_jlens_tracing.jlens.universal citybench \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --panel-run "$base/global_scan-9b-20261216T101630Z" --prompts 32 --run-dir "$dir"
.venv/bin/python scripts/runpod/report_citybench.py "$dir"
git rev-parse HEAD > "$dir/commit.txt"
.venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"/*.json "$dir"/*.log "$dir"/commit.txt "$dir"/features_*.pt "$dir"/patch_*.pt
.venv/bin/python -m zipfile -t "$dir-results.zip"
echo "Archive ready: $dir-results.zip"
