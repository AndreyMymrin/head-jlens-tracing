#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True
base=/workspace/results
panel=${PANEL:-$base/crossed-run-9b-20261222T151343Z}
for f in protocol.json words.json gate.json design.json crossed_maps.pt status.json; do
  test -s "$panel/$f" || { echo "Missing $panel/$f"; exit 1; }
done
dir="$base/serial-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-serial.txt"
commit=$(git rev-parse HEAD)
.venv/bin/python -u -m head_jlens_tracing.jlens.universal serial \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --run-dir "$dir" --panel-run "$panel" --edit-batch "${EDIT_BATCH:-8}"
echo "$commit" > "$dir/commit.txt"
.venv/bin/python scripts/runpod/report_serial.py "$dir"
