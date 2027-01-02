#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True
base=/workspace/results
manifest="$base/three-hop-models.json"
corpus=/workspace/data/qwen9b-jlens-corpus.json
for file in .venv/bin/python "$manifest" "$corpus"; do
    test -s "$file" || { echo "Missing $file"; exit 1; }
done
dir="$base/review_transfer-9b-$(date -u +%Y%m%dT%H%M%SZ)"
commit=$(git rev-parse HEAD)
echo "$dir" | tee "$base/latest-review_transfer.txt"
.venv/bin/python -u -m head_jlens_tracing.jlens.universal review_transfer \
  --manifest "$manifest" --corpus "$corpus" --run-dir "$dir" --dim-batch 8 --prompts 4
echo "$commit" > "$dir/commit.txt"
.venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"
.venv/bin/python -m zipfile -t "$dir-results.zip"
echo "Archive verified"
sha256sum "$dir-results.zip"
