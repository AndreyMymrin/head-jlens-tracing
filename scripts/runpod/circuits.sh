#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
base=/workspace/results
dir="$base/circuits-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-circuits.txt"
.venv/bin/python -u -m head_jlens_tracing.jlens.universal circuits \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --gate-run "$(cat "$base/latest-expanded-gate.txt")" \
  --panel-run "$(cat "$base/latest-vocab256.txt")" --run-dir "$dir"
git rev-parse HEAD > "$dir/commit.txt"
.venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"/*.json "$dir"/*.log "$dir"/commit.txt "$dir"/rank.pt "$dir"/trace "$dir"/specialization
.venv/bin/python -m zipfile -t "$dir-results.zip"
echo "Archive ready: $dir-results.zip"
