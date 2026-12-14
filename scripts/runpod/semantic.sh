#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
base=/workspace/results
if (( $# == 0 )); then set -- semantic omega64; fi
for stage in "$@"; do
  [[ $stage == semantic || $stage == omega64 ]] || exit 2
  dir="$base/$stage-9b-$(date -u +%Y%m%dT%H%M%SZ)"
  echo "$dir" | tee "$base/latest-$stage.txt"
  .venv/bin/python -u -m head_jlens_tracing.jlens.universal "$stage" \
    --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
    --gate-run "$(cat "$base/latest-expanded-gate.txt")" \
    --panel-run "$(cat "$base/latest-vocab256.txt")" --run-dir "$dir"
  git rev-parse HEAD > "$dir/commit.txt"
  extra=()
  if [[ $stage == semantic ]]; then extra+=("$dir/families.pt"); fi
  .venv/bin/python -m zipfile -c "$dir-results.zip" "$dir"/*.json "$dir"/*.log "$dir"/commit.txt "${extra[@]}"
done
