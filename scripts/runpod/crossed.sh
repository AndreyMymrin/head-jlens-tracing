#!/usr/bin/env bash
set -euo pipefail
cd /root/head-jlens-tracing
unset PYTHONPATH
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/workspace/.cache/huggingface HF_HUB_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_ALLOC_CONF=expandable_segments:True
base=/workspace/results
mode=${1:-run}
case ${VRAM:-32} in
  24) fit=1; edit=1 ;;
  32) fit=4; edit=4 ;;
  48|80) fit=8; edit=8 ;;
  *) echo "Use VRAM=24, 32, 48 or 80"; exit 2 ;;
esac
extra=()
case "$mode" in
  check) extra+=(--vram-check) ;;
  run) ;;
  *) echo "Use check or run"; exit 2 ;;
esac
test -s "$base/three-hop-models.json"
test -s /workspace/data/qwen9b-jlens-corpus.json
echo '2b7e99817e66393a444e73d808a5ae79fadf87a2d085db789afb96b76d1d6e37  /root/jpp9.pt' | sha256sum -c -
dir="$base/crossed-$mode-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-crossed-$mode.txt"
commit=$(git rev-parse HEAD)
.venv/bin/python -u -m head_jlens_tracing.jlens.universal crossed \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --run-dir "$dir" --dim-batch "${FIT_BATCH:-$fit}" --edit-batch "${EDIT_BATCH:-$edit}" \
  --per-cell "${PER_CELL:-4}" "${extra[@]}"
echo "$commit" > "$dir/commit.txt"
if [[ $mode == run ]]; then
  .venv/bin/python scripts/runpod/report_crossed.py "$dir"
fi
