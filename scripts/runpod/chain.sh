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
for f in transport-9b-20261222T214234Z/{groups.json,protocol.json,status.json}; do
  test -s "$base/$f" || { echo "Missing $base/$f"; exit 1; }
done
dir="$base/chain-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-chain.txt"
commit=$(git rev-parse HEAD)
.venv/bin/python -u -m head_jlens_tracing.jlens.universal chain \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --run-dir "$dir" --panel-run "$panel"
echo "$commit" > "$dir/commit.txt"
test -s "$dir/design.json"
for k in effects channels; do test -s "$dir/$k.jsonl"; done
.venv/bin/python - "$dir" <<'PY'
import sys, zipfile, pathlib, json
d=pathlib.Path(sys.argv[1])
assert json.loads((d/"status.json").read_bytes())["status"]=="chain_complete"
b=json.loads((d/"behavior.json").read_bytes())
channels=list(map(json.loads,(d/"channels.jsonl").open()))
assert len(channels)==len(b["jobs"])
assert (d/"derivatives.pt").stat().st_size>0
count=sum(1 for _ in (d/"effects.jsonl").open())
assert count==sum(j["expected"] for j in channels)
print("Jobs",len(channels),"effects",count)
p=d.with_name(d.name+"-results.zip")
with zipfile.ZipFile(p,"w",8) as z:
    for f in d.iterdir():
        if f.is_file():
            z.write(f,f.name)
with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
print("Report ready",p)
PY
