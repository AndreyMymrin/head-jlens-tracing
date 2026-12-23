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
dir="$base/routes-9b-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir" | tee "$base/latest-routes.txt"
commit=$(git rev-parse HEAD)
.venv/bin/python -u -m head_jlens_tracing.jlens.universal routes \
  --manifest "$base/three-hop-models.json" --corpus /workspace/data/qwen9b-jlens-corpus.json \
  --run-dir "$dir" --panel-run "$panel"
echo "$commit" > "$dir/commit.txt"
test -s "$dir/plan.json"
.venv/bin/python - "$dir" <<'PY'
import sys, zipfile, pathlib, json
d=pathlib.Path(sys.argv[1])
assert json.loads((d/"status.json").read_bytes())["status"]=="routes_complete"
b=json.loads((d/"behavior.json").read_bytes())
plans=json.loads((d/"plan.json").read_bytes())["plans"]
assert plans
n=sum(len(v["sample"]) for v in plans.values())
expected=dict(jacobian=n*15,pruning=n*52,positions=n*25,mediation=0,upstream=0)
for k,v in plans.items():
    assert (d/(k+"_scan.pt")).stat().st_size>0
    sel=json.loads((d/(k+"_selection.json")).read_bytes())
    expected["mediation"]+=len(v["sample"])*sum(1+len(ts) for ts in sel["receivers"])
    if k in ["capital","currency","language","continent"]:
        expected["upstream"]+=24*len(v["panel"])
for k,n in expected.items():
    count=sum(1 for _ in (d/(k+".jsonl")).open())
    print(k,count,n)
    assert count==n
p=d.with_name(d.name+"-results.zip")
with zipfile.ZipFile(p,"w",8) as z:
    for f in d.iterdir():
        if f.is_file():
            z.write(f,f.name)
with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
print("Report ready",p)
PY
