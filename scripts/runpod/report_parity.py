"""Report factual swap counts and matched fit errors from an extracted run."""
import json
import statistics
import sys
from pathlib import Path


def summarize(root):
    read = lambda name: json.loads((root/name).read_bytes())
    design = read("design.json")
    checks = read("checks.json")
    layers = design["layers"]
    for field in ("matrix_rel","transport_rel","max_logit_error"):
        print(field, max(checks[str(i)][field] for i in layers))
    for mode in ("full","projected","recombined"):
        errs = sum(checks[mode]["relative"],[])
        print(mode, "median/max relative",statistics.median(errs),max(errs),
              "min cosine",min(sum(checks[mode]["cosine"],[])))
    records = [json.loads(line) for line in (root/"trials.jsonl").read_bytes().splitlines()]
    def key(r):
        return r["name"],r["mode"],tuple(r["band"]),r["alpha"]
    summary = []
    for task in sorted(set(r["task"] for r in records)):
        rows = [r for r in records if r["task"]==task]
        assert len(rows)==8*29
        for cond in dict.fromkeys(map(key,rows)):
            group = [r for r in rows if key(r)==cond]
            assert len({r["source"] for r in group})==8
            trials = [(r,j) for r in group for j,v in enumerate(r["valid"]) if v]
            successes = [(r["source"],r["targets"][j]) for r,j in trials if r["hits"][j]]
            row = dict(task=task,condition=cond,n=len(trials),hits=len(successes),pairs=successes)
            if "residual_rel" in group[0]:
                ref = {r["source"]:r for r in rows if r["name"]=="official" and r["mode"]=="unit"}
                for field in ("raw","top"):
                    row[field+"_matches"] = sum(r[field][j]==ref[r["source"]][field][j] for r,j in trials)
                for field in ("residual_rel","logit_max"):
                    v = [r[field][j] for r,j in trials]
                    row[field] = [statistics.median(v),max(v)]
            summary.append(row)
    (root/"summary.json").write_text(json.dumps(summary,indent=2))
    for row in summary:
        print(row["task"],*row["condition"],row["hits"],"/",row["n"],
              row.get("raw_matches",""),row.get("residual_rel",""))


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
