"""Aggregate generated answers and restoration outcomes, then verify portable archives."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import zipfile


def aggregate(root,name):
    restored = name=="restoration"
    fields = (["sender","edit","receiver","mode","exploratory"] if restored else
              ["site","edit","mask","rival_type"])
    keys = ["split","order","rel","tag"]+fields
    cols = (["removed","patched","clean","repaired"] if restored else
            ["target_hit","donor_hit","source_hit","clean_ok","kl","delta","norm","applied"])
    groups = defaultdict(list)
    with (root/f"{name}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not restored:
                row["rival_type"] = "target" if row["rival"]==row["target"] else "alternative"
            groups[tuple(str(row[k]) for k in keys)].append([row[c] for c in cols])
    with (root/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys+["n"]+cols)
        for group,values in sorted(groups.items()):
            w.writerow([*group,len(values),*(sum(x)/len(values) for x in zip(*values))])
    return sum(len(x) for x in groups.values())


def package(root):
    root = Path(root)
    def read(name):
        return json.loads((root/(name+".json")).read_bytes())
    if read("status")["status"]!="crossed_complete":
        raise RuntimeError("Run is incomplete")
    design = read("design")
    for prefix,n in [("atlas",len(design["atlas_ids"])),("response",len(design["primary"]))]:
        if len(list(root.glob(prefix+"_*.pt")))!=n:
            raise RuntimeError("Missing "+prefix)
    counts = {name:aggregate(root,name) for name in ("decompose","transfer","restoration")}
    if not all(counts.values()):
        raise RuntimeError("Incomplete intervention records")
    print("Record counts",counts,flush=True)
    for label,patterns in [("results",["*.json","*.csv","*.log","*.txt","*.jsonl","response_*.pt"]),
                           ("atlas",["*.json","atlas_*.pt","crossed_maps.pt"])]:
        path = root.with_name(root.name+"-"+label+".zip")
        with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for pattern in patterns:
                for file in sorted(root.glob(pattern)):
                    archive.write(file,file.name)
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Archive check failed")
        print("Verified",path,flush=True)
    print("Report ready",flush=True)


if __name__=="__main__":
    package(sys.argv[1])
