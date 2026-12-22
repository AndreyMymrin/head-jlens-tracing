"""Verify record counts, summarize outcomes and archive the complete run."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
import zipfile


def report(root):
    def read(name):
        return json.loads((root/(name+".json")).read_bytes())
    if read("status")["status"] != "serial_complete":
        raise RuntimeError("Run incomplete")
    groups = defaultdict(list)
    for stage, count in read("counts").items():
        seen = set()
        with (root/(stage+".jsonl")).open() as records:
            for line in records:
                r = json.loads(line)
                seen.add((r["source"], r["donor"], r["mode"]))
                key = (stage,r["rel"],r["order"],r["tag"],r.get("paired",False),
                       r["target"]==r["rival"],r["mode"])
                a,b,c = r["clean"],r["sender"],r["result"]
                groups[key].append([a["source_hit"],b["target_hit"],c["source_hit"],c["target_hit"],
                                    c["donor_hit"],b["margin"]-a["margin"],r["delta"],r["removed"],
                                    b["B_country"],c["B_country"],b["C_answer"],c["C_answer"],
                                    c["C_answer_source"],c["kl"]])
        if len(seen) != count or not count:
            raise RuntimeError("Record mismatch in "+stage)
        print(stage,count)
    with (root/"summary.csv").open("w",newline="") as out:
        w = csv.writer(out)
        w.writerow("stage rel order tag paired target_margin mode n clean_ok sender_target source_hit target_hit donor_hit sender_delta delta removed sender_B_country B_country sender_C_answer C_answer C_answer_source kl".split())
        for key,rows in sorted(groups.items()):
            w.writerow([*key,len(rows),*(sum(col)/len(rows) for col in zip(*rows))])
    archive = root.with_name(root.name+"-results.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for path in root.iterdir():
            if path.is_file():
                z.write(path,path.name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError("Archive check failed")
    print("Report ready",archive)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
