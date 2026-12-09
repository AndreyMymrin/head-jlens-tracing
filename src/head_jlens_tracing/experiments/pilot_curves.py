"""Plot the pilot receiver response for each family and source head."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

def report(root):
    data=[json.loads(line) for line in (root/"downstream.jsonl").read_text().splitlines()]
    groups=defaultdict(dict)
    for r in data:
        if r["layer"]==31:
            groups[r["family"],r["person"],r["color_swap"],r["role"]][r["alpha"]]=r["head_margins"][8]
    curves=defaultdict(list)
    for (family,person,swap,role),curve in groups.items():
        for alpha,value in curve.items():
            curves[family,role,alpha].append(value-curve[0.])
    values={k:mean(v) for k,v in curves.items()}
    with (root/"pilot-family-curves.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["family","source","alpha","mean_locker_margin_change"])
        writer.writerows((*k,v) for k,v in sorted(values.items()))
    import matplotlib.pyplot as plt
    families=sorted({k[0] for k in curves})
    fig,axes=plt.subplots((len(families)+1)//2,2,sharex=True,sharey=True,squeeze=False,
                          figsize=(10,2.2*((len(families)+1)//2)))
    for ax,family in zip(axes.flat,families):
        ax.axhline(0,color="gray",linewidth=.6)
        for role in ("candidate","control"):
            points=sorted((a,v) for (f,r,a),v in values.items() if f==family and r==role)
            ax.plot(*zip(*points),marker=".",label=role)
        ax.set_title(family,fontsize=9)
    axes.flat[0].legend()
    fig.supxlabel("Fraction of donor activation")
    fig.supylabel("Change in L31H8 locker margin")
    fig.tight_layout()
    fig.savefig(root/"pilot-family-curves.png",dpi=150)
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_dir",type=Path)
    report(parser.parse_args().pilot_dir)
