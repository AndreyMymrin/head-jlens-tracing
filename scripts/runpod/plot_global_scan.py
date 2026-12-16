"""Visualize development-selected components on held-out sources."""
import json
from pathlib import Path
import sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm


def heat(axes,matrices,labels,cols,heading,subtitle,unit,path,palette="RdBu_r"):
    fig = axes[0].figure
    scale = max(float(z.abs().max()) for z in matrices)
    for ax,title,z in zip(axes,cols,matrices):
        im = ax.imshow(z.numpy(),aspect="auto",cmap=palette,norm=AsinhNorm(linear_width=.12,vmin=-scale,vmax=scale))
        ax.set_title(title,fontsize=12,weight="bold",pad=12,color="#19344D")
        ax.set_yticks(range(len(labels)),labels,fontsize=10)
        ax.tick_params(length=0,pad=6)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=.105,right=.905,top=.81,bottom=.12,wspace=.10)
    fig.text(.035,.935,heading,fontsize=18,weight="bold",color="#19344D")
    fig.text(.035,.884,subtitle,fontsize=11,color="#42576C")
    cb = fig.colorbar(im,cax=fig.add_axes([.927,.15,.012,.63]))
    cb.ax.tick_params(labelsize=9)
    fig.text(.105,.026,unit,fontsize=10,color="#42576C")
    fig.savefig(path,dpi=165)
    plt.close(fig)


def run(root):
    torch.set_num_threads(2)
    read = lambda k:json.loads((root/(k+".json")).read_bytes())
    load = lambda k:torch.load(root/(k+".pt"),map_location="cpu",weights_only=True)
    design,gate = read("design"),read("gate")
    sites = [f"L{l}H{h}" if k=="h" else f"L{l}MLP" for l,k,h in design["sites"]]
    tasks = ["City to country","Country to capital","City to capital"]
    if (root/"atlas_0_0.pt").exists():
        # Development leaders at each horizon plus early-layer leaders.
        means = torch.stack([load(f"atlas_{i}_2").mean(1)[:,1] for i in range(20)]).mean(0)
        chosen = set()
        for v in means:
            chosen.update(v.topk(5).indices.tolist())
            chosen.update(v[:298].topk(2).indices.tolist())
        ids = sorted(chosen)
        test = torch.stack([load(f"atlas_{i}_2")[:,-24:,1,ids] for i in range(20,60)]).mean(0)
        fig,axes = plt.subplots(1,3,figsize=(14,7),sharey=True)
        for ax in axes:
            ax.set_xticks([0,5,10,15,20,23],[-24,-19,-14,-9,-4,-1])
        heat(axes,test.transpose(1,2),[sites[i] for i in ids],["Pooled","Same position","Future only"],
             "Country readout by prompt position  /  City to capital",
             "40 test cities. Rows selected by mean country score on 20 development cities. Last 24 prompt tokens, aligned from the end.",
             "Mean J-score (asinh color scale). Future only is an averaged lens, including when applied at the final prompt position.",
             root/"atlas.png")
    if not (root/"scan_summary.json").exists():
        return
    selected = set()
    values = []
    for t in range(3):
        scans = torch.stack([load(f"scan_{i}_{t}")["delta"][:,:,0] for i in gate["scan"]])
        dev = scans[:4].mean(0)
        for m in (0,2):
            selected.update(dev[:,m].topk(4).indices.tolist())
            selected.update(dev[:298,m].topk(1).indices.tolist())
        values.append(scans[4:].mean(0))
    ids = sorted(selected)
    fig,axes = plt.subplots(1,3,figsize=(14,9),sharey=True)
    for ax in axes:
        ax.set_xticks(range(4),["Zero","Mean","Patch","Swap"])
    heat(axes,[v[ids] for v in values],[sites[i] for i in ids],tasks,
         "Causal effects of individual heads and MLPs",
         "8 test sources per task. Rows selected on 4 development sources using zero ablation and donor patching.",
         "Donor minus source first-token margin change in logits (asinh scale). Positive values shift the relative preference toward the donor.",
         root/"causal.png")


if __name__=="__main__":
    run(Path(sys.argv[1]))
