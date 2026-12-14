"""Longer positional audit and selection-only semantic readouts."""
import logging
import torch

from .fit_9b import atomic_json, digest
from .merlo.fit import _atomic_save
from .omega import probes
from .universal import capture, mixer
from ..experiments.expanded import approved_split, read
from ..experiments.three_hop import inputs

BUDGETS = (4, 8, 16)


def sweep(y, sources, start, seed):
    """Anchor x width. Reference accumulates only causal pairs p <= q."""
    n = len(y)

    def back(r):
        gs = torch.autograd.grad(y, sources, r.to(y), retain_graph=True)
        return torch.stack([g[0, start:start+n] for g in gs]).float()

    pooled = back(torch.ones_like(y)).mean(1)
    diagonal = torch.zeros_like(pooled)
    future = torch.zeros_like(pooled)
    for q, r in enumerate(torch.eye(n)):
        g = back(r)
        diagonal += g[:, q] / n
        future += g[:, :q].sum(1) / n
    yield "exact", 0, pooled, diagonal, future
    for trial in range(3):
        total = torch.zeros_like(pooled)
        signs = probes(n, seed+trial, torch.float32)["orthogonal"].to(y.device)
        for k, r in enumerate(signs[:max(BUDGETS)], 1):
            total += (back(r) * r[None, :, None]).mean(1)
            if k in BUDGETS:
                yield seed+trial, k, pooled, total/k, pooled-total/k


def audit(model, prompts, u, root):
    rows, saved = [], {}
    for i, ids in enumerate(prompts):
        if ids.size(1) < 81:
            raise ValueError("Need 64 valid positions")
        data = capture(model, ids[:, :81])
        keys = [k for k in data if k[0] in ("A","B") and k != ("B",31)]
        for label in (4, 9, 12, 18):
            logging.info("64-site audit text %d/%d direction %d", i+1, len(prompts), label)
            y = data["B",31][0,16:80].float() @ u[label]
            for seed, k, p, d, f in sweep(y, [data[key] for key in keys], 16, 901+10*i):
                if not k:
                    ref = (d, f)
                    saved[i,label,"pooled"] = p.cpu()
                saved[i,label,seed,k] = (d.cpu(), f.cpu())
                for band, a, b in zip(("same","future"), ref, (d,f) if k else (d,p-d)):
                    norm = a.norm(dim=-1)
                    err = (a-b).norm(dim=-1)
                    if not torch.isfinite(norm+err).all():
                        raise ValueError("Nonfinite audit")
                    valid = norm > 0
                    count = max(1, int(valid.sum())//10)
                    def leaders(v):
                        return set(v.masked_fill(~valid, -1).topk(count).indices.tolist())
                    overlap = len(leaders(norm) & leaders(b.norm(dim=-1))) / count
                    for key, n, e in zip(keys, norm.tolist(), err.tolist()):
                        rows.append(dict(text=i, direction=label, seed=seed, budget=k,
                                         band=band, anchor=key, norm=n, absolute=e,
                                         relative=e/n if n else None, norm_top_decile_overlap=overlap))
            atomic_json(root/"errors.json", rows)
        del data, y
    _atomic_save(dict(keys=keys, vectors=saved), str(root/"audit.pt"))


def contrasts(x, targets, controls):
    # Family x rule x position x site x vocabulary. Ownership already differenced.
    def gather(idx):
        return x.gather(-1, idx[:,:,None,None,:].expand(*x.shape[:-1],-1))
    a, b = targets.unbind(-1)
    left, right = gather(a[...,None]), gather(b[...,None])
    result = {"contrast": (right-left).squeeze(-1),
              "rank": (0.5 + ((x > right).float().sum(-1)+(x < left).float().sum(-1))/2
                       + ((x == right).float().sum(-1)+(x == left).float().sum(-1))/4)}
    for group, table in controls.items():
        result[group] = (gather(table[b])-gather(table[a])).mean(-1)
    return {name: v.mean(1) for name,v in result.items()}


@torch.no_grad()
def semantic(model, session, root, fit, gate, doc, u, widths):
    fs = approved_split(gate)
    checks = read(fit/"artifacts.json")
    if (read(fit/"status.json")["status"] != "vocab256_complete"
            or read(fit/"vocabulary.json") != doc
            or any(digest(fit/name) != checks[name] for name in ("directions.pt","projected256.pt"))
            or not torch.equal(torch.load(fit/"directions.pt", weights_only=True, map_location="cpu"), u.cpu())):
        raise ValueError("Incompatible fit")
    atomic_json(root/"fit.json", checks)
    matrices = torch.load(fit/"projected256.pt", map_location=u.device, weights_only=True)
    vocab = doc["rows"]
    labels = [r["label"] for r in vocab]
    controls = {}
    for group in ("frequency","neighbor"):
        controls[group] = torch.tensor([[j for j,r in enumerate(vocab)
            if r["group"]==group and r["reference"]==label] for label in labels[:20]], device=u.device)
    sites, maps = [], []
    for i, block in enumerate(model.layers):
        proj, kind = mixer(block)
        w = widths[kind]
        head = (matrices["A",i] @ proj.weight.float()).reshape(256,-1,w).permute(1,2,0).contiguous()
        maps.append((head, matrices["B",i] if i<31 else u))
        sites.extend((kind,i,h) for h in range(len(head)))
        sites.append(("mlp",i,None))
    atomic_json(root/"axes.json", dict(sites=sites, families=fs, positions=["subject","last"]))
    chunks = []
    for start in range(0,len(fs),8):
        batch = fs[start:start+8]
        values = []
        for fam in batch:
            for rule in (0,1):
                for owner in (0,1):
                    ids,pos = inputs(session,fam,owner,rule,False)
                    data = capture(model, ids)
                    values.append({key:v[0,pos].float() for key,v in data.items()})
                    del data
        parts = []
        for i,(head,mlp) in enumerate(maps):
            def delta(key):
                z = torch.stack([v[key,i] for v in values])
                return z[1::2]-z[::2]
            z = delta("z").reshape(-1,2,*head.shape[:2])
            parts.extend([torch.einsum("bphw,hwv->bphv",z,head),
                          ((delta("B")-delta("A")) @ mlp.T).unsqueeze(-2)])
        x = torch.cat(parts,2).reshape(len(batch),2,2,len(sites),256)
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite semantic readout")
        # Save complete rule-specific differences for alternative controls.
        _atomic_save(x.cpu(), str(root/f"delta_{start:04d}.pt"))
        out = {}
        for field in ("lockers","items","colors"):
            targets = torch.tensor([[[labels.index(f[field][o ^ (r if field!="lockers" else 0)])
                                      for o in (0,1)] for r in (0,1)] for f in batch], device=u.device)
            metrics = contrasts(x,targets,controls)
            category = {"lockers":"locker","items":"item","colors":"color"}[field]
            idx = [j for j,row in enumerate(vocab) if row["group"]=="category" and row["reference"]==category]
            metrics["category_abs"] = x[...,idx].abs().mean((1,4))
            metrics["specificity"] = metrics["contrast"] - metrics["frequency"]
            out.update({field+"_"+key:v.cpu() for key,v in metrics.items()})
        chunks.append(out)
        logging.info("Semantic selection families %d/%d",start+len(batch),len(fs))
    scores = {k:torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    _atomic_save(scores,str(root/"families.pt"))
    atomic_json(root/"summary.json",{k:dict(mean=v.mean(0).tolist(),
                se=(v.std(0)/len(fs)**0.5).tolist()) for k,v in scores.items()})

