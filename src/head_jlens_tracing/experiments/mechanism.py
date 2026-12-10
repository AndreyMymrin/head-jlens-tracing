"""Frozen locker directions, gated attention recombination and head ranking for Qwen."""
import argparse
import logging
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import torch

from ..datasets.boxes import generate
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.model import load_jz
from .pipeline import Session, append, gate, rows, save
from .replication import SOURCE, RECEIVER, HEAD, TARGET, contrasts, fresh
from .transfer import capture, head_scores, patch, positions, token


def dataset(root):
    import json
    excluded = set(json.loads(Path("configs/experiments/boxes/pilot-family-ids.json").read_text()))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        # Reconstruct the two prior splits exactly.
        prior = base / "replication"
        prior.mkdir()
        fresh(prior, excluded)
        validation = rows(prior / "validation.jsonl")
        excluded.update(s["family_id"] for split in ("validation","test")
                        for s in rows(prior / f"{split}.jsonl"))
        pilot = base / "pilot"
        generate(dict(seed=42,families_per_split=dict(train=80,validation=10,test=10)),pilot)
        development = rows(pilot / "train.jsonl")
        assert {s["family_id"] for s in development} <= excluded
        pool = base / "all"
        generate(dict(seed=42,families_per_split=dict(train=142,validation=1,test=1)),pool)
        test = [s for split in ("train","validation","test") for s in rows(pool/f"{split}.jsonl")
                if s["family_id"] not in excluded]
    assert len(test)==56
    save(root/"splits.json",{k:sorted({s["family_id"] for s in v}) for k,v in
                             dict(development=development,validation=validation,test=test).items()})
    return development, validation, test


def mix(attention, values, output_gate):
    return ((attention.float() @ values.float()).to(values.dtype) * output_gate).flatten()


def observe(session, ids, position, spec):
    model=session.model
    blocks=model.model.layers
    attn=blocks[RECEIVER].self_attn
    data={}
    def keep(key, transform):
        def hook(module,args,out):
            data[key]=transform(out).detach().clone()
        return hook
    def before(key, pos):
        def hook(module,args):
            data[key]=args[0][0,pos].detach().clone()
        return hook
    with ExitStack() as stack:
        def add(handle):
            stack.callback(handle.remove)
        add(blocks[SOURCE].self_attn.o_proj.register_forward_pre_hook(before("source",position)))
        add(attn.o_proj.register_forward_pre_hook(before("receiver",-1)))
        add(attn.q_proj.register_forward_hook(keep("gate",lambda q:
            q[0,-1].reshape(spec.n_heads,2*spec.head_dim)[TARGET,spec.head_dim:].sigmoid())))
        def grouped_values(v):
            values=v[0].reshape(v.shape[1],-1,spec.head_dim)
            return values[:,TARGET//(spec.n_heads//values.shape[1])]
        add(attn.v_proj.register_forward_hook(keep("values",grouped_values)))
        add(attn.register_forward_hook(keep("attention",lambda out:out[1][0,TARGET,-1])))
        model(ids,use_cache=False,output_attentions=True)
    predicted=mix(data["attention"],data["values"],data["gate"])
    torch.testing.assert_close(predicted,data["receiver"][spec.head_slice(TARGET)],atol=.015,rtol=.025)
    return data


def develop(session,lens,spec,scenes,root):
    model=session.model
    centers=defaultdict(list)
    ranks=defaultdict(list)
    for i,(meta,a,b,_) in enumerate(contrasts(scenes)):
        if meta["condition"]!="ownership" or meta["reverse"]:
            continue
        labels=[token(session.tok," "+q["bridge"]) for q in (a,b)]
        scores=[]
        zs=[]
        for q in (a,b):
            ids=session.tokens(q)
            pos=positions(session,ids,q["person"])[0]
            writes,_=capture(model,ids,[pos])
            z=writes[SOURCE][0]
            zs.append(z.float().reshape(spec.n_heads,-1))
            centers[q["bridge"]].append(z[spec.head_slice(HEAD)].float())
            jl=head_scores(model,lens,spec,SOURCE,z,labels)
            wo=model.model.layers[SOURCE].self_attn.o_proj.weight
            residual=torch.einsum("mhd,hd->hm",wo.reshape(spec.d_model,spec.n_heads,-1),z.reshape(spec.n_heads,-1))
            direct=model.model.norm(residual) @ model.lm_head.weight[labels].T
            scores.append([v[:,0].float()-v[:,1].float() for v in (jl,direct)])
        for k,idx in (("jlens",0),("direct_logit",1)):
            ranks[k].append(scores[0][idx]-scores[1][idx])
        ranks["activation_norm"].append((zs[1]-zs[0]).norm(dim=1))
        if i%60==0:
            logging.info("Development contrast %d",i)
    means={k:torch.stack(v).mean(0) for k,v in centers.items()}
    predictions={k:torch.stack(v).mean(0).tolist() for k,v in ranks.items()}
    save(root/"development.json",dict(scores=predictions,centroids={k:v.tolist() for k,v in means.items()}))
    return means,predictions


def evaluate(session,lens,spec,scenes,centers,root):
    model=session.model
    for i,(meta,a,b,alt) in enumerate(contrasts(scenes),1):
        ids,donor=session.tokens(a),session.tokens(b)
        pos=positions(session,ids,a["person"])[0]
        clean=observe(session,ids,pos,spec)
        dz,_=capture(model,donor,[positions(session,donor,b["person"])[0]])
        labels=[token(session.tok," "+q["bridge"]) for q in (a,alt)]
        def score(z):
            vals=head_scores(model,lens,spec,RECEIVER,z,labels)[TARGET]
            return float(vals[1]-vals[0])
        baseline=score(clean["receiver"])
        sl=spec.head_slice(HEAD)
        delta=(dz[SOURCE][0,sl].float()-clean["source"][sl].float())
        axis=torch.nn.functional.normalize(centers[alt["bridge"]]-centers[a["bridge"]],dim=0)
        projection=axis*delta.dot(axis)
        rand=torch.randn(axis.shape,generator=torch.Generator().manual_seed(4200+i)).to(axis)
        random_part=torch.nn.functional.normalize(rand,dim=0)*projection.norm()
        for h in range(spec.n_heads):
            hs=spec.head_slice(h)
            interventions={"full":dz[SOURCE][0,hs]}
            if h==HEAD:
                for name,part in dict(projection=projection,remainder=delta-projection,random=random_part).items():
                    interventions[name]=(clean["source"][hs].float()+part).to(clean["source"].dtype)
            for name,target in interventions.items():
                with patch(model.model.layers[SOURCE],hs,pos,target):
                    if h==HEAD and name=="full":
                        moved=observe(session,ids,pos,spec)
                        receiver=moved["receiver"]
                    else:
                        writes,_=capture(model,ids,[ids.shape[1]-1])
                        receiver=writes[RECEIVER][0]
                append(root/"effects.jsonl",dict(**meta,head=h,arm=name,delta=score(receiver)-baseline))
        # Cross attention, values and Qwen's elementwise output gate independently.
        for ai in (0,1):
            for vi in (0,1):
                for gi in (0,1):
                    states=[clean,moved]
                    z=clean["receiver"].clone()
                    z[spec.head_slice(TARGET)]=mix(states[ai]["attention"],states[vi]["values"],states[gi]["gate"])
                    append(root/"mix.jsonl",dict(**meta,attention=ai,values=vi,gate=gi,delta=score(z)-baseline))
        append(root/"patterns.jsonl",dict(**meta,tokens=session.tok.convert_ids_to_tokens(ids[0].tolist()),
               clean=clean["attention"].tolist(),patched=moved["attention"].tolist()))
        logging.info("Test contrast %d/%d",i,len(scenes)*3)


def summarize(root,predictions):
    groups=defaultdict(list)
    for r in rows(root/"effects.jsonl"):
        groups[r["condition"],r["arm"],r["head"],r["family"]].append(r["delta"])
    def avg(cond,arm,h):
        return mean(mean(v) for (c,a,n,f),v in groups.items() if (c,a,n)==(cond,arm,h))
    out=[]
    from scipy.stats import spearmanr
    for cond in ("both","ownership","contents"):
        effect=[avg(cond,"full",h) for h in range(16)]
        for method,scores in predictions.items():
            top=max(range(16),key=scores.__getitem__)
            out.append(dict(condition=cond,method=method,top_head=top,top_effect=effect[top],
                            spearman=float(spearmanr(scores,effect).statistic),effects=effect))
    mix_groups=defaultdict(list)
    for r in rows(root/"mix.jsonl"):
        mix_groups[r["condition"],r["attention"],r["values"],r["gate"]].append(r["delta"])
    save(root/"mix_summary.json",[dict(condition=c,attention=a,values=v,gate=g,
         mean_delta=mean(values)) for (c,a,v,g),values in mix_groups.items()])
    save(root/"benchmark.json",out)
    save(root/"direction.json",{c:{a:avg(c,a,HEAD) for a in ("full","projection","remainder","random")}
                                for c in ("both","ownership","contents")})


def main(argv=None, session_factory=Session):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    root=parser.parse_args(argv).run_dir
    root.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(force=True,level=logging.INFO,handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    try:
        from scipy.stats import spearmanr
        dev,val,test=dataset(root)
        session=session_factory("qwen3.5-4b",False,revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
        spec=LENSES["qwen3.5-4b"]
        with torch.inference_mode():
            if not gate(session,val,root):
                save(root/"status.json",dict(status="gate_failed"))
                return
            lens=load_jz(spec,jz_path(spec,n_prompts=1000))
            for layer in (SOURCE,RECEIVER):
                lens.jacobians[layer]=lens.jacobians[layer].to(session.model.device)
            _,probe,_,_=next(contrasts(dev))
            probe_ids=session.tokens(probe)
            observe(session,probe_ids,positions(session,probe_ids,probe["person"])[0],spec)
            logging.info("Attention reconstruction passed")
            centers,predictions=develop(session,lens,spec,dev,root)
            evaluate(session,lens,spec,test,centers,root)
            summarize(root,predictions)
        save(root/"status.json",dict(status="mechanism_complete"))
    except Exception as exc:
        logging.exception("Mechanism run failed")
        save(root/"status.json",dict(status="error",error=str(exc)))
        raise

if __name__=="__main__":
    main()
