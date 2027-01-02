"""All-layer mixer/MLP audit and pooled VJP comparison for Qwen3.5-9B."""
import argparse
from contextlib import ExitStack
import json
import logging
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from .fit_9b import PROFILE, REVISION, atomic_json, digest, validate_corpus
from .merlo.config import LENSES
from .merlo.fit import _atomic_save
from .merlo.model import check_model_facts
from ..experiments.pipeline import Session


def mixer(block):
    if hasattr(block, "linear_attn") and block.linear_attn is not None:
        return block.linear_attn.out_proj, "delta"
    return block.self_attn.o_proj, "attention"


def capture(model, ids, detailed=False):
    data = {}
    with ExitStack() as stack:
        def before(module, key, root=False):
            def hook(_, args):
                x = args[0]
                if root:
                    x.requires_grad_(True)
                data[key] = x
            stack.callback(module.register_forward_pre_hook(hook).remove)

        def after(module, key):
            def hook(_, args, out):
                data[key] = out if torch.is_tensor(out) else out[0]
            stack.callback(module.register_forward_hook(hook).remove)

        for i, block in enumerate(model.layers):
            proj, _ = mixer(block)
            before(proj, ("z", i), i == 0 and torch.is_grad_enabled() and not detailed)
            before(block.post_attention_layernorm, ("A", i))
            after(block, ("B", i))
            if detailed:
                before(block.input_layernorm, ("input", i), i == 0 and torch.is_grad_enabled())
                after(proj, ("write", i))
                before(block.mlp.down_proj, ("neurons", i))
                after(block.mlp.down_proj, ("mlp", i))
        model.forward(ids)
    return data


def error(x, y):
    if not torch.isfinite(x).all() or not torch.isfinite(y).all() or y.norm() == 0:
        raise ValueError("Nonfinite or zero reference")
    return float((x-y).norm()/y.norm())


def structural(model, ids, widths):
    data = capture(model, ids, True)
    target = data["B", model.n_layers-1]
    u = torch.randn(model.d_model, generator=torch.Generator().manual_seed(71)).to(ids.device)
    keys = [(k,i) for i in range(model.n_layers) for k in ("input","z","A","neurons","B")]
    # Use the same target mask as the pooled estimator.
    loss = (target[0,16:-1].float() @ u).sum()
    grads = dict(zip(keys, torch.autograd.grad(loss, [data[k] for k in keys])))
    rows = []
    for i, block in enumerate(model.layers):
        proj, kind = mixer(block)
        down = block.mlp.down_proj
        width = widths[kind]
        if proj.bias is not None or down.bias is not None or proj.in_features % width:
            raise ValueError("Unexpected projection layout")
        def value(k):
            return data[k,i].detach().float()
        def grad(k):
            return grads[k,i].float()
        z, w = value("z"), proj.weight.float()
        a, b = value("A"), value("B")
        parts = sum(F.linear(x,v) for x,v in zip(z.split(width,-1), w.split(width,1)))
        # Sum scalar neuron writes in chunks to avoid a [T, neurons, d] tensor.
        neurons, wd = value("neurons"), down.weight.float()
        mlp = sum(F.linear(x,v) for x,v in zip(neurons.split(512,-1),wd.split(512,1)))
        if not torch.isfinite(grad("input")).all() or grad("input").norm()==0:
            raise ValueError(f"Invalid block gradient at {i}")
        checks = dict(head_sum=error(parts,F.linear(z,w)),
                      mixer_output=error(parts,value("write")),
                      mlp_output=error(mlp,value("mlp")),
                      mixer_add=error(value("input")+value("write"),a),
                      mlp_add=error(a+value("mlp"),b),
                      mixer_chain=error(grad("z"),grad("A") @ w),
                      mlp_chain=error(grad("neurons"),grad("B") @ wd))
        rows.append(dict(layer=i,kind=kind,heads=w.shape[1]//width,neurons=wd.shape[1],
                         checks=checks,passed=all(v < (1e-4 if k=="head_sum" else .03)
                                                 for k,v in checks.items())))
    return rows


def estimate(model, prompts, directions, batch):
    """Rows are output cotangents. None selects the complete coordinate basis."""
    d = model.d_model
    n = d if directions is None else len(directions)
    keys = [(k,i) for i in range(model.n_layers) for k in ("A","B")
            if (k,i) != ("B",model.n_layers-1)]
    sums = {k:torch.zeros(n,d) for k in keys}
    for index,ids in enumerate(prompts):
        data = capture(model, ids.expand(batch,-1))
        target = data["B",model.n_layers-1][:,16:-1].float().sum(1)
        for start in range(0,n,batch):
            stop = min(start+batch,n)
            seed = torch.zeros_like(target)
            if directions is None:
                seed[:stop-start,start:stop].fill_diagonal_(1)
            else:
                seed[:stop-start] = directions[start:stop]
            grads = torch.autograd.grad(target,[data[k] for k in keys],seed,retain_graph=stop<n)
            for k,g in zip(keys,grads):
                sums[k][start:stop] += g[:stop-start,16:-1].float().mean(1).cpu()
            del grads
            if start % (batch*32)==0 or stop==n:
                logging.info("Prompt %d/%d directions %d/%d",index+1,len(prompts),stop,n)
        del data,target
    for v in sums.values():
        v.div_(len(prompts))
        if not torch.isfinite(v).all():
            raise FloatingPointError("Invalid accumulated VJP")
    return sums


def concepts(session):
    from ..datasets.boxes import NAMES, BOXES, COLORS
    from ..experiments.three_hop import ITEMS
    labels = [word for group in (NAMES,BOXES,ITEMS,COLORS) for word in group]
    tokens = [session.tok.encode(" "+word,add_special_tokens=False) for word in labels]
    if any(len(t)!=1 for t in tokens) or len(set(map(tuple,tokens)))!=len(labels):
        raise ValueError(f"Expected distinct single-token concepts: {list(zip(labels,tokens))}")
    norm = session.model.model.norm
    w = session.model.lm_head.weight[[t[0] for t in tokens]].float()
    # Qwen3.5 uses zero-centered RMSNorm weights.
    gain = 1+norm.weight.float()
    probe = torch.ones_like(gain).to(norm.weight)
    torch.testing.assert_close(norm(probe).float(),gain,rtol=.01,atol=.001)
    return dict(labels=labels,tokens=tokens), w*gain


def benchmark(model, prompts, directions, batch, root, name):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = estimate(model,prompts,directions,batch)
    torch.cuda.synchronize()
    stats = dict(seconds=time.perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                 peak_reserved=torch.cuda.max_memory_reserved(),bytes=sum(v.numel()*4 for v in result.values()))
    atomic_json(root/f"{name}_resources.json",stats)
    _atomic_save(result,str(root/f"{name}.pt"))
    return result

@torch.no_grad()
def rankings(model, session, full, projected, directions, widths):
    from ..experiments.three_hop import dataset, scene
    from ..inference import encode_prompt
    rows = []
    for family in dataset()["development"][:2]:
        for rule in (0,1):
            segments,_ = scene(family,0,rule,False)
            text = "".join(t for t,_ in segments)
            _,inputs = encode_prompt(session.tok,text,"qwen3")
            ids = inputs.input_ids.to(directions.device)
            data = capture(model,ids)
            for i,block in enumerate(model.layers):
                proj,kind = mixer(block)
                width = widths[kind]
                z = data["z",i][0,-1].float().reshape(-1,width)
                writes = torch.einsum("mhk,hk->hm",proj.weight.float().reshape(model.d_model,-1,width),z)
                transported = writes @ full["A",i].to(ids.device).T
                linear = transported @ directions.T
                vjp = writes @ projected["A",i].to(ids.device).T
                norm = session.model.model.norm
                normalized = linear * torch.rsqrt(transported.square().mean(-1,keepdim=True)+norm.eps)
                for offset,category in enumerate(("name","locker","item","color")):
                    for a in range(4):
                        for b in range(a+1,4):
                            def order(x):
                                return (x[:,4*offset+b]-x[:,4*offset+a]).argsort(
                                    descending=True).tolist()
                            ranks = [order(x) for x in (linear,vjp,normalized)]
                            rows.append(dict(family=family["id"],rule=rule,layer=i,kind=kind,
                                             category=category,pair=[a,b],linear=ranks[0],
                                             projected=ranks[1],normalized=ranks[2]))
    return rows


def main():
    import jlens
    import transformers
    from huggingface_hub.constants import HF_HUB_CACHE
    from ..experiments.compare_three_hop import verify
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["structural","compare","convergence","causal","omega","vocab256","omega64","semantic","circuits","pathways","parity","localize","subsets","factual","expanded","compensation","internal","citybench","global_scan","crossed","serial","cooperate","value_audit","specificity","recovery","mechanism","sparse_gate","transport","chain","routes","transfer_map","locker_study","query_study","trace_study","role_study","identification","binding","relay","flow","prospective","selectivity","steering","circuit_audit","signed_response","review_pair","review_circuit","review_transfer","review_axes","review_paths","review_links","review_prefix","review_query"])
    for key in ("run-dir","manifest","corpus"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--prompts",type=int,default=2)
    p.add_argument("--dim-batch",type=int,default=4)
    p.add_argument("--full-run",type=Path)
    p.add_argument("--vjp-run",type=Path)
    p.add_argument("--families",type=int,default=12)
    p.add_argument("--top-k",type=int,default=3)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--gate-run",type=Path)
    p.add_argument("--panel-run",type=Path)
    p.add_argument('--vram-check',action='store_true')
    p.add_argument("--edit-batch",type=int,default=4)
    p.add_argument("--per-cell",type=int,default=4)
    p.add_argument("--jpp",type=Path,default=Path("/root/jpp9.pt"))
    args = p.parse_args()
    if args.stage in ("serial","cooperate","value_audit","specificity","recovery","mechanism","sparse_gate","transport","chain","routes") and (not args.panel_run or args.edit_batch<1):
        p.error("Supply --panel-run and a positive edit batch")
    if args.stage in ("crossed","recovery","mechanism","sparse_gate","transport","chain","routes","transfer_map","locker_study","query_study","trace_study","role_study","identification","binding","relay","flow","prospective","selectivity","steering","circuit_audit","signed_response"):
        if args.dim_batch not in (1,2,4,8,16) or min(args.edit_batch,args.per_cell)<1:
            p.error("Use a supported VJP batch and positive edit batch and per-cell")
        args.prompts = 4
    if args.stage in ("semantic","circuits","pathways") and not args.panel_run:
        p.error("Supply --panel-run")
    if args.stage in ("omega","vocab256","omega64","semantic","circuits","pathways"):
        from ..experiments.expanded import approved_split
        if not args.gate_run:
            p.error("Supply --gate-run for the expanded dataset")
        approved_split(args.gate_run)
        args.prompts = {"omega":2,"omega64":3,"circuits":16,"pathways":1}.get(args.stage,128)
    if args.stage in ("convergence","causal"):
        args.prompts = 1000
        if args.stage=="causal" and (not args.full_run or not args.vjp_run or
                not 1<=args.families<=50 or not 1<=args.top_k<=10):
            p.error("causal needs --full-run, --vjp-run, 1..50 families and 1..10 top-k")
    elif args.resume:
        p.error("Resume is only supported for convergence and causal")
    root = args.run_dir
    root.mkdir(parents=True,exist_ok=args.resume)
    if args.stage in ("convergence","causal"):
        from .fit_9b import guard_identity
        from . import projected
        guard_identity(root,dict(stage=args.stage,revision=REVISION,batch=args.dim_batch,
            torch=str(torch.__version__),transformers=transformers.__version__,
            corpus=digest(args.corpus),code=digest(__file__),analysis=digest(projected.__file__),
            families=args.families,top_k=args.top_k,
            full=digest(args.full_run/"full.pt") if args.full_run else None,
            projected=digest(args.vjp_run/"n1000.pt") if args.vjp_run else None),args.resume)
    logging.basicConfig(level=logging.INFO,force=True,format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(root/"progress.log"),logging.StreamHandler()])
    def status(stage,**extra):
        atomic_json(root/"status.json",dict(status=stage,**extra))
        logging.info(stage)
    try:
        status("loading")
        spec = LENSES[PROFILE]
        checkpoint = json.loads(args.manifest.read_bytes())[PROFILE]
        if checkpoint["revision"]!=REVISION or checkpoint["repo"]!=spec.hf_model_id:
            raise ValueError("Wrong checkpoint")
        corpus = json.loads(args.corpus.read_bytes())
        validate_corpus(corpus)
        texts = corpus["train"][:args.prompts]
        if not 1<=args.prompts<=len(corpus["train"]) or args.dim_batch<1:
            raise ValueError("Invalid budget")
        verify(checkpoint,Path(HF_HUB_CACHE)/"models--Qwen--Qwen3.5-9B"/"snapshots"/REVISION)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 required")
        torch.backends.cuda.matmul.allow_tf32 = False
        session = Session(PROFILE,True,revision=REVISION)
        model = jlens.from_hf(session.model.eval().requires_grad_(False),session.tok,force_bos=False)
        model.hf_model = session.model
        facts = check_model_facts(model,spec)
        cfg = session.model.config.get_text_config()
        widths = dict(delta=cfg.linear_value_head_dim,attention=cfg.head_dim)
        pre = [model.encode(t,max_length=128) for t in corpus["preflight"]]
        prompts = [model.encode(t,max_length=128) for t in texts]
        tokens = [x[0].tolist() for x in pre+prompts]
        if len(pre)<2 or min(map(len,tokens))<18 or len(set(map(tuple,tokens)))!=len(tokens):
            raise ValueError("Insufficient or overlapping tokenized inputs")
        atomic_json(root/"protocol.json",dict(stage=args.stage,revision=REVISION,facts=facts,
                    widths=widths,torch=torch.__version__,transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(),corpus_sha256=digest(args.corpus),
                    batch=args.dim_batch,preflight_count=len(pre),tokens=tokens))
        status("structural")
        for j,ids in enumerate(pre):
            rows = structural(model,ids,widths)
            atomic_json(root/f"structural_{j}.json",rows)
            if len(rows)!=32 or any(not r["passed"] or r["neurons"]!=12288 or
                    r["heads"]!=(32 if r["kind"]=="delta" else 16) for r in rows):
                raise RuntimeError("Structural checks failed")
            logging.info("Structural prompt %d/%d passed",j+1,len(pre))
        if args.stage=="review_query":
            from .review_query import run
            run(model, session, prompts, widths, root, status)
            status("review_query_complete")
            return
        if args.stage=="review_prefix":
            from .review_prefix import run
            run(model, session, prompts, widths, root, status)
            status("review_prefix_complete")
            return
        if args.stage=="review_links":
            from .review_links import run
            run(model, session, prompts, widths, root, status)
            status("review_links_complete")
            return
        if args.stage=="review_paths":
            from .review_paths import run
            run(model, session, prompts, widths, root, status)
            status("review_paths_complete")
            return
        if args.stage=="review_axes":
            from .review_axes import run
            run(model, session, prompts, widths, root, status)
            status("review_axes_complete")
            return
        if args.stage=="review_transfer":
            from .review_transfer import run
            run(model, session, prompts, widths, root, status)
            status("review_transfer_complete")
            return
        if args.stage=="review_circuit":
            from .review_circuit import run
            run(model, session, prompts, widths, root, status)
            status("review_circuit_complete")
            return
        if args.stage=="review_pair":
            from .review_pair import run
            run(model, session, prompts, widths, root, status)
            status("review_pair_complete")
            return
        if args.stage=="signed_response":
            from .signed_response import run
            run(model,session,prompts,widths,root,status)
            status("signed_response_complete")
            return
        if args.stage=="circuit_audit":
            from .circuit_audit import run
            run(model,session,prompts,widths,root,status)
            status("circuit_audit_complete")
            return
        if args.stage=="steering":
            from .steering import run
            run(model,session,prompts,widths,root,status)
            status("steering_complete")
            return
        if args.stage=="selectivity":
            from .selectivity import run
            run(model,session,prompts,widths,root,status)
            status("selectivity_complete")
            return
        if args.stage=="prospective":
            from .prospective import run
            run(model,session,prompts,widths,root,status)
            status("prospective_complete")
            return
        if args.stage=="flow":
            from .flow import run
            run(model,session,prompts,widths,root,status)
            status("flow_complete")
            return
        if args.stage=="relay":
            from .relay import run
            run(model,session,prompts,widths,root,status)
            status("relay_complete")
            return
        if args.stage=="binding":
            from .binding_study import run
            run(model,session,prompts,corpus["train"],args,root,status)
            status("binding_complete")
            return
        if args.stage=="identification":
            from .identification import run
            run(model,session,prompts,corpus["train"],args,root,status)
            status("identification_complete")
            return
        if args.stage=="role_study":
            from .role_study import run
            run(model,session,prompts,widths,args,root,status)
            status("role_study_complete")
            return
        if args.stage=="trace_study":
            from .trace_study import run
            run(model,session,prompts,widths,args,root,status)
            status("trace_study_complete")
            return
        if args.stage=="query_study":
            from .query_study import run
            run(model,session,prompts,widths,args,root,status)
            status("query_study_complete")
            return
        if args.stage=="locker_study":
            from .locker_study import run
            run(model,session,prompts,widths,args,root,status)
            status("locker_study_complete")
            return
        if args.stage=="transfer_map":
            from .transfer_map import run
            run(model,session,prompts,widths,args,root,status)
            status("transfer_map_complete")
            return
        if args.stage=="routes":
            from .routes import run
            run(model,session,prompts,widths,args,root,status)
            status("routes_complete")
            return
        if args.stage=="chain":
            from .chain import run
            run(model,session,prompts,widths,args,root,status)
            status("chain_complete")
            return
        if args.stage=="transport":
            from .transport import run
            run(model,session,prompts,widths,args,root,status)
            status("transport_complete")
            return
        if args.stage=="sparse_gate":
            from .sparse_gate import run
            run(model,session,prompts,widths,args,root,status)
            status("sparse_gate_complete")
            return
        if args.stage=="mechanism":
            from .mechanism import run
            run(model,session,prompts,widths,args,root,status)
            status("mechanism_complete")
            return
        if args.stage=="recovery":
            from .recovery import run
            run(model,session,prompts,widths,args,root,status)
            status("recovery_complete")
            return
        if args.stage=="specificity":
            from .specificity import run
            run(model,session,args,root,status)
            status("specificity_complete")
            return
        if args.stage=="value_audit":
            from .value_audit import run
            run(model,session,args,root,status)
            status("value_audit_complete")
            return
        if args.stage=="cooperate":
            from .cooperate import run
            run(model,session,args,root,status)
            status("cooperate_complete")
            return
        if args.stage=="serial":
            from .serial import run
            run(model,session,args,root,status)
            status("serial_complete")
            return
        if args.stage=="crossed":
            from .crossed import run
            run(model,session,prompts,widths,args,root,status)
            status("vram_check_complete" if args.vram_check else "crossed_complete")
            return
        if args.stage in ("localize","subsets","factual","expanded","compensation","internal","citybench","global_scan"):
            if args.stage=='citybench':
                from .citybench import run
            elif args.stage=='global_scan':
                from .global_scan import run
            elif args.stage=='internal':
                from .internal import run
            elif args.stage=='compensation':
                from .compensation import run
            elif args.stage=='expanded':
                from .expanded import run
            elif args.stage=='factual':
                from .factual import run
            else:
                from .localize import run
            if len(prompts)!=32 or (args.stage not in ('expanded','compensation','internal','global_scan') and not args.panel_run):
                raise ValueError("Supply --prompts 32 --panel-run PATH_TO_PARITY")
            run(model,session,prompts,widths,args,root,status)
            status(args.stage+"_complete")
            return
        if args.stage=="parity":
            from .parity import run
            if len(prompts)!=32:
                raise ValueError("Parity requires --prompts 32")
            run(model,session,texts,prompts,root,status)
            status("parity_complete")
            return
        if args.stage=="structural":
            status("structural_complete")
            return
        if args.stage in ("omega","vocab256","omega64","semantic","circuits","pathways"):
            from .omega import vocabulary, gpu_pilot, report
            doc = vocabulary(session.tok)
            if digest(args.corpus)!=doc["corpus_sha256"]:
                raise ValueError("Vocabulary frequencies require the original corpus")
            labels = [r["token"] for r in doc["rows"]]
            weights = session.model.lm_head.weight[labels].detach().float()
            u = weights*(1+session.model.model.norm.weight.float())
            for row,norm in zip(doc["rows"],weights.norm(dim=1).tolist()):
                row["unembedding_norm"] = norm
            atomic_json(root/"vocabulary.json",doc)
            _atomic_save(u.cpu(),str(root/"directions.pt"))
            status(args.stage)
            if args.stage=="pathways":
                from .pathways import run
                run(model,session,doc,u,widths,args,root,status)
            elif args.stage=="circuits":
                from .circuits import run
                run(model,session,prompts,doc,u,widths,args,root,status)
            elif args.stage=="omega64":
                from .semantic import audit
                audit(model,prompts,u,root)
            elif args.stage=="semantic":
                from .semantic import semantic
                semantic(model,session,root,args.panel_run,args.gate_run,doc,u,widths)
            elif args.stage=="omega":
                report(root,*gpu_pilot(model,prompts,u,root))
            else:
                matrices = estimate(model,prompts,u,args.dim_batch)
                _atomic_save(matrices,str(root/"projected256.pt"))
                atomic_json(root/"artifacts.json",{p.name:digest(p) for p in root.glob("*.pt")})
            status(args.stage+"_complete")
            return
        meta,u = concepts(session)
        atomic_json(root/"concepts.json",meta)
        _atomic_save(u.cpu(),str(root/"directions.pt"))
        if args.stage in ("convergence","causal"):
            status(args.stage)
            if args.stage=="convergence":
                projected.convergence(model,session,root,prompts,u,meta,widths,args.dim_batch)
            else:
                projected.causal(model,session,args,u,meta,widths,json.loads((root/"protocol.json").read_bytes()))
            status(args.stage+"_complete")
            return
        status("projected")
        projected = benchmark(model,prompts,u,args.dim_batch,root,"projected")
        status("full")
        full = benchmark(model,prompts,None,args.dim_batch,root,"full")
        status("comparison")
        errors = []
        for key,matrix in full.items():
            ref = u @ matrix.to(u.device)
            actual = projected[key].to(u.device)
            errors.append(dict(anchor=key,relative=error(actual,ref),
                               per_concept=[error(a,b) for a,b in zip(actual,ref)]))
        atomic_json(root/"errors.json",errors)
        ranks = rankings(model,session,full,projected,u,widths)
        atomic_json(root/"rankings.json",ranks)
        atomic_json(root/"summary.json",dict(max_relative=max(e["relative"] for e in errors),
                    comparisons=len(ranks),**{k+"_top1_agreement":sum(
                        r["linear"][0]==r[k][0] for r in ranks)/len(ranks)
                        for k in ("projected","normalized")}))
        status("comparison_complete")
    except BaseException as exc:
        logging.exception("Experiment failed")
        status("error",error=str(exc))
        raise


if __name__=="__main__":
    main()





