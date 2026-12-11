"""Structural and held-out directional audits for position-pooled head J-lens.

Finite differences perturb one head at one position. Targets sum the valid
final residual positions, matching the target pooling in the fitted estimator.
The answer-boundary audit instead targets only the final position and is
explicitly an extrapolation outside the estimator's fitted position mask.
Agreement is a diagnostic: the fitted map averages over different source sites.
"""
from collections import defaultdict
import csv
import json
import logging
from statistics import mean

import torch
import torch.nn.functional as F

from .merlo.hooks import AnchorRecorder
from ..experiments.pipeline import save


def relative(a, b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-12))


def pooled_forward(model, ids, target_mode="pooled"):
    with AnchorRecorder(model.layers, out_at=[model.n_layers-1]) as recorder:
        model.forward(ids)
    value = recorder.activations["out",model.n_layers-1][0].float()
    return value[16:-1].sum(0) if target_mode == "pooled" else value[-1]


def perturb(model, ids, layer, position, head_slice, direction, epsilon, target_mode="pooled"):
    def hook(module, inputs):
        value = inputs[0].clone()
        value[:,position,head_slice] += (epsilon*direction).to(value)
        return (value, *inputs[1:])
    handle = model.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            return pooled_forward(model, ids, target_mode)
    finally:
        handle.remove()


def local_gradients(model, ids, layers, cotangent, include_attn=False, target_mode="pooled"):
    with AnchorRecorder(model.layers, zin_at=layers,
                        attn_at=layers if include_attn else [],
                        out_at=[model.n_layers-1], root_graph=True) as recorder, torch.enable_grad():
        model.forward(ids)
        value = recorder.activations["out",model.n_layers-1][0].float()
        target = value[16:-1].sum(0) if target_mode == "pooled" else value[-1]
        anchors = [("zin", l) for l in layers]
        if include_attn:
            anchors += [("attn",l) for l in layers]
        grads = torch.autograd.grad(target.dot(cotangent), [recorder.activations[a] for a in anchors])
        values = {a:recorder.activations[a].detach() for a in anchors}
        return values, {a:g.detach() for a,g in zip(anchors,grads)}


def preflight(model, spec, text, root):
    from .fit_9b import atomic_json
    ids = model.encode(text,max_length=128)
    generator = torch.Generator().manual_seed(7)
    cotangent = F.normalize(torch.randn(model.d_model,generator=generator),dim=0).to(ids.device)
    values, grads = local_gradients(model,ids,spec.jz_source_layers,cotangent,include_attn=True)
    report = {}
    for layer in spec.jz_source_layers:
        weight = model.layers[layer].self_attn.o_proj.weight.detach().float()
        z = values["zin",layer].float()
        total = sum(F.linear(z[...,spec.head_slice(h)],weight[:,spec.head_slice(h)])
                    for h in range(spec.n_heads))
        additivity = relative(total,F.linear(z,weight))
        chain = relative(grads["zin",layer],grads["attn",layer].float() @ weight)
        report[layer] = dict(additivity_relative_error=additivity,chain_rule_relative_error=chain)
    atomic_json(root/"preflight.json",report)
    if any(not (r["additivity_relative_error"] < 1e-5 and r["chain_rule_relative_error"] < .03)
           for r in report.values()):
        raise RuntimeError("Anchor/additivity preflight failed; inspect preflight.json")
    logging.info("Preflight passed: frozen model, head additivity and local chain rule at all attention layers")


def comparison(prediction, observed):
    return dict(cosine=float(F.cosine_similarity(prediction[None],observed[None],dim=-1)[0]),
                relative_error=relative(prediction,observed))


def validation_texts(model, natural):
    from ..experiments.three_hop import dataset,scene
    records = [("corpus",i,model.encode(t,max_length=128)) for i,t in enumerate(natural)]
    for i, family in enumerate(dataset()["development"][:len(natural)]):
        segments,_ = scene(family,0,i%2,False)
        rendered = model.tokenizer.apply_chat_template(
            [{"role":"user","content":"".join(t for t,_ in segments)}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids = model.encode(rendered,max_length=512)
        if ids.shape[1] >= 512:
            raise ValueError("Task validation prompt may be truncated")
        records.append(("task_development",i,ids))
    return records


def evaluate(model,spec,lens,natural,root):
    from .fit_9b import atomic_json
    items = root/"validation_items"
    items.mkdir(exist_ok=True)
    generator = torch.Generator().manual_seed(19)
    manifest = []
    expected_paths = []
    for domain,index,ids in validation_texts(model,natural):
        manifest.append(dict(domain=domain,index=index,input_ids=ids[0].tolist()))
        cotangent = F.normalize(torch.randn(model.d_model,generator=generator),dim=0).to(ids.device)
        values,grads = local_gradients(model,ids,spec.jz_source_layers,cotangent)
        _,last_grads = local_gradients(model,ids,spec.jz_source_layers,cotangent,target_mode="last")
        # Four prompts cover every head in each layer. Smaller smoke runs cover a subset.
        heads = [(index*4+h)%spec.n_heads for h in range(4)]
        for layer in spec.jz_source_layers:
            matrix = lens.jacobians[layer].float().to(ids.device)
            weight = model.layers[layer].self_attn.o_proj.weight.detach().float()
            for head in heads:
                sl = spec.head_slice(head)
                for position_name,position in (("middle",max(16,ids.shape[1]//2)),("answer_boundary",ids.shape[1]-1)):
                    path = items/f"{domain}-{index}-L{layer}H{head}-{position_name}.json"
                    expected_paths.append(path)
                    # Consume the RNG even when resuming an already completed item.
                    direction = F.normalize(torch.randn(spec.head_dim,generator=generator),dim=0).to(ids.device)
                    direction *= values["zin",layer][0,position,sl].float().norm().clamp_min(1e-6)
                    if path.exists():
                        continue
                    predicted = matrix[:,sl] @ direction
                    direct = weight[:,sl] @ direction
                    wrong_head = matrix[:,spec.head_slice((head+1)%spec.n_heads)] @ direction
                    target_mode = "last" if position_name == "answer_boundary" else "pooled"
                    reference_grads = last_grads if target_mode == "last" else grads
                    exact_scalar = float(reference_grads["zin",layer][0,position,sl].float().dot(direction))
                    finite = []
                    for epsilon in (.1,.2):
                        plus = perturb(model,ids,layer,position,sl,direction,epsilon,target_mode)
                        minus = perturb(model,ids,layer,position,sl,direction,-epsilon,target_mode)
                        finite.append((plus-minus)/(2*epsilon))
                    if not all(torch.isfinite(x).all() for x in [predicted,direct,wrong_head,*finite]):
                        raise FloatingPointError("Nonfinite validation response")
                    row = dict(domain=domain,prompt=index,layer=layer,head=head,
                               position=position_name,target_mode=target_mode,token_position=position,seq_len=ids.shape[1],
                               direction_norm=float(direction.norm()),exact_vjp=exact_scalar,
                               finite_difference_stability=relative(finite[0],finite[1]),
                               fd_norm=float(finite[0].norm()),
                               fd_projected=float(finite[0].dot(cotangent)),
                               fd_projected_large=float(finite[1].dot(cotangent)),
                               j_projected=float(predicted.dot(cotangent)),
                               j=comparison(predicted,finite[0]),
                               direct=comparison(direct,finite[0]),
                               wrong_head=comparison(wrong_head,finite[0]))
                    atomic_json(path,row)
            logging.info("Validation %s prompt %d/%d layer %d complete",domain,index+1,len(natural),layer)
            del matrix
        del values,grads,last_grads
    save(root/"validation_prompts.json",manifest)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in expected_paths]
    save(root/"validation.json",records)
    summary = []
    grouped = defaultdict(list)
    for row in records:
        grouped[row["domain"],row["position"],row["layer"]].append(row)
    for (domain,position,layer),rows in grouped.items():
        out = dict(domain=domain,position=position,layer=layer,n=len(rows),
                   mean_fd_stability=mean(r["finite_difference_stability"] for r in rows),
                   mean_fd_norm=mean(r["fd_norm"] for r in rows))
        for method in ("j","direct","wrong_head"):
            for metric in ("cosine","relative_error"):
                out[f"{method}_{metric}"] = mean(r[method][metric] for r in rows)
        summary.append(out)
    save(root/"validation_summary.json",summary)
    with (root/"validation_summary.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
