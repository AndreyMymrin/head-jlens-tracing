"""Position-specific head readouts and matched activation interpolation for Llama."""
import csv
import logging
import random
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from statistics import mean

import torch

from ..datasets.boxes import COLORS
from ..jlens.merlo.config import LENSES, jz_path
from ..jlens.merlo.hooks import has_o_proj
from ..jlens.merlo.model import check_model_facts, load_jz
from ..jlens.merlo.provenance import file_digest
from ..jlens.merlo.readout import all_heads_transported
from .pipeline import append, pairs, parse, rows, save


def token(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected a single token for {text!r}, got {ids}")
    return ids[0]


def changed_pairs(root, split):
    for key, (_, a), (_, b) in pairs(rows(root/f"dataset/{split}.jsonl")):
        if a["answer"] != b["answer"]:
            yield key, a, b


def positions(session, ids, person):
    label = token(session.tok, " " + person)
    matches = (ids[0] == label).nonzero().flatten()
    if not len(matches):
        raise ValueError(f"Cannot locate question subject {person}")
    return [int(matches[-1]), ids.shape[1]-1]


@contextmanager
def patch(layer, head_slice, pos, target):
    def edit(module, args):
        z = args[0]
        if z.shape[1] <= pos:
            return
        z = z.clone()
        z[0, pos, head_slice] = target
        return (z, *args[1:])
    handle = layer.self_attn.o_proj.register_forward_pre_hook(edit)
    try:
        yield
    finally:
        handle.remove()


def capture(model, ids, pos):
    writes = {}
    def recorder(layer):
        def hook(module, args):
            writes[layer] = args[0][0, pos].clone()
        return hook
    with ExitStack() as stack:
        for i, block in enumerate(model.model.layers):
            if not has_o_proj(block):
                continue
            handle = block.self_attn.o_proj.register_forward_pre_hook(recorder(i))
            stack.callback(handle.remove)
        logits = model(ids, use_cache=False).logits[0,-1].float()
    return writes, logits


def head_scores(model, lens, spec, layer, z, ids):
    vec = all_heads_transported(lens.jacobians[layer], z, spec, arm="jhead")
    # Llama's unembedding is final RMSNorm followed by a bias-free linear map.
    weight = model.lm_head.weight[ids]
    return (model.model.norm(vec.to(weight.dtype)) @ weight.T).float()


def trace(session, root, model_id):
    import jlens
    model = session.model
    spec = next(spec for spec in LENSES.values() if spec.hf_model_id == model_id)
    wrapped = jlens.from_hf(model, session.tok, force_bos=False)
    wrapped.hf_model = model
    check_model_facts(wrapped, spec)
    path = jz_path(spec, n_prompts=1000)
    lens = load_jz(spec, path)
    save(root/"lens.json", dict(spec=spec.key, sha256=file_digest(path), n_prompts=lens.n_prompts))
    for layer in lens.source_layers:
        lens.jacobians[layer] = lens.jacobians[layer].to(model.device)
    totals = defaultdict(float)
    for count, (key, a, b) in enumerate(changed_pairs(root,"train"), 1):
        ids = [token(session.tok," "+q["bridge"]) for q in (a,b)]
        for sign, q in ((1,a),(-1,b)):
            prompt = session.tokens(q)
            writes, _ = capture(model,prompt,positions(session,prompt,q["person"]))
            for layer in lens.source_layers[:-1]:
                for pos in range(2):
                    scores = head_scores(model,lens,spec,layer,writes[layer][pos],ids)
                    for head, value in enumerate((scores[:,0]-scores[:,1]).tolist()):
                        totals[layer,head,pos] += sign*value
        logging.info("selection train pair %d",count)
    layer, head, pos = max(totals,key=totals.get)
    others = sorted(h for h in range(spec.n_heads) if h != head)
    control = random.Random(42).choice(others)
    save(root/"selection.json", dict(layer=layer,head=head,position=["question_subject","answer_boundary"][pos],
                                    control=control, training_pairs=count))
    effects = defaultdict(lambda: defaultdict(list))
    for index, (key,a,b) in enumerate(changed_pairs(root,"test"),1):
        family, color_swap, person = key
        prompt, donor = session.tokens(a), session.tokens(b)
        pa,pb = positions(session,prompt,person)[pos], positions(session,donor,person)[pos]
        base, logits = capture(model,prompt,[pa,prompt.shape[1]-1])
        other,_ = capture(model,donor,[pb])
        bridge_ids = [token(session.tok," "+q["bridge"]) for q in (a,b)]
        color_ids = [token(session.tok,q["answer"]) for q in (a,b)]
        raw_base, raw_donor = session.answer(prompt), session.answer(donor)
        correct = parse(raw_base,COLORS)==a["answer"] and parse(raw_donor,COLORS)==b["answer"]
        for role,h in (("candidate",head),("control",control)):
            sl = spec.head_slice(h)
            for alpha in (0.,.25,.5,.75,1.):
                target = torch.lerp(base[layer][0,sl].float(),other[layer][0,sl].float(),alpha)
                with patch(model.model.layers[layer],sl,pa,target.to(base[layer].dtype)):
                    moved, output = capture(model,prompt,[prompt.shape[1]-1])
                    raw = session.answer(prompt)
                if alpha == 0:
                    torch.testing.assert_close(output,logits)
                    if raw != raw_base:
                        raise ValueError("Zero patch changed generated text")
                delta = float((output[color_ids[1]]-output[color_ids[0]]) -
                              (logits[color_ids[1]]-logits[color_ids[0]]))
                record = dict(family=family,color_swap=color_swap,person=person,role=role,
                              alpha=alpha,baseline_correct_pair=correct,baseline=raw_base,
                              donor=raw_donor,generated=raw,donor_color=b["answer"],
                              recipient_color=a["answer"],color_margin_change=delta)
                append(root/"transfer.jsonl",record)
                effects[role,alpha][family].append(delta)
                for downstream in lens.source_layers:
                    if downstream <= layer:
                        continue
                    scores = head_scores(model,lens,spec,downstream,moved[downstream][0],bridge_ids)
                    append(root/"downstream.jsonl",dict(family=family,color_swap=color_swap,person=person,
                           role=role,alpha=alpha,layer=downstream,donor_box=b["bridge"],
                           recipient_box=a["bridge"],head_margins=(scores[:,1]-scores[:,0]).tolist()))
        logging.info("transfer test pair %d",index)
    rng = random.Random(42)
    with (root/"summary.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["role","alpha","families","mean_color_margin_change","bootstrap_low","bootstrap_high"])
        for (role,alpha),families in effects.items():
            values = [mean(v) for v in families.values()]
            boot = sorted(mean(rng.choices(values,k=len(values))) for _ in range(2000))
            writer.writerow([role,alpha,len(values),mean(values),boot[49],boot[1949]])
