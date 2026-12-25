"""Development-only receiver ranking and exhaustive test-time restoration."""

from contextlib import ExitStack, contextmanager

import torch

from . import crossed_patch as cp
from . import query_grad as g
from . import query_study as q
from .trace_data import UP

SITES = [t for t in g.r.SITES if t[:2] > (19, "h")]
KEYS = list(dict.fromkeys(t[:2] for t in SITES))
BYPASS = [t for t in g.r.SITES if t[0] >= 16 and t not in UP]
METRICS = [
    "norm",
    "difference",
    "clean",
    "pooled",
    "same",
    "future",
    "dla",
    "gradient",
    "attention",
    "qk",
]
BUDGETS = [1, 3, 8, 18, 35]


def margin(s, logits, a, b):
    target = b["answer"] if b["answer"] != a["answer"] else a["foil"]
    return q.prev.color_score(s.tok, logits, target) - q.prev.color_score(
        s.tok, logits, a["answer"]
    )


def edits(sites, data, i):
    return [
        (t, list(range(data[t[:2]].size(1))), data[t[:2]][i, :, t[2]]) for t in sites
    ]


def single(model, s, x, a, b, values, index, query=None, probe=None):
    # Compare all sites to an unedited row with identical Query in each minibatch.
    effects = []
    semantic = []
    for start in range(0, len(SITES), 24):
        jobs = [[v] for v in edits(SITES[start : start + 24], values, index)]
        jobs += [[] for _ in range(25 - len(jobs))]
        with g.tap(model, a.get("pos", 0), [query] * 25 if query is not None else None):
            logits, _, cache = cp.forward(
                model, s, x, jobs, [(30, "h")] if probe is not None else ()
            )
        if probe is not None:
            scores = cache[30, "h"][:, -1, 21].float() @ probe
            semantic.append(scores[-1] - scores[: min(24, len(SITES) - start)])
        score = margin(s, logits, a, b)
        effects.append(score[: min(24, len(SITES) - start)] - score[-1])
    return (
        (torch.cat(effects), torch.cat(semantic))
        if probe is not None
        else torch.cat(effects)
    )


@contextmanager
def patterns(model):
    # Reconstruct full-attention scores in full precision including rotary position.
    out = {}
    with ExitStack() as stack:

        def bind(l):
            att = model.layers[l].self_attn

            def save(_, args, kwargs):
                out[l, "rope"] = (
                    kwargs["position_embeddings"]
                    if "position_embeddings" in kwargs
                    else args[1]
                )

            stack.callback(att.register_forward_pre_hook(save, with_kwargs=True).remove)
            for k in ("q", "k"):

                def hook(_, args, y, key=k):
                    out[l, key] = y

                stack.callback(
                    getattr(att, k + "_norm").register_forward_hook(hook).remove
                )

        for l in (23, 27, 31):
            bind(l)
        yield out


def attention(model, out, l):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    query, key = apply_rotary_pos_emb(
        out[l, "q"].transpose(1, 2), out[l, "k"].transpose(1, 2), *out[l, "rope"]
    )
    key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    z = (query.float() @ key.float().transpose(-2, -1)) * model.layers[
        l
    ].self_attn.scaling
    mask = torch.ones_like(z[0, 0], dtype=torch.bool).triu(1)
    p = z.masked_fill(mask, -torch.inf).softmax(-1)
    # Max over destination positions. Center QK to remove softmax-invariant offsets.
    dz = (z[0] - z[2]).masked_fill(mask, 0)
    dz = dz - dz.sum(-1, keepdim=True) / (~mask).sum(-1, keepdim=True)
    return (p[0] - p[2]).abs().sum(-1).amax(-1), dz.masked_fill(mask, 0).abs().amax(
        (-1, -2)
    )


@torch.enable_grad()
def gradients(model, s, x, a, b, query):
    hidden = {}
    with ExitStack() as st, g.tap(model, a["pos"], [query]):

        def bind(key):
            l, k = key

            def save(v):
                if not hidden:
                    v.requires_grad_(True)
                hidden[key] = v

            if k == "h":
                h = g.mixer(model.layers[l])[0].register_forward_pre_hook(
                    lambda _, args: save(args[0])
                )
            else:
                h = model.layers[l].mlp.register_forward_hook(
                    lambda _, args, y: save(y)
                )
            st.callback(h.remove)

        for key in KEYS:
            bind(key)
        logits = (
            s.model(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
        grad = torch.autograd.grad(
            margin(s, logits, a, b).sum(), [hidden[k] for k in KEYS]
        )
    return dict(zip(KEYS, grad))


def delta_scores(dz, axes):
    return torch.einsum("phd,rchd->phrc", dz.float(), axes.float())


def contrasts(bank, idx):
    return {k: v[:, idx[1::2]] - v[:, idx[::2]] for k, v in bank.items()}


def features(model, s, rec, axes, grad, out, a, b):
    def readout(word):
        ids = sorted(
            {
                s.tok.encode(t, add_special_tokens=False)[0]
                for t in (word, word.capitalize())
            }
        )
        return s.model.lm_head.weight[ids].float().mean(0)

    u = (readout(b["answer"]) - readout(a["answer"])) * (
        1 + s.model.model.norm.weight.detach().float()
    )
    vals = []
    for key in KEYS:
        l, k = key
        v = rec[key]
        z = v[2].float()
        dz = v[0].float() - z
        w = axes[key][:, 2]
        lens = torch.einsum("phd,rhd->hrp", dz, w).abs().amax(-1)
        clean = (z * w[0]).sum(-1).abs().amax(0)
        direct = u @ g.mixer(model.layers[l])[0].weight.float() if k == "h" else u
        dla = (dz[-1] * direct.reshape_as(dz[-1])).sum(-1).abs()
        attr = (dz * grad[key].float().reshape_as(dz)).sum((0, 2)).abs()
        att, qk = (
            attention(model, out, l)
            if k == "h" and l % 4 == 3
            else (torch.zeros_like(attr),) * 2
        )
        vals.append(
            torch.stack(
                [
                    z.norm(dim=-1).amax(0),
                    dz.norm(dim=-1).amax(0),
                    clean,
                    *lens.T,
                    dla,
                    attr,
                    att,
                    qk,
                ],
                1,
            )
        )
    return torch.cat(vals)


def zscore(x):
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-8)


def freeze(all_features, patch, bypass):
    if not all_features:
        return {"ranks": {}, "scores": {}, "bypass": []}
    f = torch.stack(all_features).mean(0)
    scores = dict(zip(METRICS, f.T))
    if patch:
        p = torch.stack(patch).abs().mean(0)
        scores["direct"] = p[2]
        scores["brs"] = zscore(p[0]) + zscore(p[2]) - zscore(p[1])
    eligible = [i for i, (l, k, h) in enumerate(SITES) if l % 4 == 3 and k == "h"]

    def order(score, which):
        if not torch.isfinite(score).all():
            raise ValueError("Non-finite ranking")
        return [
            which[i]
            for i in score[which].argsort(descending=True, stable=True).tolist()
        ]

    ranks = {
        k: order(v, eligible if k in ("attention", "qk") else list(range(len(SITES))))
        for k, v in scores.items()
    }
    joint = zscore(scores["qk"][eligible]) + zscore(scores["pooled"][eligible])
    ranks["qk_j"] = [eligible[i] for i in joint.argsort(descending=True).tolist()]
    b = torch.stack(bypass).mean(0)
    choices = order(b, list(range(len(BYPASS))))
    return {
        "ranks": ranks,
        "scores": {k: v.tolist() for k, v in scores.items()},
        "bypass": [BYPASS[i] for i in choices[:6]],
        "bypass_scores": b.tolist(),
        "attention_pool": eligible,
    }


def map_response(rec, clean, axes, i, j, keys):
    # Store signed final and maximum-magnitude changes with the peak token.
    result = []
    for k in keys:
        d = delta_scores(rec[k][i].float() - clean[k][j].float(), axes[k])
        peak = d.abs().argmax(0, keepdim=True)
        result.append(torch.stack([d[-1], d.gather(0, peak)[0], peak[0].float()], -1))
    return torch.cat(result)


def maps_for_bypass(rec, axes):
    keys = list(dict.fromkeys(t[:2] for t in BYPASS))
    data = map_response(rec, rec, axes, 1, 2, keys)
    # L17H5 itself is clamped, exclude it from downstream rankings.
    sites = [t for t in g.r.SITES if t[:2] in keys]
    return data[[sites.index(t) for t in BYPASS]]
