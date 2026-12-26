"""Causal factorization of L23 response to an isolated L19 Query edit."""

from contextlib import ExitStack

import torch

from . import crossed_patch as cp
from . import query_grad as g
from . import trace_data, trace_scan
from .identification_lens import HEADS, TASK
from .routes import chain_data


def split(p, v, gates):
    # [condition, head, destination, source] and [condition, head, token, width]
    base = p[0, ..., None]
    dp = p[1, ..., None] - base
    val = v[0, :, None]
    dv = v[1, :, None] - val
    gate = gates[0, :, :, None]
    return {
        "pattern": dp * val * gate,
        "value": base * dv * gate,
        "interaction": dp * dv * gate,
        "gate": p[1, ..., None] * v[1, :, None] * (gates[1, :, :, None] - gate),
    }


def groups(s, a):
    taken = set()
    out = {}
    for key in ("names", "letters", "objects", "asked", "other", "chat"):
        ids = set(a["groups"][key]) - taken
        out[key] = sorted(ids)
        taken.update(ids)
    taken.add(len(a["ids"]) - 1)
    out["chat"].append(len(a["ids"]) - 1)
    rest = set(range(len(a["ids"]))) - taken
    out["colors"] = [
        i for i in sorted(rest) if s.tok.decode([a["ids"][i]]).strip() in TASK[14:]
    ]
    out["remaining"] = sorted(rest - set(out["colors"]))
    if not out["colors"]:
        raise ValueError("Color tokens missing")
    return out


def capture(model, s, x, a, query):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    att = model.layers[23].self_attn
    data = {}

    def rope(_, args, kwargs):
        data["rope"] = (
            kwargs["position_embeddings"]
            if "position_embeddings" in kwargs
            else args[1]
        )

    def save(k):
        def hook(_, args, y):
            data[k] = y.clone()

        return hook

    with ExitStack() as st, g.tap(model, a["pos"], [None, query]):
        st.callback(att.register_forward_pre_hook(rope, with_kwargs=True).remove)
        for key in ("q_norm", "k_norm", "v_proj", "q_proj"):
            st.callback(getattr(att, key).register_forward_hook(save(key)).remove)
        _, _, rec = cp.forward(model, s, x, [[], []], [(23, "h")])
    q, k = apply_rotary_pos_emb(
        data["q_norm"].transpose(1, 2), data["k_norm"].transpose(1, 2), *data["rope"]
    )
    n = x.size(1)
    kv = [h * k.size(1) // q.size(1) for h in HEADS]
    scores = (q[:, HEADS].float() @ k[:, kv].float().transpose(-1, -2)) * att.scaling
    p = scores.masked_fill(
        torch.ones(n, n, device=x.device, dtype=torch.bool).triu(1), -torch.inf
    ).softmax(-1)
    v = data["v_proj"].reshape(2, n, k.size(1), -1)[:, :, kv].transpose(1, 2).float()
    gates = (
        data["q_proj"]
        .reshape(2, n, q.size(1), 2, -1)[:, :, HEADS, 1]
        .transpose(1, 2)
        .float()
        .sigmoid()
    )
    native = rec[23, "h"][:, :, HEADS].transpose(1, 2).float()
    return native, p, v, gates


def cases(native, parts, spans):
    d = native[1] - native[0]
    yield "native", d
    yield "reconstructed", sum(parts.values()).sum(2)
    for name, t in parts.items():
        yield name, t.sum(2)
    for h, number in enumerate(HEADS):
        mask = torch.zeros_like(d)
        mask[h] = 1
        for name, t in parts.items():
            yield f"H{number}_{name}", mask * t.sum(2)
        yield f"H{number}", mask * d
    total = sum(parts.values())
    for name, idx in spans.items():
        yield "source_" + name, total[:, :, idx].sum(2)
    top = total.norm(dim=-1).sum((0, 1)).topk(4).indices.tolist()
    for i in top:
        yield f"token_{i}", total[:, :, i]


@torch.no_grad()
def run_pair(model, s, a, b, bank, words, logs):
    trace_data.annotate(s, a)
    x = cp.sequence(a)
    with g.tap(model, b["pos"] if "pos" in b else a["pos"]) as tap:
        cp.forward(model, s, cp.sequence(b), [[]])
    query = tap["q"][0, a["pos"], 11].clone()
    native, p, v, gates = capture(model, s, x, a, query)
    parts = split(p, v, gates)
    spans = groups(s, a)
    axes = torch.stack(
        [
            bank[0, words.index(b[k])] - bank[0, words.index(a[k])]
            for k in ("letter", "object", "answer")
        ]
    )
    delta = native[1] - native[0]
    error = (sum(parts.values()).sum(2) - delta).norm(dim=(1, 2))
    norms = delta.norm(dim=(1, 2))
    if not error.isfinite().all() or (error > 0.1 * norms + 0.02).any():
        raise ValueError(f"Reconstruction failed {error} vs {norms}")
    meta = {"world": a["world"], "side": a["side"], "pair": a["pair"]}
    logs["attention"](
        dict(
            **meta,
            groups=spans,
            pos=a["pos"],
            error=error.tolist(),
            norm=norms.tolist(),
            patterns=p[:, :, [a["pos"], -1]].tolist(),
            source_effect={
                k: torch.einsum("htsd,chd->htsc", t[:, [a["pos"], -1]], axes).tolist()
                for k, t in parts.items()
            },
        )
    )
    idx = list(range(x.size(1)))
    jobs = list(cases(native, parts, spans))
    for restore in (False, True):
        for start in range(0, len(jobs), 10):
            chunk = jobs[start : start + 10]
            edits = []
            for _, d in chunk:
                y = native[1] - d if restore else native[0] + d
                edits.append([((23, "h", h), idx, y[i]) for i, h in enumerate(HEADS)])
            with g.tap(
                model,
                a["pos"],
                [query if restore else None] * len(chunk) + [query, None],
            ):
                logits, raw, rec = cp.forward(
                    model, s, x, edits + [[], []], [(23, "h")], generate=True
                )
            margin = trace_scan.margin(s, logits, a, b)
            z = rec[23, "h"][:, -1, HEADS].float()
            response = torch.einsum("bhd,chd->bhc", z - z[-1], axes)
            for i, (label, _) in enumerate(chunk):
                logs["mechanism"](
                    dict(
                        **meta,
                        restore=restore,
                        mode=label,
                        raw=raw[i],
                        clean=raw[-1],
                        query=raw[-2],
                        eligible=chain_data.hit(raw[-1], a),
                        switched=chain_data.hit(raw[-2], b),
                        hit=chain_data.hit(raw[i], b),
                        returned=chain_data.hit(raw[i], a),
                        shift=float(margin[i] - margin[-1]),
                        query_shift=float(margin[-2] - margin[-1]),
                        response=response[i].tolist(),
                    )
                )
