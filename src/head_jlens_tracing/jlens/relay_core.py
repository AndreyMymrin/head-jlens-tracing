"""Common worlds, prefill measurements and receiver-conditioned derivatives."""

import logging
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import (
    binding_data as bd,
)
from . import (
    crossed_fit,
    trace_scan,
)
from . import (
    crossed_patch as cp,
)
from . import (
    query_grad as g,
)
from .identification_lens import HEADS
from .routes import chain_data
from .universal import mixer

log = logging.getLogger(__name__)
TRIPLE = [(23, "h", i) for i in HEADS]
Q = (19, "h", 11)
OPP = (20, "h", 14)


def sites(lo, hi):
    return [
        (l, k, h)
        for l in range(lo, hi)
        for k in ("h", "m")
        for h in range(1 if k == "m" else 16 if l % 4 == 3 else 32)
    ]


def name(t):
    l, k, h = t
    return f"L{l}H{h}" if k == "h" else f"MLP{l}"


def panel(dev=64, test=96, offset=97400):
    rows = []
    for i in range(-dev, test):
        world = offset + i
        a, b = [bd.scene(world, "D:neutral", j) for j in range(2)]
        c = bd.scene(world, "source", 1)
        d = dict(
            c,
            name=b["name"],
            letter=b["letter"],
            object=b["object"],
            query=b["query"],
            question=c["question"].replace(c["query"], b["query"]),
            answer=a["answer"],
            aliases=a["aliases"],
        )
        for j, r in enumerate([a, b, c, d]):
            rows.append(
                dict(
                    r,
                    id=len(rows),
                    pair=len(rows) // 2,
                    side=j % 2,
                    rel="original" if j < 2 else "remapped",
                    split="dev" if i < 0 else "test",
                )
            )
    return rows


def schedule(rows):
    counts = {}
    chosen = {"dev": [], "test": []}
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        split = group[0]["split"]
        results = []
        for label, j, k in [
            ("q", 0, 1),
            ("k", 0, 2),
            ("q_reverse", 2, 3),
            ("k_reverse", 1, 3),
        ]:
            success = group[j]["ok"] and group[k]["ok"]
            v = counts.setdefault(split + "_" + label, [0, 0])
            v[0] += int(success)
            v[1] += 1
            results.append(success)
        if all(results):
            chosen[split].append(i)
    return counts, {k: v[: 16 if k == "dev" else 24] for k, v in chosen.items()}


def fit(model, s, prompts, widths, extra=()):
    words = bd.ITEMS + bd.TASK[14:] + list(extra)
    weight = s.model.lm_head.weight.detach()
    u = torch.stack(
        [
            weight[s.tok.encode(" " + w, add_special_tokens=False)].float().mean(0)
            for w in words
        ]
    ) * (1 + s.model.model.norm.weight.detach().float())
    bank = crossed_fit.fit_chunk(model, prompts, u, widths, 8)
    return words, {k: F.normalize(v.cuda(), dim=-1) for k, v in bank.items()}, u


def get(rec, t, row, pos):
    l, k, h = t
    if k == "m":
        return rec["mlp", l][row, pos].float()
    return (
        rec["z", l][row, pos]
        .reshape(len(pos), 16 if l % 4 == 3 else 32, -1)[:, h]
        .float()
    )


def axis(bank, t, pair, omega=0):
    x, y = pair
    w = bank[t[:2]][omega, :, t[2]]
    return w[y] - w[x]


def qk(buf, att, a):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    q, k = apply_rotary_pos_emb(
        buf["q"].transpose(1, 2), buf["k"].transpose(1, 2), *buf["rope"]
    )
    kv = [h * k.size(1) // 16 for h in HEADS]
    if not torch.is_grad_enabled():
        logits = (
            q[:, HEADS, a["pos"] :].float() @ k[:, kv].float().transpose(-1, -2)
        ) * att.scaling
        idx = torch.arange(k.size(2), device=k.device)
        mask = idx[None, :] > idx[a["pos"] :, None]
        buf["mass"] = logits.masked_fill(mask, -torch.inf).softmax(-1)[
            ..., a["sources"]
        ]
    k = k[:, kv][:, :, a["sources"]].float()
    return (
        q[:, HEADS, a["pos"] :].float() * (k[:, :, 1] - k[:, :, 0]).unsqueeze(2)
    ).sum(-1) * att.scaling


def tap(st, model):
    att = model.layers[23].self_attn
    buf = {}

    def rope(_, args, kw):
        if "rope" not in buf:
            buf["rope"] = (
                kw["position_embeddings"] if "position_embeddings" in kw else args[1]
            )

    st.callback(att.register_forward_pre_hook(rope, with_kwargs=True).remove)
    for k in ("q", "k"):

        def save(_, args, y, key=k):
            if key not in buf:
                buf[key] = y

        st.callback(getattr(att, k + "_norm").register_forward_hook(save).remove)
    return buf


@torch.enable_grad()
def derivatives(model, s, a, b, bank, obj, color):
    keys = list(dict.fromkeys(t[:2] for t in sites(0, 23)))
    hidden = {}
    with ExitStack() as st:
        buf = tap(st, model)

        def bind(key):
            l, k = key

            def save(y):
                if not hidden:
                    y.requires_grad_(True)
                hidden[key] = y

            handle = (
                mixer(model.layers[l])[0].register_forward_pre_hook(
                    lambda _, args: save(args[0])
                )
                if k == "h"
                else model.layers[l].mlp.register_forward_hook(
                    lambda _, args, y: save(y)
                )
            )
            st.callback(handle.remove)

        for k in keys + [(23, "h")]:
            bind(k)
        x = cp.sequence(a)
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
        h = hidden[23, "h"][0, a["pos"]].reshape(16, -1)[0].float()
        targets = {
            "object": h @ axis(bank, TRIPLE[0], obj),
            "color": h @ axis(bank, TRIPLE[0], color),
            "qk": qk(buf, model.layers[23].self_attn, a)[0, 0, 0],
            "margin": trace_scan.margin(s, logits, a, b).sum(),
        }
        out = {}
        for i, (key, v) in enumerate(targets.items()):
            grad = torch.autograd.grad(v, [hidden[k] for k in keys], retain_graph=i < 3)
            out[key] = {
                ("z" if k == "h" else "mlp", l): g0.detach()
                for (l, k), g0 in zip(keys, grad)
            }
    return out


def evaluate(ctx, category, cases, generate=True, global_scan=False, batch=12):
    model, s, a, b = ctx.model, ctx.s, ctx.a, ctx.b
    x = cp.sequence(a)
    dest = ctx.dest
    read = (
        list(dict.fromkeys(t[:2] for t in sites(0, 32))) if global_scan else [(23, "h")]
    )
    entries = list(cases.items())
    for start in range(0, len(entries), batch):
        part = entries[start : start + batch]
        edits = [v[0] for _, v in part] + [[]]
        queries = [v[1] for _, v in part] + [None]
        with ExitStack() as st, g.tap(model, a["pos"], queries):
            buf = tap(st, model)
            seen = []

            def neurons(_, args, seen=seen, part=part):
                if seen:
                    return
                seen.append(True)
                z = args[0].clone()
                for i, (_, case) in enumerate(part):
                    if len(case) > 2:
                        ids, val = case[2]
                        z[i, a["pos"], ids] = val.to(z)
                return (z, *args[1:])

            if any(len(case) > 2 for _, case in part):
                st.callback(
                    model.layers[19]
                    .mlp.down_proj.register_forward_pre_hook(neurons)
                    .remove
                )
            logits, raw, rec = cp.forward(model, s, x, edits, read, generate=generate)
            score = qk(buf, model.layers[23].self_attn, a)
        margin = trace_scan.margin(s, logits, a, b)
        z = rec[23, "h"][:, dest].float()[:, :, HEADS]
        responses = torch.stack(
            [
                torch.einsum(
                    "bphd,hd->bph",
                    z - z[-1],
                    torch.stack([axis(ctx.bank, t, pair) for t in TRIPLE]),
                )
                for pair in (ctx.obj, ctx.color)
            ],
            -1,
        )
        if global_scan:
            changes = []
            for key in read:
                rec0 = rec[key]
                delta = rec0[:, dest].float() - rec0[-1:, dest].float()
                maps = ctx.bank[key][0]
                changes.append(
                    torch.stack(
                        [
                            torch.einsum("bphd,hd->bhp", delta, maps[j] - maps[i])
                            for i, j in [ctx.obj, ctx.color]
                        ],
                        -1,
                    )
                )
            scan = torch.cat(changes, dim=1).cpu()
        for i, (label, _) in enumerate(part):
            row = {
                "world": a["world"],
                "mode": label,
                "shift": float(margin[i] - margin[-1]),
                "clean_margin": float(margin[-1]),
                "raw": raw[i],
                "clean": raw[-1],
                "eligible": chain_data.hit(raw[-1], a) if generate else None,
                "correct": chain_data.hit(raw[i], a) if generate else None,
                "hit": chain_data.hit(raw[i], b) if generate else None,
                "qk": score[i].tolist(),
                "delta_qk": (score[i] - score[-1]).tolist(),
                "semantic": responses[i].tolist(),
            }
            if category != "importance":
                row["mass"] = buf["mass"][i].tolist()
                row["baseline_mass"] = buf["mass"][-1].tolist()
            if global_scan:
                if not scan[i].isfinite().all():
                    raise ValueError("Invalid semantic scan")
                row["scan"] = scan[i].half().float().tolist()
            ctx.logs[category](row)
