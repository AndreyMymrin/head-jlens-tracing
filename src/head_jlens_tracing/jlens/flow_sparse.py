"""Development single-head ablation and held-out whole-model prefill masks."""

import random
from contextlib import ExitStack

import torch

from . import relay_core as c
from . import relay_rank as rank
from .routes import chain_data
from .universal import mixer

HEADS = [t for t in c.sites(0, 32) if t[1] == "h"]
BUDGETS = [25, 50, 75, 90, 95, 99]


def screen(ctx):
    rows = []
    pos = list(range(len(ctx.a["ids"])))
    cases = {}
    for t in HEADS:
        x = c.get(ctx.rec["q"], t, 0, pos)
        cases[c.name(t)] = ([(t, pos, torch.zeros_like(x))], None)
    log = ctx.logs["ablation"]

    def save(row):
        log(row)
        rows.append(
            [abs(row["shift"]), torch.tensor(row["delta_qk"]).abs().mean().item()]
        )

    ctx.logs["ablation"] = save
    try:
        c.evaluate(ctx, "ablation", cases, generate=False, batch=16)
    finally:
        ctx.logs["ablation"] = log
    scores = []
    for t in HEADS:
        x = c.get(ctx.natural, t, 0, pos) - c.get(ctx.natural, t, 1, pos)
        scores.append(
            max(
                (x @ c.axis(ctx.bank, t, pair)).abs().max().item()
                for pair in (ctx.obj, ctx.color)
            )
        )
    return torch.cat([torch.tensor(rows), torch.tensor(scores)[:, None]], 1)


def choose(values, orders):
    result = {}
    for i, label in enumerate(["causal", "qk", "j"]):
        result[label] = [
            HEADS[j]
            for j in torch.stack(values).mean(0)[:, i].argsort(descending=True).tolist()
        ]
    fixed = [
        c.Q,
        *c.TRIPLE,
        *rank.FIXED["k"][4:],
        c.OPP,
        (27, "h", 2),
        (27, "h", 7),
        (30, "h", 15),
    ]
    candidates = (
        fixed
        + [x for pair in zip(orders["q"], orders["k"]) for x in pair]
        + result["causal"]
    )
    result["circuit"] = list(dict.fromkeys(t for t in candidates if t[1] == "h"))
    for j in range(3):
        result[f"random{j}"] = random.Random(99300 + j).sample(HEADS, len(HEADS))
    assert all(len(v) == len(HEADS) for v in result.values())
    return result


def masks(ranks):
    for name, order in ranks.items():
        for pct in BUDGETS:
            n = len(HEADS) - round(len(HEADS) * pct / 100)
            for mode in ["zero", "resample"]:
                yield f"{name}_{pct}_{mode}", set(order[:n]), mode


def evaluate(ctx, group, ranks, donor):
    positions = ctx.dest
    rows = list(masks(ranks)) + [("baseline", set(HEADS), "zero")]
    # Share an independent donor across the four prompts to preserve paired controls.
    for corner, r in enumerate(group):
        x = c.cp.sequence(r)
        for start in range(0, len(rows), 12):
            part = rows[start : start + 12]
            seen = set()

            def bind(l, stack, part=part, seen=seen, x=x):
                nh = 16 if l % 4 == 3 else 32
                keep = torch.tensor(
                    [
                        [(l, "h", h) in subset for h in range(nh)]
                        for _, subset, _ in part
                    ],
                    device=x.device,
                )
                resample = torch.tensor(
                    [mode == "resample" for _, _, mode in part], device=x.device
                )

                def hook(_, args):
                    if l in seen:
                        return
                    seen.add(l)
                    y = args[0]
                    z = y.reshape(len(part), x.size(1), nh, -1)
                    other = donor[l].reshape(1, x.size(1), nh, -1)
                    new = torch.where(
                        keep[:, None, :, None], z, other * resample[:, None, None, None]
                    )
                    return (new.reshape_as(y), *args[1:])

                stack.callback(
                    mixer(ctx.model.layers[l])[0].register_forward_pre_hook(hook).remove
                )

            with ExitStack() as st:
                for l in range(32):
                    bind(l, st)
                buf = c.tap(st, ctx.model)
                logits, raw, rec = c.cp.forward(
                    ctx.model,
                    ctx.s,
                    x,
                    [[] for _ in part],
                    [(l, "h") for l in (19, 23, 27, 30, 31)],
                    generate=True,
                )
                score = c.qk(buf, ctx.model.layers[23].self_attn, ctx.a)
            if len(seen) != 32:
                raise ValueError("Incomplete ablation")
            margin = c.trace_scan.margin(ctx.s, logits, ctx.a, ctx.b)
            semantic = {}
            for key, y in rec.items():
                maps = ctx.bank[key][0]
                semantic[str(key[0])] = torch.stack(
                    [
                        torch.einsum(
                            "bphd,hd->bph", y[:, positions].float(), maps[j] - maps[i]
                        )
                        for i, j in [ctx.obj, ctx.color]
                    ],
                    -1,
                ).cpu()
            for i, (label, subset, _) in enumerate(part):
                ctx.logs["sparse"](
                    {
                        "world": ctx.a["world"],
                        "corner": corner,
                        "mode": label,
                        "kept": len(subset),
                        "raw": raw[i],
                        "correct": chain_data.hit(raw[i], r),
                        "margin": float(margin[i]),
                        "qk": score[i].tolist(),
                        "semantic": {k: v[i].tolist() for k, v in semantic.items()},
                    }
                )
