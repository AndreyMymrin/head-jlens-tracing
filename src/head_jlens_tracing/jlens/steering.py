"""Donor-independent semantic steering and conditional H4 recovery."""

import logging
import random
from collections import defaultdict
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import binding_data as bd
from . import relay_core as c
from . import selectivity as sel
from .routes import chain_data, m

TASKS = ("color", "object", "locker")
NEW = ["bag", "jar", "box", "toy", "map", "card"]
SIZES = (1, 2, 4, 8, 16, 32)
H4 = (27, "h", 4)
log = logging.getLogger(__name__)


def panel():
    rows = []
    for family, start, size in [("base", 150000, 160), ("novel", 151000, 48)]:
        for task in TASKS:
            for i in range(-48 if family == "base" else 0, size):
                seed = start + i
                for j in range(2):
                    a = bd.scene(seed, "D:neutral", j)
                    facts = a["question"].split(a["query"])[0]
                    if family == "novel":
                        items = random.Random(seed).sample(NEW, 3)
                        for old, new in zip(a["items"], items):
                            facts = facts.replace(
                                "a " + old + ".", "a " + new + "."
                            ).replace("The " + old + " is", "The " + new + " is")
                        a.update(items=items, subjects=items, object=items[j])
                        facts += "Eve has locker W. Locker W contains a drum. The drum is orange. "
                    a.update(color=a["answer"], locker=a["letter"])
                    question = {
                        "object": f"What object is in {a['name']}'s locker? Reply with the object only.",
                        "locker": f"Which locker does {a['name']} have? Reply with the letter only.",
                        "color": a["query"] + " Reply with the color only.",
                    }[task]
                    rows.append(
                        dict(
                            a,
                            id=len(rows),
                            pair=len(rows) // 2,
                            rel=family + "_" + task,
                            split="dev" if i < 0 else "test",
                            country=a["object"],
                            question=facts + question,
                            answer=a[task],
                            aliases=[a[task]],
                        )
                    )
    return rows


def unit(v):
    return F.normalize(v.flatten(), dim=0).reshape(1, -1)


def axis(maps, labels, key):
    a, b = labels[key]
    return unit(maps[b] - maps[a])


def budget(k, policy):
    return k**-0.5 if policy == "total" else 1.0


def steering(ctx, order, readouts, probe, scale, multi):
    pos = [ctx.a["pos"]]
    labels = {key: [ctx.words.index(x[key]) for x in [ctx.a, ctx.b]] for key in TASKS}
    sites = list(dict.fromkeys([sel.H] + (order[:32] if multi else [])))
    raw = {}
    directions = {}
    generator = torch.Generator(device=ctx.u.device).manual_seed(ctx.a["world"])
    for t in sites:
        x = c.get(ctx.rec[0], t, 0, pos)
        raw[t] = x
        maps = {"j": ctx.bank[t[:2]][0, :, t[2]], "direct": readouts[t]}
        if t == sel.H:
            maps.update(probe=probe[0], mean=probe[1])
        for method, w in maps.items():
            for key in TASKS:
                directions[t, method, key] = axis(w, labels, key)
        for j in range(3):
            directions[t, "random" + str(j), "any"] = unit(
                torch.randn(x.shape, generator=generator, device=x.device)
            )
    cases = {}
    for (t, method, key), v in directions.items():
        if t != sel.H:
            continue
        if (
            key == "object"
            and ctx.a["rel"].startswith("novel")
            and method in ("probe", "mean")
        ):
            continue
        for alpha in (0.25, 0.5, 1.0, 2.0):
            cases[f"{method}_{key}_{alpha}"] = [(t, pos, raw[t] + alpha * scale * v)]
    # Donor activation enters the explicitly labelled reference only.
    d = sel.values(ctx, sel.H)[1] - raw[sel.H]
    cases["natural"] = [(sel.H, pos, raw[sel.H] + d)]
    for key in TASKS:
        v = directions[sel.H, "j", key]
        cases["projection_" + key] = [(sel.H, pos, raw[sel.H] + (d * v).sum() * v)]
    sel.evaluate(ctx, "single", cases)
    if not multi:
        return
    cases = {}
    for k in SIZES:
        for policy in ("total", "each"):
            for method in ("j", "direct", "random0"):
                for key in TASKS if method != "random0" else ["any"]:
                    for alpha in (0.5, 1.0):
                        edits = []
                        for t in order[:k]:
                            z = raw[t] + directions[t, method, key] * (
                                scale * alpha * budget(k, policy)
                            )
                            edits.append((t, pos, z))
                        cases[f"{method}_{key}_{k}_{policy}_{alpha}"] = edits
        cases[f"natural_{k}"] = [(t, pos, sel.values(ctx, t)[1]) for t in order[:k]]
    sel.evaluate(ctx, "multi", cases)


def zero(ctx, t):
    pos = ctx.dest
    return t, pos, torch.zeros_like(c.get(ctx.rec[0], t, 0, pos))


def reconstruct(ctx, edits):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    block = ctx.model.layers[27]
    att = block.self_attn
    data = {}

    def pre(_, args, kw):
        data["rope"] = (
            kw["position_embeddings"] if "position_embeddings" in kw else args[1]
        )
        data["x"] = args[0] if args else kw["hidden_states"]

    with ExitStack() as st:
        st.callback(att.register_forward_pre_hook(pre, with_kwargs=True).remove)
        _, _, rec = c.cp.forward(
            ctx.model,
            ctx.s,
            c.cp.sequence(ctx.a),
            edits,
            [(27, "h")] + [(l, k) for l in range(23, 27) for k in ("h", "m")],
        )
    x = data["x"]
    q, g = att.q_proj(x).reshape(*x.shape[:2], 16, 2, -1).unbind(3)
    k = att.k_proj(x).reshape(*x.shape[:2], -1, q.size(-1))
    v = att.v_proj(x).reshape_as(k)
    kv = 4 * k.size(2) // 16
    q, k = apply_rotary_pos_emb(
        att.q_norm(q).transpose(1, 2), att.k_norm(k).transpose(1, 2), *data["rope"]
    )
    return [
        q[:, 4, ctx.dest].float(),
        k[:, kv].float(),
        v[:, :, kv].float(),
        g[:, ctx.dest, 4].float().sigmoid(),
    ], rec


def compute(ctx, parts):
    q, k, v, g = parts
    logits = (q @ k.transpose(-1, -2)) * ctx.model.layers[27].self_attn.scaling
    mask = (
        torch.arange(k.size(1), device=k.device)
        > torch.tensor(ctx.dest, device=k.device)[:, None]
    )
    prob = logits.masked_fill(mask, -torch.inf).softmax(-1)
    return (prob @ v) * g, prob


def backup(ctx, deep):
    block = [zero(ctx, t) for t in c.TRIPLE]
    controls = [(27, "h", i) for i in (0, 3, 5, 9, 14)]
    cases = {}
    for label, bg in [("clean", []), ("blocked", block)]:
        cases[label] = bg
        for t in [H4, *controls]:
            cases[label + "_" + c.name(t)] = bg + [zero(ctx, t)]
    parts, rec = reconstruct(ctx, [[], block])
    z, prob = compute(ctx, parts)
    actual = rec[27, "h"][:, ctx.dest, 4].float()
    error = (z - actual).norm() / actual.norm().clamp_min(1e-8)
    if not error < 0.05:
        raise ValueError("H4 reconstruction failed")
    axes = torch.stack([c.axis(ctx.bank, H4, k) for k in (ctx.obj, ctx.color)])
    contrib = torch.einsum("bps,bsd,bpd,cd->bpsc", prob, parts[2], parts[3], axes)
    ctx.logs["h4"](
        {
            "world": ctx.a["world"],
            "id": ctx.a["id"],
            "error": float(error),
            "attention": prob.tolist(),
            "tokens": contrib.tolist(),
            "gate_norm": parts[3].norm(dim=-1).tolist(),
            "actual": (actual @ axes.T).tolist(),
        }
    )
    for bg in [0, 1]:
        for mask in range(1, 16):
            mix = [
                a[(bg ^ (mask >> i & 1)) : (bg ^ (mask >> i & 1)) + 1]
                for i, a in enumerate(parts)
            ]
            new, _ = compute(ctx, mix)
            cases[f"mix_{bg}_{mask}"] = block * bg + [
                (H4, ctx.dest, actual[bg] + new[0] - z[bg])
            ]
    sel.evaluate(ctx, "backup", cases, [H4])
    if not deep:
        return
    cases = {}
    for t in c.sites(23, 27):
        if t in c.TRIPLE:
            continue
        for bg in (0, 1):
            val = rec[t[:2]][1 - bg, ctx.dest, t[2]]
            cases[f"{bg}_{c.name(t)}"] = block * bg + [(t, ctx.dest, val)]
    sel.evaluate(ctx, "upstream", cases, [H4])


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(150000)
    status("behavior")
    rows, _ = chain_data.prepare(s, root, panel())
    stats, _ = chain_data.qualify(rows)
    jobs = defaultdict(dict)
    for a, b in zip(rows[::2], rows[1::2]):
        key = a["rel"]
        if (
            a["ok"]
            and b["ok"]
            and stats[key + "_" + a["split"]]["passed"]
            and len(a["ids"]) == len(b["ids"])
        ):
            jobs[key + "_" + a["split"]][a["world"]] = a["id"]

    def common(family, split):
        return sorted(
            set.intersection(*(set(jobs[f"{family}_{task}_{split}"]) for task in TASKS))
        )

    dev = common("base", "dev")
    test = common("base", "test")
    novel = common("novel", "test")
    colors = sorted(jobs["base_color_test"])
    m.atomic_json(
        root / "design.json",
        {
            "dev": dev, "test": test[:48], "novel": novel[:24], "backup": colors[:96], "counts": stats
        },
    )
    if len(dev) < 12 or len(test) < 32 or len(colors) < 64:
        raise ValueError("Core gate failed")
    status("fit")
    words, bank, u = c.fit(
        model, s, prompts, widths, list("LMNQXZ") + NEW + ["drum", "orange", "W"]
    )
    with ExitStack() as st, torch.no_grad():
        logs = {
            k: st.enter_context(m.journal(root, k))
            for k in ("single", "multi", "backup", "h4", "upstream")
        }

        def get(family, task, split, w):
            i = jobs[family + "_" + task + "_" + split][w]
            ctx = sel.context(model, s, words, bank, u, rows[i : i + 2], logs)
            ctx.words = words
            return ctx

        orders = {}
        samples = []
        norms = []
        status("development")
        for task in TASKS:
            scores = []
            for w in dev:
                ctx = get("base", task, "dev", w)
                scores.append(sel.screen(ctx))
                x, y = sel.values(ctx, sel.H)
                norms.append((y - x).norm())
                for z, a in zip([x, y], [ctx.a, ctx.b]):
                    samples.append((z[0], [a[k] for k in TASKS]))
            avg = torch.stack(scores).abs().mean(0).sum(1)
            orders[task] = [sel.SITES[i] for i in avg.argsort(descending=True).tolist()]
        scale = float(torch.stack(norms).median())
        probe = sel.fit_probe(samples, words)
        direct = {
            t: sel.direct(ctx, t)
            for t in {sel.H, *[v for order in orders.values() for v in order[:32]]}
        }
        m.atomic_json(
            root / "frozen.json", {"orders": orders, "scale": scale, "words": words}
        )
        torch.save([v.cpu() for v in probe], root / "probe.pt")
        for n, w in enumerate(colors[:96]):
            status("backup", index=n + 1, total=min(96, len(colors)))
            log.info("H4 %d/%d world %d", n + 1, min(96, len(colors)), w)
            backup(get("base", "color", "test", w), n < 16)
        for family, worlds in [("base", test[:48]), ("novel", novel[:24])]:
            for n, w in enumerate(worlds):
                status("steering", family=family, index=n + 1, total=len(worlds))
                log.info("Steering %s %d/%d world %d", family, n + 1, len(worlds), w)
                for task in TASKS:
                    ctx = get(family, task, "test", w)
                    steering(
                        ctx,
                        orders[task],
                        direct,
                        probe,
                        scale,
                        n < (32 if family == "base" else 12),
                    )
