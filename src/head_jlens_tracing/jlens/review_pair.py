"""Status review replication with fixed heads and paired positional references."""

import logging
import random
import time

import torch
import torch.nn.functional as F

from . import signed_response as sr
from .omega import probes
from .universal import capture, mixer, atomic_json

ALPHA = (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)
MODES = ("free", "fixed", "control", "query", "gate", "both")
BUDGET = (1, 2, 4, 8, 16, 32)
SIZES = (4, 16, 64, 256, 1000)


def panel():
    rows = []
    for template in ("original", "paraphrase"):
        for w in range(190000, 190320):
            for side in (0, 1):
                a = sr.c.bd.scene(w, "D:neutral", side)
                if template == "paraphrase":
                    query = f"What is the color of the item in {a['name']}'s locker?"
                    a["question"] = a["question"].replace(a["query"], query)
                    a["query"] = query
                rows.append(
                    dict(
                        a,
                        id=len(rows),
                        pair=len(rows) // 2,
                        rel=template,
                        country=a["object"],
                        split="test",
                    )
                )
    return rows


def restore(y, modes, dest):
    # The last batch row has no upstream edits. Qwen3.5 interleaves Q and gate per head.
    z = y.clone().reshape(*y.shape[:2], 16, 2, -1)
    for i, mode in enumerate(modes):
        for j, part in enumerate(("query", "gate")):
            if mode in (part, "both"):
                z[i, dest, 4, j] = z[-1, dest, 4, j]
    return z.reshape_as(y)


@torch.no_grad()
def curve(x, log):
    v = sr.vectors(x, sr.c.TRIPLE, "color")
    ctrl = random.Random(x.a["world"]).choice([h for h in range(16) if h != 4])
    t = (27, "h", ctrl)
    for begin in range(0, len(ALPHA), 3):
        cases = [(a, m) for a in ALPHA[begin : begin + 3] for m in MODES]
        jobs = []
        for a, mode in cases:
            edits = sr.perturb(x, v, a)
            if mode in ("control", "fixed"):
                edits.append(sr.write(x, t if mode == "control" else sr.H, x.dest))
            jobs.append(edits)
        calls = []

        def change(_, args, y):
            if calls:
                return y
            calls.append(1)
            if y.shape[:2] != (len(cases) + 1, len(x.a["ids"])):
                raise ValueError("Unexpected Q shape")
            return restore(y, [m for _, m in cases], x.dest)

        with x.model.layers[27].self_attn.q_proj.register_forward_hook(change):
            logits, raw, rec = sr.forward(x, jobs + [[]], [sr.H[:2]], True)
        if not calls:
            raise ValueError("Q hook skipped")
        margins = sr.margin(x, logits).tolist()
        h = rec[sr.H[:2]][:, x.dest[0], 4].float()
        scores = ((h - h[-1]) @ sr.c.axis(x.bank, sr.H, x.color)).tolist()
        for i, (a, mode) in enumerate(cases):
            log(
                dict(
                    world=x.a["world"],
                    template=x.a["rel"],
                    alpha=a,
                    mode=mode,
                    control=ctrl,
                    eligible=sr.chain_data.hit(raw[-1], x.a),
                    hit=sr.chain_data.hit(raw[i], x.b),
                    correct=sr.chain_data.hit(raw[i], x.a),
                    raw=raw[i],
                    clean=raw[-1],
                    shift=margins[i] - margins[-1],
                    h4=scores[i],
                )
            )


def sample(model, ids, directions, i):
    # Two fixed contrasts, eight probes each per backward. Use an independent
    # coordinate basis for the reference, including the off-diagonal terms.
    n = 32
    if ids.size(1) < 49:
        raise ValueError("Need 49 tokens")
    data = capture(model, ids[:, :49].expand(16, -1))
    target = data["B", 31][:, 16:48].float()
    sources = [data["A", l] for l in range(32)]
    signs = probes(n, 210000 + i, torch.float32)["orthogonal"].to(target)
    ans = {}
    for method, rows in (
        ("exact", torch.eye(n, device=target.device)),
        ("probe", signs),
    ):
        same = future = 0
        for j in range(0, n, 8):
            r = rows[j : j + 8]
            seed = (directions[:, None, None, :] * r[None, :, :, None]).reshape_as(
                target
            )
            grads = torch.autograd.grad(target, sources, seed, retain_graph=True)
            g = (
                torch.stack([w[:, 16:48] for w in grads])
                .float()
                .reshape(32, 2, 8, n, -1)
            )
            if method == "exact":
                same = same + (g * r[None, None, :, :, None]).sum((2, 3)) / n
                future = (
                    future
                    + (g * (1 - r.cumsum(1))[None, None, :, :, None]).sum((2, 3)) / n
                )
            else:
                ds = (g * r[None, None, :, :, None]).mean(3).cumsum(2)
                for k in BUDGET:
                    if j < k <= j + 8:
                        ans[k] = (same + ds[:, :, k - j - 1]) / k
                same = same + ds[:, :, -1]
        if method == "exact":
            ans[0] = torch.stack((same, future))
    seed = directions[:, None, None, :].expand(2, 8, n, -1).reshape_as(target)
    grad = torch.autograd.grad(target, sources, seed)
    pooled = torch.stack([w[::8, 16:48].float().mean(1) for w in grad])
    return torch.stack(
        [ans[0]] + [torch.stack([ans[k], pooled - ans[k]]) for k in BUDGET]
    )


def metrics(model, widths, acc, count, log):
    # [budget, band, layer, contrast, width]
    from scipy.stats import spearmanr
    import numpy as np

    v = acc / count
    heads = []
    for l, block in enumerate(model.layers):
        proj, kind = mixer(block)
        z = v[:, :, l] @ proj.weight.detach().float()
        heads.append(z.reshape(*z.shape[:-1], -1, widths[kind]).norm(dim=-1))
    norms = torch.cat(heads, -1).cpu().numpy()
    for b, band in enumerate(("same", "future")):
        for d, name in enumerate(("blue-red", "key-coin")):
            ref = v[0, b, :, d]
            for j, k in enumerate(BUDGET, 1):
                y = v[j, b, :, d]
                rel = (
                    (ref - y).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
                ).tolist()
                cos = F.cosine_similarity(ref, y).tolist()
                p, q = norms[0, b, d], norms[j, b, d]
                top = lambda a: set(a.argsort()[-20:])
                log(
                    dict(
                        n=count,
                        k=k,
                        band=band,
                        name=name,
                        relative=rel,
                        cosine=cos,
                        rho=float(spearmanr(p, q).statistic),
                        overlap=len(top(p) & top(q)) / 20,
                    )
                )
    proj, kind = mixer(model.layers[23])
    for b in range(2):
        z = (v[:, b, 23, 0] @ proj.weight.detach().float()).reshape(len(v), 16, -1)[
            :, 0
        ]
        yield b, F.normalize(z, dim=-1)


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(190000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)
    jobs = [
        (a, b)
        for a, b in zip(rows[::2], rows[1::2])
        if a["ok"] and b["ok"] and stats[a["rel"] + "_test"]["passed"]
    ]
    if not jobs:
        raise ValueError("No eligible template")
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, list("LMNQXZ"))
    with sr.m.journal(root, "curves") as log, torch.no_grad():
        for i, pair in enumerate(jobs, 1):
            status("compensation", index=i, total=len(jobs))
            logging.info("Compensation %d/%d", i, len(jobs))
            x = sr.sel.context(model, s, words, bank, u, pair, {})
            x.words = words
            curve(x, log)
    status("omega")
    directions = torch.stack(
        [
            u[words.index(a)] - u[words.index(b)]
            for a, b in (("blue", "red"), ("key", "coin"))
        ]
    )
    acc = 0
    start = time.monotonic()
    with sr.m.journal(root, "omega") as log, sr.m.journal(root, "agreement") as agree:
        for i, ids in enumerate(prompts, 1):
            acc = acc + sample(model, ids, directions, i)
            if i in SIZES:
                if not torch.isfinite(acc).all():
                    raise ValueError("Invalid gradients")
                with torch.no_grad():
                    for b, axes in metrics(model, widths, acc, i, log):
                        for a, donor in [
                            p
                            for p in jobs
                            if p[0]["rel"] == "original"
                            and p[0]["answer"] in ("blue", "red")
                        ][:32]:
                            x = sr.sel.context(model, s, words, bank, u, [a, donor], {})
                            z = sr.c.get(x.rec[0], sr.sel.H, 0, x.dest)
                            scale = z.norm(dim=-1, keepdim=True) * (
                                0.5 if a["answer"] == "red" else -0.5
                            )
                            edits = [
                                [(sr.sel.H, x.dest, z + scale * axis)] for axis in axes
                            ]
                            logits, raw, _ = sr.forward(x, edits + [[]], [], True)
                            score = sr.c.trace_scan.q.prev.color_score
                            margins = (
                                score(s.tok, logits, "blue")
                                - score(s.tok, logits, "red")
                            ).tolist()
                            agree(
                                dict(
                                    world=a["world"],
                                    source=a["answer"],
                                    n=i,
                                    band=b,
                                    raw=raw,
                                    margins=margins,
                                )
                            )
                atomic_json(
                    root / "checkpoint.json",
                    dict(n=i, elapsed=time.monotonic() - start),
                )
            if i % 5 == 0 or i <= 4:
                status("omega", index=i, total=len(prompts))
                logging.info(
                    "Omega %d/%d elapsed %.1fs",
                    i,
                    len(prompts),
                    time.monotonic() - start,
                )
