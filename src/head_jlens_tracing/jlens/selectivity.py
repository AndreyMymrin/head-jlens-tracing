"""Frozen dual-task interventions and independent cross-domain discovery."""

import logging
import random
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import binding_data as bd
from . import binding_path as bp
from . import relay_core as c
from . import relay_rank as r
from .routes import chain_data, m
from .universal import capture, mixer

log = logging.getLogger(__name__)
H = c.TRIPLE[0]
BACK = [(27, "h", i) for i in (4, 2, 7, 11, 10)] + [(24, "m", 0)]
SITES = [t for t in c.sites(0, 31) if t[1] == "h"]


def panel():
    rows = []
    for task in ["color", "object", "locker"]:
        for i in range(-32, 80):
            for j in range(2):
                a = bd.scene(130000 + i, "D:neutral", j)
                a["color"] = a["answer"]
                a["locker"] = a["letter"]
                if task != "color":
                    q = (
                        f"What object is in {a['name']}'s locker?"
                        if task == "object"
                        else f"Which locker does {a['name']} have?"
                    )
                    a["question"] = (
                        a["question"].split(a["query"])[0]
                        + q
                        + (
                            " Reply with the object only."
                            if task == "object"
                            else " Reply with the letter only."
                        )
                    )
                rows.append(
                    dict(
                        a,
                        id=len(rows),
                        pair=len(rows) // 2,
                        rel=task,
                        split="dev" if i < 0 else "test",
                        answer=a[task],
                        aliases=[a[task]],
                        country=a["object"],
                    )
                )
    for a in chain_data.make_rows():
        if a["rel"] in ("capital", "legs"):
            rows.append(
                dict(a, id=len(rows), pair=len(rows) // 2, world=140000 + a["pair"])
            )
    return rows


def context(model, s, words, bank, u, pair, logs):
    a, b = pair
    for x in pair:
        bd.locker_data.annotate(s, x)
        x["pos"] = x["chat"][4]
        if "colors" in x:
            bd.annotate(s, x)

    def ids(k):
        return [words.index(x[k]) for x in pair]

    return SimpleNamespace(
        model=model,
        s=s,
        bank=bank,
        u=u,
        a=a,
        b=b,
        logs=logs,
        rec=[capture(model, c.cp.sequence(x), True) for x in pair],
        obj=ids("country"),
        color=ids("color" if "color" in a else "answer"),
        answer=ids("answer"),
        dest=list(range(a["pos"], len(a["ids"]))),
    )


def values(ctx, t):
    return [c.get(rec, t, 0, [x["pos"]]) for rec, x in zip(ctx.rec, [ctx.a, ctx.b])]


def screen(ctx):
    scores = []
    for l in range(31):
        n = 16 if l % 4 == 3 else 32
        z = [
            rec["z", l][0, x["pos"]].reshape(n, -1).float()
            for rec, x in zip(ctx.rec, [ctx.a, ctx.b])
        ]
        w = ctx.bank[l, "h"][0]
        scores.append(
            torch.stack(
                [
                    ((z[1] - z[0]) * (w[j] - w[i])).sum(-1)
                    for i, j in [ctx.obj, ctx.answer]
                ],
                1,
            )
        )
    return torch.cat(scores).cpu()


def evaluate(ctx, stage, cases, extra=()):
    read = list(dict.fromkeys([(23, "h"), (30, "h")] + [t[:2] for t in extra]))
    for start in range(0, len(cases), 12):
        chunk = list(cases.items())[start : start + 12]
        logits, raw, rec = c.cp.forward(
            ctx.model,
            ctx.s,
            c.cp.sequence(ctx.a),
            [v for _, v in chunk] + [[]],
            read,
            generate=True,
        )
        margin = c.trace_scan.margin(ctx.s, logits, ctx.a, ctx.b)
        responses = {}
        for t in [H, (30, "h", 21), *extra]:
            z = rec[t[:2]][:, ctx.a["pos"] if t[0] != 30 else -1, t[2]].float()
            responses[c.name(t)] = torch.stack(
                [
                    (z - z[-1]) @ c.axis(ctx.bank, t, k)
                    for k in [ctx.obj, ctx.color, ctx.answer]
                ],
                1,
            ).tolist()
        diagnostics = [{} for _ in chunk]
        if stage in ("single", "multi") and hasattr(ctx, "words"):
            measures = {}
            for field in ("object", "color", "locker"):
                aa, bb = [dict(row, answer=row[field]) for row in (ctx.a, ctx.b)]
                score = c.trace_scan.margin(ctx.s, logits, aa, bb)
                measures[field] = (score[:-1] - score[-1]).tolist()
            for index, (_, writes) in enumerate(chunk):
                energy = sum(
                    (val - c.get(ctx.rec[0], t, 0, pos)).square().sum()
                    for t, pos, val in writes
                )
                diagnostics[index] = {
                    "energy": float(energy),
                    "margins": {k: v[index] for k, v in measures.items()},
                }
        for i, (label, _) in enumerate(chunk):
            ctx.logs[stage](
                {
                    "world": ctx.a["world"],
                    "task": ctx.a["rel"],
                    "mode": label,
                    **diagnostics[i],
                    "shift": float(margin[i] - margin[-1]),
                    "raw": raw[i],
                    "clean": raw[-1],
                    "eligible": chain_data.hit(raw[-1], ctx.a),
                    "correct": chain_data.hit(raw[i], ctx.a),
                    "hit": chain_data.hit(raw[i], ctx.b),
                    "response": {k: v[i] for k, v in responses.items()},
                }
            )


def direct(ctx, t):
    l, _, h = t
    w = mixer(ctx.model.layers[l])[0].weight.detach().float()
    return ctx.u @ w.reshape(w.size(0), 16 if l % 4 == 3 else 32, -1)[:, h]


def interchange(ctx, t, probe):
    x, y = values(ctx, t)
    d = y - x
    cases = {}
    pairs = {
        "object": ctx.obj,
        "color": ctx.color,
        "locker": [ctx.words.index(v["letter"]) for v in (ctx.a, ctx.b)],
    }
    for method, maps in [
        ("j", ctx.bank[t[:2]][0, :, t[2]]),
        ("direct", direct(ctx, t)),
        ("probe", probe[0]),
        ("mean", probe[1]),
    ]:
        axes = {k: maps[b] - maps[a] for k, (a, b) in pairs.items()}
        for key, g in axes.items():
            others = torch.stack([v for k, v in axes.items() if k != key])
            unique = g - others.T @ (torch.linalg.pinv(others.T) @ g)
            for name, v in [("raw", g), ("unique", unique)]:
                z = r.project(d, v)
                for dose, val in [
                    ("unit", z),
                    ("matched", F.normalize(z, dim=-1) * d.norm()),
                ]:
                    cases[f"{method}_{key}_{name}_{dose}"] = [
                        (t, [ctx.a["pos"]], x + val)
                    ]
    for k in range(3):
        cases[f"random{k}"] = [
            (t, [ctx.a["pos"]], x + F.normalize(torch.randn_like(d), dim=-1) * d.norm())
        ]
    cases["natural"] = [(t, [ctx.a["pos"]], y)]
    evaluate(ctx, "dual", {c.name(t) + "_" + k: v for k, v in cases.items()}, [t])


def fit_probe(samples, words):
    X = torch.stack([x for x, _ in samples])
    Y = torch.zeros(len(X), len(words), device=X.device)
    for i, (_, labels) in enumerate(samples):
        Y[i, [words.index(k) for k in labels]] = 1
    means = (Y.T @ X) / Y.sum(0).clamp_min(1)[:, None]
    X = X - X.mean(0)
    return (
        torch.linalg.solve(
            X.T @ X + 0.01 * torch.eye(X.size(1), device=X.device), X.T @ Y
        ).T,
        means,
    )


@torch.enable_grad()
def integrate(ctx, t, to, x, d):
    pos = ctx.a["pos"]
    y = (
        x + torch.arange(0.0625, 1, 0.125, device=d.device)[:, None] * d
    ).requires_grad_()

    def hook(_, a):
        v = a[0].clone()
        v[:, pos] = (
            v[:, pos]
            .reshape(8, -1, d.size(-1))
            .index_copy(1, torch.tensor([t[2]], device=d.device), y[:, None].to(v))
            .flatten(1)
        )
        return (v, *a[1:])

    out = []
    with ExitStack() as st:
        st.callback(
            mixer(ctx.model.layers[t[0]])[0].register_forward_pre_hook(hook).remove
        )
        st.callback(
            mixer(ctx.model.layers[to[0]])[0]
            .register_forward_pre_hook(lambda _, a: out.append(a[0]))
            .remove
        )
        ctx.model.forward(c.cp.sequence(ctx.a).expand(8, -1))
        axis = c.axis(ctx.bank, to, ctx.answer)
        val = out[0][:, pos].reshape(8, -1, axis.numel())[:, to[2]].float() @ axis
        return torch.autograd.grad(val.sum(), y)[0].mean(0)


def domain(ctx, order):
    pos = [ctx.a["pos"]]
    ts = order[:16]
    t = next(v for v in order if v[0] < 29)
    to = next(v for v in order if v[0] > t[0])
    x, y = values(ctx, t)
    d = y - x
    g = integrate(ctx, t, to, x, d)
    cases = {}
    for name, v in [
        ("full", d),
        ("integral", r.project(d, g)),
        ("remove", d - r.project(d, g)),
        ("j", r.project(d, c.axis(ctx.bank, t, ctx.obj))),
    ]:
        cases[name] = [(t, pos, x + v)]
    for n in (1, 4, 8, 16):
        cases[f"group{n}"] = [(v, pos, values(ctx, v)[1]) for v in ts[:n]]
        cases[f"zero{n}"] = [(v, pos, values(ctx, v)[0] * 0) for v in ts[:n]]
    for v in ts:
        cases[c.name(v)] = [(v, pos, values(ctx, v)[1])]
    _, _, rec = c.cp.forward(
        ctx.model,
        ctx.s,
        c.cp.sequence(ctx.a),
        [cases["full"]],
        [(l, "h") for l in range(t[0] + 1, 31)],
    )
    later = [v for v in order if v[0] > t[0]]
    changes = torch.stack(
        [
            (
                (rec[v[:2]][0, pos, v[2]].float() - values(ctx, v)[0])
                @ c.axis(ctx.bank, v, ctx.answer)
            ).sum()
            for v in later
        ]
    )
    opp = [later[i] for i in changes.argsort()[:3].tolist()]
    cases["restore"] = cases["full"] + [(v, pos, values(ctx, v)[0]) for v in opp]
    ctx.logs["transport"](
        {
            "task": ctx.a["rel"],
            "world": ctx.a["world"],
            "sender": t,
            "receiver": to,
            "opposition": opp,
            "response": changes.tolist(),
        }
    )
    evaluate(ctx, "domain", cases, [t, to])


def sources(ctx):
    a = ctx.a
    text, _ = chain_data.encode_prompt(ctx.s.tok, a["question"], ctx.s.style)
    enc = ctx.s.tok(
        text,
        add_special_tokens=ctx.s.style == "completion",
        return_offsets_mapping=True,
    )
    start = text.index(a["question"])
    groups = defaultdict(list)
    for i, (lo, hi) in enumerate(enc.offset_mapping):
        word = text[lo:hi].strip()
        if lo < start:
            key = "prefix"
        elif hi > start + len(a["question"]):
            key = "suffix"
        elif hi > start + a["question"].index(a["query"]):
            key = "question"
        elif word in a["letters"]:
            key = "locker"
        elif word in a["colors"]:
            key = "color"
        elif word in a["items"]:
            key = "content" if text[:lo].rstrip().endswith("contains a") else "subject"
        elif word in ["Alice", "Bob", "Tom", "Jane", "Ben", "Sam", "Mary", "Jack"]:
            key = "name"
        else:
            key = "other"
        groups[key].append(i)
    data, _, rope = bp.record(ctx.model, a, ctx.b, False)
    p = bp.Path(ctx.model, data, rope, a, False)
    q, k, v, gate = p.base
    pos = a["pos"]
    logits = q[0, 0, pos] @ k[0, 0].T * p.att.scaling
    logits[pos + 1 :] = -torch.inf
    prob = logits.softmax(0)
    g = gate[0, 0, pos]
    parts = prob[:, None] * v[0, 0] * g
    z = parts.sum(0)
    assert torch.allclose(z, p.z[0, 0, 0], atol=1e-4, rtol=1e-4)
    axes = torch.stack([c.axis(ctx.bank, H, key) for key in (ctx.obj, ctx.color)])
    ctx.logs["tokens"](
        {
            "world": a["world"],
            "groups": groups,
            "ids": a["ids"],
            "mass": prob.tolist(),
            "scores": (parts @ axes.T).tolist(),
            "error": p.error,
        }
    )
    cases = {}
    for name, ids in groups.items():
        keep = logits.clone()
        keep[ids] = -torch.inf
        for op, y in [
            ("value", z - parts[ids].sum(0)),
            ("attention", (keep.softmax(0) @ v[0, 0]) * g),
        ]:
            cases[name + "_" + op] = [(H, [pos], (p.native[0, pos, 0] + y - z)[None])]
    alt = p.qkv(ctx.rec[1]["input", 23][:, [pos]], [pos])[3][0, 0, 0]
    cases["gate_swap"] = [
        (H, [pos], (p.native[0, pos, 0] + (prob @ v[0, 0]) * (alt - g))[None])
    ]
    cases["ungated"] = [(H, [pos], (prob @ v[0, 0])[None])]
    evaluate(ctx, "sources", cases)


def matched(ctx):
    a = ctx.a
    pos = a["pos"]
    with c.g.tap(ctx.model, pos) as buf:
        capture(ctx.model, torch.cat([c.cp.sequence(a), c.cp.sequence(ctx.b)]))
    q0, q1 = buf["q"][:, pos, 11].float()
    rand = F.normalize(torch.randn_like(q0), dim=0) * (q1 - q0).norm()
    third = bd.scene(a["world"], "D:neutral", 2)
    other = dict(a, question=third["question"])
    _, enc = chain_data.encode_prompt(ctx.s.tok, other["question"], ctx.s.style)
    other["ids"] = enc.input_ids[0].tolist()
    bd.locker_data.annotate(ctx.s, other)
    with c.g.tap(ctx.model, other["chat"][4]) as bu:
        capture(ctx.model, c.cp.sequence(other))
    q2 = bu["q"][0, other["chat"][4], 11].float()
    distractor = dict(
        a,
        question=a["question"].replace(
            "The " + a["items"][2] + " is " + a["colors"][2] + ".",
            "The " + a["items"][2] + " is orange.",
        ),
    )
    _, enc = chain_data.encode_prompt(ctx.s.tok, distractor["question"], ctx.s.style)
    distractor["ids"] = enc.input_ids[0].tolist()
    bd.locker_data.annotate(ctx.s, distractor)
    with c.g.tap(ctx.model, distractor["chat"][4]) as tap:
        capture(ctx.model, c.cp.sequence(distractor))
    irrelevant = tap["q"][0, distractor["chat"][4], 11].float() - q0
    cases = {}
    axis = c.axis(ctx.bank, H, ctx.color)
    base = values(ctx, H)[0]
    targets = [1, 2, 4, 6, 8]
    sites = [c.OPP, (27, "h", 2), (27, "h", 7)]

    def add(label, edits, q):
        cases[label] = (edits, q)
        for ts in [[t] for t in sites] + [sites]:
            cases[label + "_" + "-".join(map(c.name, ts))] = (
                edits + [r.write_edit(ctx.rec[0], t, ctx.dest, 0) for t in ts],
                q,
            )

    for name, d in [
        ("swap", q1 - q0),
        ("reinforce", q0 - q1),
        ("third", q2 - q0),
        ("random", rand),
        ("irrelevant", irrelevant),
    ]:
        grid = [q0 + d * i / 16 for i in range(49)]
        scores = []
        for j in range(0, len(grid), 12):
            part = grid[j : j + 12]
            with c.g.tap(ctx.model, pos, part):
                _, _, rec = c.cp.forward(
                    ctx.model, ctx.s, c.cp.sequence(a), [[] for _ in part], [(23, "h")]
                )
            scores.extend(((rec[23, "h"][:, pos, 0].float() - base) @ axis).tolist())
        ctx.logs["calibration"](
            {"world": a["world"], "direction": name, "curve": scores}
        )
        for tau in targets:
            goal = -tau if name == "reinforce" else tau
            idx = min(range(len(grid)), key=lambda j: abs(scores[j] - goal))
            if abs(scores[idx] - goal) <= 0.25:
                add(name + str(tau), [], grid[idx])
    for tau in targets:
        for sign in [1, -1]:
            add(
                "direct" + str(sign * tau),
                [
                    (
                        H,
                        [pos],
                        base
                        + axis * (sign * tau) / axis.square().sum().clamp_min(1e-9),
                    )
                ],
                None,
            )
    add("natural", [], q1)
    add("irrelevant_full", [], q0 + irrelevant)
    c.evaluate(ctx, "matched", cases)


def backup(ctx, donor):
    rng = random.Random(130001)
    control = [
        (27, "h", i)
        for i in rng.sample([i for i in range(16) if (27, "h", i) not in BACK], 5)
    ] + [BACK[-1]]
    pos = ctx.dest
    block = [r.write_edit(ctx.rec[0], t, pos, 0) for t in c.TRIPLE]
    block = [(t, i, y * 0) for t, i, y in block]
    _, _, rec = c.cp.forward(
        ctx.model, ctx.s, c.cp.sequence(ctx.a), [block], [(27, "h"), (24, "m")]
    )
    for label, sites in [("selected", BACK), ("matched", control)]:
        cases = {}
        for mask in range(64):
            for mode in ["zero", "resample", "restore", "replay"]:
                edits = []
                for j, t in enumerate(sites):
                    if not mask >> j & 1:
                        continue
                    x = c.get(ctx.rec[0], t, 0, pos)
                    value = {
                        "zero": x * 0,
                        "resample": donor[t],
                        "restore": x,
                        "replay": rec[t[:2]][0, pos, t[2]],
                    }[mode]
                    edits.append((t, pos, value))
                for bg in [0, 1]:
                    if (mode == "restore" and not bg) or (mode == "replay" and bg):
                        continue
                    cases[f"{label}_{mask}_{mode}_{bg}"] = block * bg + edits
        ctx.logs["masks"]({"world": ctx.a["world"], "label": label, "sites": sites})
        evaluate(ctx, "backup", cases)


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(130000)
    status("behavior")
    rows, _ = chain_data.prepare(s, root, panel())
    stats, _ = chain_data.qualify(rows)
    jobs = defaultdict(list)
    for a, b in zip(rows[::2], rows[1::2]):
        task = a["rel"]
        if (
            all(stats[task + "_" + k]["passed"] for k in ["dev", "test"])
            and a["ok"]
            and b["ok"]
        ):
            if "letter" in a and len(a["ids"]) != len(b["ids"]):
                continue
            jobs[task + "_" + a["split"]].append(a["id"])
    tasks = [
        k
        for k in ["color", "object", "locker", "capital", "legs"]
        if jobs[k + "_dev"] and jobs[k + "_test"]
    ]
    if "color" not in tasks:
        raise ValueError("Core behavioral gate failed")
    common = set.intersection(
        *[
            {rows[i]["world"] for i in jobs[k + "_test"]}
            for k in tasks
            if k in ("color", "object", "locker")
        ]
    )
    for task in ("color", "object", "locker"):
        jobs[task + "_test"].sort(key=lambda i: rows[i]["world"] not in common)
    base = bd.ITEMS + bd.TASK[14:]
    words = list(
        dict.fromkeys(
            base + list("LMNQXZ") + [x[k] for x in rows for k in ("country", "answer")]
        )
    )
    m.atomic_json(
        root / "design.json",
        {"words": words, "jobs": dict(jobs), "tasks": tasks, "sites": SITES},
    )
    status("fit", concepts=len(words))
    words, bank, u = c.fit(model, s, prompts, widths, words[len(base) :])
    with torch.no_grad(), ExitStack() as st:
        logs = {
            k: st.enter_context(m.journal(root, k))
            for k in [
                "dual",
                "domain",
                "transport",
                "tokens",
                "sources",
                "matched",
                "calibration",
                "backup",
                "masks",
                "rank",
            ]
        }

        def get(i):
            ctx = context(model, s, words, bank, u, rows[i : i + 2], logs)
            ctx.words = words
            return ctx

        samples = defaultdict(list)
        orders = {}
        for task in tasks:
            status("development", task=task)
            scores = []
            for i in jobs[task + "_dev"]:
                ctx = get(i)
                scores.append(screen(ctx))
                if task == "color" and len(scores) == 1:
                    donor = {
                        t: c.get(ctx.rec[0], t, 0, ctx.dest) for t in c.sites(24, 28)
                    }
                    m.atomic_json(root / "donor.json", {"world": ctx.a["world"]})
            rank = torch.stack(scores).abs().mean(0).sum(1)
            orders[task] = [SITES[j] for j in rank.argsort(descending=True).tolist()]
            if task in ["object", "color", "locker"]:
                for i in jobs[task + "_dev"]:
                    ctx = get(i)
                    for t in {H, orders[task][0]}:
                        for x, a in zip(values(ctx, t), [ctx.a, ctx.b]):
                            samples[t].append(
                                (x[0], [a[k] for k in ["object", "color", "locker"]])
                            )
        m.atomic_json(root / "frozen.json", orders)
        probes = {t: fit_probe(v, words) for t, v in samples.items()}
        for task in tasks:
            ids = jobs[task + "_test"][:48]
            for n, i in enumerate(ids):
                status("evaluation", task=task, index=n + 1, total=len(ids))
                log.info("Evaluation %s %d/%d", task, n + 1, len(ids))
                ctx = get(i)
                logs["rank"](
                    {
                        "world": ctx.a["world"],
                        "task": task,
                        "scores": screen(ctx).tolist(),
                    }
                )
                if n < 24:
                    domain(ctx, orders[task])
                if task in ["color", "object", "locker"]:
                    for t in sorted({H, orders[task][0]}):
                        interchange(ctx, t, probes[t])
                if task == "color":
                    sources(ctx)
                    if n < 32:
                        matched(ctx)
                    if n < 16:
                        log.info("Backup subsets %d/16", n + 1)
                        backup(ctx, donor)
