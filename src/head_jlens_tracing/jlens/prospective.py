"""Prospective circuit validation."""

import json
import logging
import random
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

from . import (
    binding_data as bd,
)
from . import (
    flow_grad as fg,
)
from . import (
    flow_paths as fp,
)
from . import (
    relay,
)
from . import (
    relay_core as c,
)
from . import (
    relay_rank as r,
)
from .routes import chain_data, m
from .universal import capture, mixer


def panel():
    rows = []
    for n in [3, 4, 5]:
        for style in ["standard", "reverse", "shared", "attribute", "heldout"]:
            for i in range(64):
                seed = 120000 + n * 1000 + i
                rng = random.Random(seed)
                names = rng.sample(
                    ["Alice", "Bob", "Tom", "Jane", "Ben", "Sam", "Mary", "Jack"], n
                )
                ids = rng.sample(list("LMNQXZ"), n)
                items = rng.sample(
                    ["bag", "map", "jar", "toy", "card", "box"]
                    if style == "heldout"
                    else bd.ITEMS,
                    n,
                )
                colors = rng.sample(bd.TASK[14:], n)
                if style == "shared":
                    colors[1] = colors[0]
                if style == "attribute":
                    items = ["small ball", "large ball"] + [
                        "small " + w for w in items[2:]
                    ]
                facts = (
                    [f"{a} has locker {b}." for a, b in zip(names, ids)]
                    + [f"Locker {a} contains a {b}." for a, b in zip(ids, items)]
                    + [f"The {a} is {b}." for a, b in zip(items, colors)]
                )
                rng.shuffle(facts)
                if style == "reverse":
                    facts.reverse()
                for j in range(2):
                    rows.append(
                        {
                            "id": len(rows),
                            "pair": len(rows) // 2,
                            "world": seed,
                            "rel": str(n) + style,
                            "template": style,
                            "split": "dev" if i < 24 else "test",
                            "question": " ".join(facts)
                            + f" What color is the object in {names[j]}'s locker? Reply with the color only.",
                            "items": items,
                            "colors": colors,
                            "answer": colors[j],
                            "aliases": [colors[j]],
                        }
                    )
    return rows


def benchmark(model, s, root, words, bank, u, logs):
    folder = root / "benchmark"
    folder.mkdir()
    rows, _ = chain_data.prepare(s, folder, panel())
    stats, _ = chain_data.qualify(rows)
    records = []
    for a, b in zip(rows[::2], rows[1::2]):
        if not all(
            stats[a["rel"] + "_" + split]["passed"] for split in ["dev", "test"]
        ) or not (a["ok"] and b["ok"]):
            continue
        if len(a["ids"]) != len(b["ids"]):
            continue
        text, _ = chain_data.encode_prompt(s.tok, a["question"], s.style)
        enc = s.tok(
            text,
            add_special_tokens=s.style == "completion",
            return_offsets_mapping=True,
        )
        src = []
        for item, color in zip(a["items"], a["colors"]):
            end = text.index(
                f"The {item} is {color}.", text.index(a["question"])
            ) + len(f"The {item} is {color}")
            src.append(
                next(i for i, (l, h) in enumerate(enc.offset_mapping) if l < end <= h)
            )
        bd.locker_data.annotate(s, a)
        pos = a["chat"][4]
        with ExitStack() as st:
            buf = c.tap(st, model)
            rec = capture(model, torch.cat([c.cp.sequence(a), c.cp.sequence(b)]), True)
            c.qk(buf, model.layers[23].self_attn, {"pos": pos, "sources": src})
        z = rec["z", 23][:, pos].reshape(2, 16, -1)[:, 0].float()
        w = (
            mixer(model.layers[23])[0]
            .weight.detach()
            .float()
            .reshape(-1, 16, z.size(-1))[:, 0]
        )
        maps = bank[23, "h"][0, :, 0]
        att = buf["mass"][:, 0, 0]
        x = model.layers[23].input_layernorm(rec["input", 23][:, src])
        v = (
            model.layers[23]
            .self_attn.v_proj(x)
            .reshape(2, len(src), -1, z.size(-1))[:, :, 0]
            .float()
        )
        ov = (v * att.unsqueeze(-1)).sum(1)
        rand = torch.randperm(len(words), generator=torch.Generator().manual_seed(73))
        for j in range(2):
            rec0 = {
                "world": a["world"],
                "family": a["rel"],
                "split": a["split"],
                "side": j,
                "items": a["items"],
                "colors": a["colors"],
                "attention": att[j].tolist(),
            }
            for key, vec in [("raw", z[j]), ("delta", z[j] - z[1 - j])]:
                score = maps @ vec
                rec0[key] = {
                    "j": score.tolist(),
                    "direct": (u @ (w @ vec)).tolist(),
                    "ov": (
                        u @ (w @ (ov[j] if key == "raw" else ov[j] - ov[1 - j]))
                    ).tolist(),
                    "random": (maps @ vec.roll(37)).tolist(),
                    "permuted": score[rand].tolist(),
                }
            records.append((rec0, z[j]))
        if len(records) % 100 == 0:
            logging.getLogger(__name__).info("Benchmark %d", len(records))
    if not records:
        return
    train = [(a, x) for a, x in records if a["split"] == "dev"]
    if not train:
        return
    X = torch.stack([x for a, x in train])
    mean = X.mean(0)
    X = X - mean
    for label in ["items", "colors"]:
        y = torch.tensor(
            [words.index(a[label][a["side"]]) for a, x in train], device=X.device
        )
        W = torch.linalg.solve(
            X.T @ X + torch.eye(X.size(1), device=X.device) * 0.01,
            X.T @ F.one_hot(y, len(words)).float(),
        )
        for a, x in records:
            a[label + "_probe"] = ((x - mean) @ W).tolist()
    for a, x in records:
        logs["decode"](a)


def interchange(ctx):
    t = c.TRIPLE[0]
    pos = [ctx.a["pos"]]
    base = c.get(ctx.natural, t, 1, pos)
    d = c.get(ctx.natural, t, 0, pos) - base
    o = c.axis(ctx.bank, t, ctx.obj)
    k = c.axis(ctx.bank, t, ctx.color)
    P = r.project
    cases = {}
    for label, v in {
        "object": o,
        "color": k,
        "object_only": o - P(o, k),
        "color_only": k - P(k, o),
        "joint": d,
        "random": torch.randn_like(d),
    }.items():
        y = P(d, v)
        for mode, z in [
            ("project", y),
            ("matched", y * d.norm() / y.norm().clamp_min(1e-9)),
        ]:
            cases[label + mode] = ([(t, pos, base + z)], None)
    base, d, _, pos = r.geometry(ctx, "q", c.Q)
    g = fg.path_grad(ctx, c.Q, base, d, pos)
    for key, (_, axis, _) in g.items():
        for label, y in [
            ("integral", P(d, axis)),
            ("dev", fg.subspace(d, ctx.bases[key])),
        ]:
            cases[label + key] = ([(c.Q, pos, base + y)], None)
    c.evaluate(ctx, "interchange", cases, global_scan=True, batch=3)


def blocked(ctx):
    pos = list(range(len(ctx.a["ids"])))
    return [
        (t, pos, torch.zeros_like(c.get(ctx.rec["q"], t, 0, pos))) for t in c.TRIPLE
    ]


def parallel(ctx, selected=None):
    edits = blocked(ctx)
    _, _, rec = c.cp.forward(
        ctx.model,
        ctx.s,
        c.cp.sequence(ctx.a),
        [[], edits],
        list(dict.fromkeys(t[:2] for t in c.sites(24, 32))),
    )
    sites = c.sites(24, 31)
    scores = []
    for t in sites:
        x = rec[t[:2]][:, ctx.dest, t[2]].float()
        scores.append(((x[0] - x[1]) @ c.axis(ctx.bank, t, ctx.color)).mean())
    if selected is None:
        return torch.stack(scores)
    cases = {"clean": ([], None), "block": (edits, None)}
    for name, group in selected.items():
        for mode, background, row in [
            ("restore", edits, 0),
            ("replay", [], 1),
            ("joint", edits, None),
            ("alone", [], None),
        ]:
            extra = []
            for t in group:
                x = rec[t[:2]][:, ctx.dest, t[2]]
                extra.append(
                    (t, ctx.dest, x[row] if row is not None else torch.zeros_like(x[0]))
                )
            cases[name + mode] = (background + extra, None)
    path = ctx.paths["q"]
    natural = ctx.natural["input", 23][0]
    q = path.qkv(natural[None, path.dest], path.dest)[0]
    for arm in ["q", "k", "v"]:
        values = list(path.base)
        j = ["q", "k", "v"].index(arm)
        pos = path.dest if j == 0 else path.src
        values[j] = values[j].clone()
        values[j][:, :, pos] = (
            q if j == 0 else path.qkv(ctx.paths["k"].x[1:2, pos], pos)[j]
        )
        z, _ = path.out(values)
        jobs = r.route_jobs(path, (z - path.z)[0])
        cases[arm] = (jobs, None)
        full = list(path.base)
        full[0] = full[0].clone()
        full[0][:, :, path.dest] = q
        for idx in [1, 2]:
            full[idx] = full[idx].clone()
            full[idx][:, :, path.src] = ctx.paths["k"].qkv(
                ctx.paths["k"].x[1:2, path.src], path.src
            )[idx]
        if j == 0:
            both, _ = path.out(full)
            cases["joint"] = (r.route_jobs(path, (both - path.z)[0]), None)
        full[j] = path.base[j]
        drop, _ = path.out(full)
        cases[arm + "blocked"] = (r.route_jobs(path, (drop - path.z)[0]), None)
    cases["bypass"] = (
        [r.write_edit(ctx.rec["q"], t, path.dest, 0) for t in c.TRIPLE],
        ctx.query,
    )
    c.evaluate(ctx, "parallel", cases, global_scan=True, batch=3)


def adapt(ctx):
    from copy import copy

    pos = ctx.dest
    candidates = [c.OPP, (27, "h", 2), (27, "h", 7)]
    delta = ctx.query.float() - ctx.clean_query.float()
    for j in [0, 1]:
        obj = copy(ctx)
        if j:
            obj.a, obj.b = ctx.b, ctx.a
            obj.obj, obj.color = ctx.obj[::-1], ctx.color[::-1]
        cases = {}
        for name, q in [
            ("clean", None),
            ("A", ctx.clean_query),
            ("B", ctx.query),
            ("plus", (ctx.query if j else ctx.clean_query) + delta),
            ("minus", (ctx.query if j else ctx.clean_query) - delta),
        ]:
            cases[name] = ([], q)
            for group in [[t] for t in candidates] + [
                candidates,
                [(20, "h", 0), (27, "h", 0), (27, "h", 1)],
            ]:
                cases[name + "_" + "-".join(map(c.name, group))] = (
                    [r.write_edit(ctx.natural, t, pos, 1 - j) for t in group],
                    q,
                )
        c.evaluate(obj, "adapt" + str(j), cases, global_scan=True, batch=3)


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(112000)
    status("behavior")
    rows, _ = chain_data.prepare(s, root, c.panel(64, 192, 112000))
    counts, jobs = c.schedule(rows)
    jobs["test"] = [
        i for i in range(256, len(rows), 4) if all(a["ok"] for a in rows[i : i + 4])
    ][:96]
    m.atomic_json(
        root / "design.json",
        {"jobs": jobs, "counts": counts, "scan": [c.name(t) for t in c.sites(0, 32)]},
    )
    if (
        any(5 * a < 4 * b for a, b in counts.values())
        or len(jobs["test"]) < 96
        or len(jobs["dev"]) < 8
    ):
        raise ValueError("Gate failed")
    orders = {
        key: list(map(tuple, v))
        for key, v in json.loads(
            Path(__file__).with_name("prospective.json").read_text()
        ).items()
    }
    task = bd.ITEMS + bd.TASK[14:]
    vocab = list(
        dict.fromkeys(
            task
            + ["bag", "map", "jar", "toy", "card", "box", "large", "ball"]
            + ["small " + v for v in bd.ITEMS]
            + ["large ball"]
            + [
                x["label"]
                for x in json.loads(
                    Path(__file__).with_name("vocabulary_256.json").read_text()
                )["rows"]
            ]
        )
    )[:256]
    m.atomic_json(root / "words.json", vocab)
    status("fit")
    words, bank, u = c.fit(model, s, prompts, widths, vocab[len(task) :])
    with ExitStack() as st, torch.no_grad():
        logs = {
            k: st.enter_context(m.journal(root, k))
            for k in [
                "decode",
                "parallel",
                "interchange",
                "adapt0",
                "adapt1",
                "completion",
                "routing",
                "subsets",
                "screen",
                "controls",
                "importance",
                "global",
            ]
        }
        status("benchmark")
        benchmark(model, s, root, words, bank, u, logs)
        pool = {}
        scores = []
        features = {"q": [], "k": []}
        for n, i in enumerate(jobs["dev"]):
            logging.getLogger(__name__).info("Development %d", n + 1)
            ctx = relay.context(model, s, rows, i, words, bank, u, logs)
            scores.append(parallel(ctx))
            base, d, _, pos = r.geometry(ctx, "q", c.Q)
            for key, (_, axis, _) in fg.path_grad(ctx, c.Q, base, d, pos).items():
                pool.setdefault(key, []).append(F.normalize(axis.flatten(), dim=0))
            ctx.rec["q"] = {
                k: x.flip(0) for k, x in ctx.natural.items() if k[0] in ("z", "mlp")
            }
            for arm, samples in features.items():
                samples.append(r.rank(ctx, arm, n < 4))
        bases = {
            k: torch.linalg.svd(torch.stack(v), full_matrices=False).Vh[:4]
            for k, v in pool.items()
        }
        sites = c.sites(24, 31)
        best = [sites[i] for i in torch.stack(scores).mean(0).topk(6).indices.tolist()]
        rng = random.Random(112000)
        selected = {
            "best": best,
            "random": rng.sample([t for t in sites if t not in best], 6),
        }
        groups = {}
        importance = {}
        for line in (root / "importance.jsonl").read_text().splitlines():
            row = json.loads(line)
            importance.setdefault(row["mode"], []).append(abs(row["shift"]))
        for arm, v in features.items():
            sites = c.sites(19 if arm == "q" else 0, 23)
            size = 5 if arm == "q" else 68
            avg = torch.stack(v).abs().mean(0)
            groups[arm] = {
                key: [sites[i] for i in avg[:, j].topk(size).indices.tolist()]
                for key, j in [("norm", 2), ("gradient", 3)]
            }
            groups[arm]["causal"] = sorted(
                sites, key=lambda t: -sum(importance[arm + "_native_" + c.name(t)])
            )[:size]
            for k in range(3):
                groups[arm]["random" + str(k)] = rng.sample(sites, size)
        anchors = fp.groups(ctx, orders)
        for arm in ("q", "k"):
            target = [e[0] for e in anchors["q4" if arm == "q" else "k64"]]
            for j in range(3):
                chosen = []
                for t in target:
                    options = [
                        v
                        for v in c.sites(t[0], t[0] + 1)
                        if v[1] == t[1] and v not in chosen
                    ]
                    chosen.append(rng.choice(options))
                groups[arm]["matched" + str(j)] = chosen
        m.atomic_json(
            root / "frozen.json",
            {"selected": selected, "controls": groups, "orders": orders},
        )
        for n, i in enumerate(jobs["test"]):
            status("test", world=n + 1, total=96)
            logging.getLogger(__name__).info("Test %d/96", n + 1)
            ctx = relay.context(model, s, rows, i, words, bank, u, logs)
            ctx.bases = bases
            fp.paths(ctx, orders)
            cases = {}
            for key in groups["q"]:
                for a in [0, 1]:
                    for b in [0, 1]:
                        cases[f"{key}_{a}_{b}"] = (
                            [
                                (
                                    r.native(ctx, arm, t)
                                    if arm == "k"
                                    else r.write_edit(ctx.natural, t, ctx.dest, 0)
                                )
                                for arm, on in zip(["q", "k"], [a, b])
                                if on
                                for t in groups[arm][key]
                            ],
                            None,
                        )
            c.evaluate(ctx, "controls", cases)
            if n < 32:
                interchange(ctx)
                parallel(ctx, selected)
                adapt(ctx)
                c.evaluate(
                    ctx,
                    "global",
                    {"block": (blocked(ctx), None)},
                    generate=False,
                    global_scan=True,
                )
