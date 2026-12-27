"""Paired object transfer, compensation and head sufficiency in one session."""

import logging
import random
from collections import defaultdict
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import relay_core as c
from . import selectivity as sel
from . import steering as st
from .routes import chain_data, m

H = st.H4
UP = [(26, "h", 17), (25, "m", 0), (26, "m", 0), (26, "h", 0), (24, "m", 0)]
SITES = [t for t in c.sites(0, 32) if t[1] == "h"]
KS = (4, 8, 16, 32, 64, 128, 256, 512)
log = logging.getLogger(__name__)


def panel():
    rows = c.panel(24, 96, 160000)
    for a in rows:
        a["country"] = a["object"]
    for a in rows.copy():
        if a["rel"] == "original" and a["split"] == "test":
            q = a["question"].replace(
                a["query"],
                f"Give the color of the item in the locker assigned to {a['name']}.",
            )
            rows.append(
                dict(a, question=q, rel="paraphrase", id=len(rows), pair=len(rows) // 2)
            )
    for a in chain_data.make_rows():
        if a["rel"] == "legs":
            rows.append(
                dict(a, id=len(rows), pair=len(rows) // 2, world=170000 + a["pair"])
            )
    return rows


def rank(ctx):
    scores = []
    for l in range(32):
        w = ctx.bank[l, "h"][0]
        z = [
            rec["z", l][0, x["pos"]].reshape(w.size(1), -1).float()
            for x, rec in zip([ctx.a, ctx.b], ctx.rec)
        ]
        scores.append(
            torch.stack(
                [
                    ((z[1] - z[0]) * (w[j] - w[i])).sum(-1).abs()
                    for i, j in (ctx.obj, ctx.answer)
                ],
                1,
            )
        )
    return torch.cat(scores)


def orders(scores):
    top = scores[:, 0].argsort(descending=True).tolist()
    winners = [next(SITES[i] for i in top if SITES[i][0] == l) for l in range(32)]
    return (
        winners,
        [SITES[i] for i in top[:8]],
        [SITES[i] for i in scores.sum(1).argsort(descending=True).tolist()],
    )


def transfer(x, winners, group, direct, scale):
    cases = {}
    gen = torch.Generator(device=x.u.device).manual_seed(x.a["world"])
    bundle = defaultdict(list)
    for t in dict.fromkeys(winners + group):
        z, y = sel.values(x, t)
        v = c.axis(x.bank, t, x.obj)
        i, j = x.obj
        d = direct[t]
        colors = x.bank[t[:2]][0, [x.words.index(w) for w in c.bd.TASK[14:]], t[2]]
        vs = {
            "object_only": v - c.cp.project(v, colors),
            "j": v,
            "direct": d[j] - d[i],
            "random": torch.randn(v.shape, generator=gen, device=v.device),
            "color": c.axis(x.bank, t, x.color),
        }
        for k, a in vs.items():
            edit = (t, [x.a["pos"]], z + scale * F.normalize(a, dim=0))
            cases[c.name(t) + "_" + k] = [edit]
            if t in group:
                bundle[k].append(edit)
        natural = (t, [x.a["pos"]], y)
        cases[c.name(t) + "_natural"] = [natural]
        if t in group:
            bundle["natural"].append(natural)
    cases.update({"group_" + k: v for k, v in bundle.items()})
    sel.evaluate(x, "transfer", cases, [H])


def perturb(x):
    positions = x.dest
    rng = torch.Generator(device=x.u.device).manual_seed(x.a["world"])
    sets = defaultdict(list)
    for t in c.TRIPLE:
        z = c.get(x.rec[0], t, 0, positions)
        sets["zero"].append(st.zero(x, t))
        for k, pair in [
            ("color", x.color),
            ("object", x.obj),
            ("locker", [x.words.index(a["letter"]) for a in (x.a, x.b)]),
        ]:
            v = F.normalize(c.axis(x.bank, t, pair), dim=0)
            delta = -(z @ v)[:, None] * v
            sets[k + "_erase"].append((t, positions, z + delta))
            r = F.normalize(
                torch.randn(z.shape, device=z.device, generator=rng), dim=-1
            ) * delta.norm(dim=-1, keepdim=True)
            sets[k + "_random"].append((t, positions, z + r))
            if k == "color":
                for sign in (-1, 1):
                    sets["color_" + str(sign)].append(
                        (t, positions, z + sign * v * delta.norm(dim=-1, keepdim=True))
                    )
    return sets


def mechanism(x):
    block = [st.zero(x, t) for t in c.TRIPLE]
    base = [[], block]
    parts, rec = st.reconstruct(x, base)
    path = {"clean": [], "blocked": block}
    for t in UP:
        for i in (0, 1):
            path[str(i) + "_" + c.name(t)] = base[i] + [
                (t, x.dest, rec[t[:2]][1 - i, x.dest, t[2]])
            ]
    sets = {"clean": [], **perturb(x)}
    for stage, jobs in [("mediation", path), ("damage", sets)]:
        cases = {}
        for start in range(0, len(jobs), 6):
            labels = list(jobs)[start : start + 6]
            bg = [int(k.startswith("1_") or k == "blocked") for k in labels]
            if stage == "damage":
                bg = [0] * len(labels)
            a, r = st.reconstruct(x, [jobs[k] for k in labels])
            z, _ = st.compute(x, a)
            actual = r[27, "h"][:, x.dest, 4].float()
            for i, k in enumerate(labels):
                b = bg[i]
                err = float(
                    (actual[i] - z[i]).norm() / actual[i].norm().clamp_min(1e-8)
                )
                if err > 0.05:
                    raise ValueError("H4 reconstruction error")
                ref = rec[27, "h"][b, x.dest, 4].float()
                dx = actual[i] - ref
                x.logs["factors"](
                    {
                        "stage": stage,
                        "world": x.a["world"],
                        "mode": k,
                        "error": err,
                        "norms": [
                            float((v[i] - w[b]).norm()) for v, w in zip(a, parts)
                        ],
                        "semantic": {
                            key: (dx @ c.axis(x.bank, H, pair)).tolist()
                            for key, pair in [
                                ("object", x.obj),
                                ("color", x.color),
                                (
                                    "locker",
                                    [
                                        x.words.index(row["letter"])
                                        for row in [x.a, x.b]
                                    ],
                                ),
                            ]
                        },
                    }
                )
                cases[k] = jobs[k]
                cases[k + "_clamp"] = jobs[k] + [(H, x.dest, ref)]
                if stage == "damage":
                    cases[k + "_off"] = jobs[k] + [st.zero(x, H)]
                for label, indices in [("q", [0]), ("gate", [3]), ("qg", [0, 3])]:
                    mixed = [
                        w[b : b + 1] if j in indices else v[i : i + 1]
                        for j, (v, w) in enumerate(zip(a, parts))
                    ]
                    new, _ = st.compute(x, mixed)
                    cases[k + "_" + label] = jobs[k] + [
                        (H, x.dest, actual[i] + new[0] - z[i])
                    ]
        sel.evaluate(x, stage, cases, [H])


def masks(order):
    index = {t: i for i, t in enumerate(SITES)}
    rnd = random.Random(160000)
    perm = SITES.copy()
    for l in range(32):
        ix = [i for i, t in enumerate(SITES) if t[0] == l]
        for i, t in zip(ix, rnd.sample([SITES[i] for i in ix], len(ix))):
            perm[i] = t
    names = []
    bits = []
    for label, seq in [("j", order), ("shuffle", [perm[index[t]] for t in order])]:
        for k in KS:
            keep = set(seq[:k])
            for action in ["retain", "remove"]:
                names.append(f"{label}_{action}_{k}")
                bits.append([(t in keep) == (action == "retain") for t in SITES])
    return names, torch.tensor(bits)


def sparse(x, order, means):
    names, bits = masks(order)
    pos = x.a["pos"]
    for scope in ["suffix", "all"]:
        for fill in ["mean", "zero"]:
            for start in range(0, len(names), 10):
                chunk = names[start : start + 10]
                mask = torch.cat(
                    [
                        bits[start : start + len(chunk)],
                        torch.ones(1, len(SITES), dtype=torch.bool),
                    ]
                ).to(x.u.device)
                with ExitStack() as stack:
                    offset = 0
                    seen = set()
                    for l, block in enumerate(x.model.layers):
                        n = 16 if l % 4 == 3 else 32
                        keep = mask[:, None, offset : offset + n, None]
                        offset += n

                        def hook(
                            mod,
                            args,
                            l=l,
                            n=n,
                            keep=keep,
                            seen=seen,
                            scope=scope,
                            chunk=chunk,
                            fill=fill,
                        ):
                            if l in seen:
                                return
                            seen.add(l)
                            raw = args[0]
                            y = raw.clone()
                            sl = slice(pos if scope == "suffix" else 0, None)
                            part = raw[:, sl].reshape(
                                len(chunk) + 1, -1, n, raw.size(-1) // n
                            )
                            alt = (
                                means[l].to(raw).reshape(1, 1, n, -1)
                                if fill == "mean"
                                else 0.0
                            )
                            y[:, sl] = torch.where(keep, part, alt).reshape_as(
                                raw[:, sl]
                            )
                            return (y, *args[1:])

                        stack.callback(
                            c.mixer(block)[0].register_forward_pre_hook(hook).remove
                        )
                    logits, raw, rec = c.cp.forward(
                        x.model,
                        x.s,
                        c.cp.sequence(x.a),
                        [[] for _ in range(len(chunk) + 1)],
                        [(27, "h"), (30, "h"), (31, "m")],
                        generate=True,
                    )
                if len(seen) != 32:
                    raise ValueError("Missing head mask")
                margin = c.trace_scan.margin(x.s, logits, x.a, x.b)
                response = {}
                for t in (H, (30, "h", 21), (31, "m", 0)):
                    z = rec[t[:2]][:, -1, t[2]].float()
                    response[c.name(t)] = torch.stack(
                        [z @ c.axis(x.bank, t, pair) for pair in (x.obj, x.answer)], 1
                    ).tolist()
                for i, k in enumerate(chunk):
                    x.logs["sparse"](
                        {
                            "world": x.a["world"],
                            "task": x.a["rel"],
                            "mode": k,
                            "scope": scope,
                            "fill": fill,
                            "raw": raw[i],
                            "correct": chain_data.hit(raw[i], x.a),
                            "clean": raw[-1],
                            "eligible": chain_data.hit(raw[-1], x.a),
                            "shift": float(margin[i] - margin[-1]),
                            "scores": {t: [v[i], v[-1]] for t, v in response.items()},
                        }
                    )


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(160000)
    status("behavior")
    rows, _ = chain_data.prepare(s, root, panel())
    stats, _ = chain_data.qualify(rows)
    jobs = defaultdict(dict)
    for a, b in zip(rows[::2], rows[1::2]):
        key = a["rel"] + "_" + a["split"]
        if stats[key]["passed"] and a["ok"] and b["ok"]:
            jobs[key][a["world"]] = a["id"]
    paired = sorted(jobs["original_test"].keys() & jobs["remapped_test"].keys())
    core = sorted(jobs["original_test"])
    shared = sorted(jobs["original_test"].keys() & jobs["paraphrase_test"].keys())
    if len(paired) < 32 or len(core) < 64 or len(jobs["original_dev"]) < 12:
        raise ValueError("Core behavioral gate failed")
    plans = {
        "original": shared[:24] if shared else core[:24],
        "paraphrase": shared[:24],
        "legs": sorted(jobs["legs_test"])[:24] if jobs["legs_dev"] else [],
    }
    m.atomic_json(
        root / "design.json",
        {
            "stats": stats,
            "transfer": paired[:32],
            "mechanism": core[:64],
            "sparse": plans,
        },
    )
    status("fit")
    extra = list("LMNQXZ") + sorted(
        {a[k] for a in rows if a["rel"] == "legs" for k in ("country", "answer")}
    )
    words, bank, u = c.fit(model, s, prompts, widths, extra)
    with ExitStack() as stack, torch.no_grad():
        logs = {
            k: stack.enter_context(m.journal(root, k))
            for k in ("transfer", "mediation", "damage", "factors", "sparse")
        }

        def get(key, w):
            i = jobs[key][w]
            x = sel.context(model, s, words, bank, u, rows[i : i + 2], logs)
            x.words = words
            return x

        frozen = {}
        averages = {}
        status("development")
        for task in ["original", "legs"]:
            if task == "legs" and not plans["legs"]:
                continue
            scores = []
            sums = defaultdict(float)
            norms = []
            for w in jobs[task + "_dev"]:
                x = get(task + "_dev", w)
                scores.append(rank(x))
                a, b = sel.values(x, sel.H)
                norms.append((a - b).norm())
                for rec in x.rec:
                    for l in range(32):
                        sums[l] = sums[l] + rec["z", l].float().mean((0, 1))
            winners, group, order = orders(torch.stack(scores).mean(0))
            averages[task] = {l: v / (2 * len(scores)) for l, v in sums.items()}
            frozen[task] = {
                "winners": winners,
                "group": group,
                "order": order,
                "scale": float(torch.stack(norms).median()),
            }
        m.atomic_json(root / "frozen.json", frozen)
        spec = frozen["original"]
        direct = {t: sel.direct(x, t) for t in set(spec["winners"] + spec["group"])}

        def progress(stage, i, total, w):
            status(stage, index=i, total=total)
            log.info("%s %d/%d world %d", stage, i, total, w)

        for i, w in enumerate(core[:64], 1):
            progress("mechanism", i, 64, w)
            mechanism(get("original_test", w))
        for i, w in enumerate(paired[:32], 1):
            progress("transfer", i, 32, w)
            for key in ("original_test", "remapped_test"):
                transfer(
                    get(key, w), spec["winners"], spec["group"], direct, spec["scale"]
                )
        for key, worlds in plans.items():
            dev = "original" if key == "paraphrase" else key
            for i, w in enumerate(worlds, 1):
                progress("sparse_" + key, i, len(worlds), w)
                sparse(get(key + "_test", w), frozen[dev]["order"], averages[dev])
