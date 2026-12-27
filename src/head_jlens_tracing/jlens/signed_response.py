"""Signed response curves, matched damage and held-out semantic edges."""

import itertools
import logging
from collections import defaultdict
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import relay_core as c
from . import selectivity as sel
from . import steering as st
from .routes import chain_data, m

log = logging.getLogger(__name__)
H = st.H4
LAST = (30, "h", 21)
SRC = [
    ((11, "h", 14), "object"),
    ((12, "h", 10), "object"),
    (sel.H, "object"),
    (sel.H, "color"),
    ((26, "h", 17), "color"),
]
OTHER = [(23, "h", i) for i in (1, 2, 3)]
WATCH = list(
    dict.fromkeys(
        c.TRIPLE + [(26, "h", 17)] + [(l, "m", 0) for l in range(24, 27)] + [H, LAST]
    )
)
ALPHA = (-2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2)
GRID = (0, 0.125, 0.25, 0.5, 1, 2, 4, 8)
EPS = 0.25
NAMES = ("color", "object", "locker")


def panel():
    rows = []
    for seed in range(179976, 180096):
        for mapping in ("original", "remapped"):
            for target in (1, 2):
                for i in (0, target):
                    a = c.bd.scene(seed, "D:neutral", 0)
                    facts = a["question"].split(a["query"])[0]
                    names = {
                        v.split()[-1]: v.split()[0]
                        for v in facts.split(". ")
                        if " has locker " in v
                    }
                    if mapping == "remapped":
                        # Cycle labels without changing the three item positions.
                        original = a["colors"]
                        a["colors"] = original[1:] + original[:1]
                        for obj, old, new in zip(a["items"], original, a["colors"]):
                            facts = facts.replace(
                                f"The {obj} is {old}.", f"The {obj} is {new}."
                            )
                    name = names[a["letters"][i]]
                    query = a["query"].replace(a["name"], name)
                    ans = a["colors"][i]
                    rows.append(
                        dict(
                            a,
                            id=len(rows),
                            pair=len(rows) // 2,
                            side=int(i != 0),
                            name=name,
                            letter=a["letters"][i],
                            object=a["items"][i],
                            country=a["items"][i],
                            answer=ans,
                            aliases=[ans],
                            question=facts + query + " Reply with the color only.",
                            query=query,
                            rel=f"{mapping}_{target}",
                            split="dev" if seed < 180000 else "test",
                        )
                    )
    return rows


def pairs(x):
    return {
        "object": x.obj,
        "color": x.color,
        "locker": [x.words.index(r["letter"]) for r in [x.a, x.b]],
    }


def write(x, t, pos):
    return (t, pos, c.get(x.rec[0], t, 0, pos))


def vectors(x, sites, kind):
    gen = torch.Generator(device=x.u.device).manual_seed(x.a["world"])
    changes = []
    for t in sites:
        z = c.get(x.rec[0], t, 0, x.dest)
        v = F.normalize(c.axis(x.bank, t, x.color), dim=0)
        size = (z @ v).abs()[:, None]
        if kind == "natural":
            delta = c.get(x.rec[1], t, 0, list(range(x.b["pos"], len(x.b["ids"])))) - z
        elif kind == "random":
            delta = size * F.normalize(
                torch.randn(z.shape, generator=gen, device=z.device), dim=-1
            )
        else:
            delta = size * F.normalize(c.axis(x.bank, t, pairs(x)[kind]), dim=0)
        changes.append((t, z, delta))
    return changes


def perturb(x, v, a):
    return [(t, x.dest, z + delta * a) for t, z, delta in v] if a else []


def forward(x, jobs, record, gen=False):
    return c.cp.forward(x.model, x.s, c.cp.sequence(x.a), jobs, record, generate=gen)


def margin(x, y):
    return c.trace_scan.margin(x.s, y, x.a, x.b)


def evaluate(x, stage, cases):
    # A fresh unedited control in every batch also detects generation instability.
    for start in range(0, len(cases), 10):
        chunk = cases[start : start + 10]
        record = list(dict.fromkeys(t[:2] for t in WATCH))
        if stage == "edges":
            record = list(
                dict.fromkeys(
                    record
                    + [r[:2] for _, _, r in chunk]
                    + [ed[0][0][:2] for _, ed, _ in chunk]
                )
            )
            chunk = [(meta, ed) for meta, ed, _ in chunk]
        att = x.model.layers[27].self_attn
        data = []

        def save(_, args, kw, data=data):
            if not data:
                data.append(args[0] if args else kw["hidden_states"])

        with ExitStack() as stack:
            stack.callback(att.register_forward_pre_hook(save, with_kwargs=True).remove)
            logits, raw, rec = forward(x, [ed for _, ed in chunk] + [[]], record, True)
        q, g = (
            att.q_proj(data[0][:, x.dest])
            .reshape(len(raw), len(x.dest), 16, 2, -1)
            .unbind(3)
        )
        q = att.q_norm(q)[:, :, 4].float()
        g = g[:, :, 4].float().sigmoid()
        norms = [(a - a[-1]).flatten(1).norm(dim=1).tolist() for a in (q, g)]
        scores = {}
        extra = stage == "edges"
        if extra:
            for idx, (meta, ed) in enumerate(chunk):
                for t, pos, label in [
                    (ed[0][0], 0, "sender_score"),
                    (meta.pop("site"), meta["position"], "receiver_score"),
                ]:
                    z = rec[t[:2]][:, x.dest[0 if pos == 0 else -1], t[2]].float()
                    meta[label] = [
                        float((z[idx] - z[-1]) @ c.axis(x.bank, t, pairs(x)[k]))
                        for k in NAMES
                    ]
        for t in [LAST] if extra else WATCH:
            z = rec[t[:2]][:, x.dest, t[2]].float()
            axes = torch.stack([c.axis(x.bank, t, pairs(x)[k]) for k in NAMES])
            scores[c.name(t)] = ((z - z[-1]) @ axes.T).tolist()
        margins = margin(x, logits).tolist()
        for i, (meta, _) in enumerate(chunk):
            x.logs[stage](
                dict(
                    **meta,
                    world=x.a["world"],
                    task=x.a["rel"],
                    raw=raw[i],
                    clean=raw[-1],
                    eligible=chain_data.hit(raw[-1], x.a),
                    correct=chain_data.hit(raw[i], x.a),
                    hit=chain_data.hit(raw[i], x.b),
                    margin=margins[i],
                    baseline=margins[-1],
                    shift=margins[i] - margins[-1],
                    q=norms[0][i],
                    gate=norms[1][i],
                    response={k: v[i] for k, v in scores.items()},
                )
            )


def treatments(x):
    return {
        k: vectors(
            x, OTHER if k == "other" else c.TRIPLE, "color" if k == "other" else k
        )
        for k in ("color", "object", "random", "natural", "other")
    }


def calibrate(x):
    scores = {}
    clamp = write(x, H, x.dest)
    for k, v in treatments(x).items():
        y, _, _ = forward(x, [perturb(x, v, a) + [clamp] for a in GRID], [])
        r = margin(x, y)
        scores[k] = (r - r[0]).tolist()
    return scores


def choose(vals, target=2):
    # Use first upward crossing to avoid high doses on nonmonotonic curves.
    for j, (a, b) in enumerate(itertools.pairwise(vals)):
        if a < target <= b:
            return GRID[j] + (GRID[j + 1] - GRID[j]) * (target - a) / (b - a)
    return GRID[min(range(len(vals)), key=lambda j: abs(vals[j] - target))]


def response(x, doses):
    clamp = write(x, H, x.dest)
    cases = []
    for sites in [[t] for t in c.TRIPLE] + [c.TRIPLE]:
        v = vectors(x, sites, "color")
        for a in ALPHA:
            ed = perturb(x, v, a)
            for fixed in (False, True):
                cases.append(
                    (
                        {
                            "sender": c.name(sites[0]) if len(sites) == 1 else "triple",
                            "alpha": a,
                            "fixed": fixed,
                        },
                        ed + ([clamp] if fixed else []),
                    )
                )
    evaluate(x, "curves", cases)
    cases = []
    for k, v in treatments(x).items():
        for a in sorted({*GRID, doses[k]}):
            for fixed in (False, True):
                cases.append(
                    (
                        {
                            "method": k,
                            "primary": a == doses[k],
                            "alpha": a,
                            "fixed": fixed,
                            "energy": sum(
                                float(delta.square().sum()) for _, _, delta in v
                            )
                            * a
                            * a,
                        },
                        perturb(x, v, a) + ([clamp] if fixed else []),
                    )
                )
    evaluate(x, "matched", cases)


def sender(x, t, key, scale, a):
    pos = [x.a["pos"]]
    v = F.normalize(c.axis(x.bank, t, pairs(x)[key]), dim=0)
    return (t, pos, c.get(x.rec[0], t, 0, pos) + a * scale * v)


def discover(x, t, key, scale):
    # All downstream heads and MLPs at the boundary and final input position.
    keys = [(l, k) for l in range(t[0], 32) for k in ("h", "m") if (l, k) > t[:2]]
    _, _, rec = forward(x, [[sender(x, t, key, scale, a)] for a in (-EPS, EPS)], keys)
    values = []
    for k in keys:
        z = rec[k][:, [x.a["pos"], -1]].float()
        w = x.bank[k][0]
        axes = torch.stack([w[j] - w[i] for i, j in (x.obj, x.color)])
        values.append(torch.einsum("phd,chd->hpc", (z[1] - z[0]) / (2 * EPS), axes))
    return torch.cat(values).cpu()


def rank(t, avg):
    sites = [r for r in c.sites(t[0], 32) if r[:2] > t[:2]]
    assert avg.shape == (len(sites), 2, 2)
    winners = []
    for j in range(2):
        idx = int(avg[:, :, j].abs().argmax())
        winners.append((sites[idx // 2], idx % 2))
    if t[0] < 23:
        winners.append((sel.H, 0))
    if t[0] < 27:
        winners.append((H, 0))
    winners.append((LAST, 1))
    return list(dict.fromkeys(winners))


def validate(x, frozen):
    cases = []
    for t, key in SRC:
        name = c.name(t) + "_" + key
        info = frozen[name]
        for a in (-EPS, EPS):
            ed = sender(x, t, key, info["scale"], a)
            for r, pos in info["receivers"]:
                loc = [x.dest[0 if pos == 0 else -1]]
                control = (r[0], "h", (r[2] + 1) % (16 if r[0] % 4 == 3 else 32))
                if r[1] == "m" and r[0] < 31:
                    control = (r[0] + 1, "m", 0)
                for mode, patch in [
                    ("free", []),
                    ("clamp", [write(x, r, loc)]),
                    ("control", [write(x, control, loc)]),
                ]:
                    cases.append(
                        (
                            {
                                "sender": name,
                                "alpha": a,
                                "receiver": c.name(r),
                                "site": r,
                                "position": pos,
                                "mode": mode,
                                "control": c.name(control),
                            },
                            [ed] + patch,
                            r,
                        )
                    )
    evaluate(x, "edges", cases)


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(180000)
    status("behavior")
    rows, _ = chain_data.prepare(s, root, panel())
    stats, _ = chain_data.qualify(rows)
    jobs = defaultdict(dict)
    for a, b in zip(rows[::2], rows[1::2]):
        if a["ok"] and b["ok"]:
            jobs[a["rel"] + "_" + a["split"]][a["world"]] = a["id"]
    dev = sorted(jobs["original_1_dev"])[:20]
    test = sorted(jobs["original_1_test"])[:64]
    keys = [f"{v}_{j}_test" for v in ("original", "remapped") for j in (1, 2)]
    paired = sorted(set.intersection(*(set(jobs[k]) for k in keys)))[:32]
    m.atomic_json(
        root / "design.json",
        {
            "stats": stats,
            "development": dev,
            "test": test,
            "edges": paired,
            "grid": GRID,
            "alpha": ALPHA,
            "eps": EPS,
        },
    )
    if (
        not all(stats[k]["passed"] for k in keys + ["original_1_dev"])
        or len(dev) < 12
        or len(test) < 48
        or len(paired) < 24
    ):
        raise ValueError("Behavior gate failed")
    status("fit")
    words, bank, u = c.fit(model, s, prompts, widths, list("LMNQXZ"))
    with ExitStack() as stack, torch.no_grad():
        logs = {
            k: stack.enter_context(m.journal(root, k))
            for k in ("curves", "matched", "edges", "calibration")
        }

        def get(w, key="original_1_test"):
            i = jobs[key][w]
            x = sel.context(model, s, words, bank, u, rows[i : i + 2], logs)
            x.words = words
            return x

        def tick(stage, i, n, w):
            status(stage, index=i, total=n)
            log.info("%s %d/%d world %d", stage, i, n, w)

        norms = defaultdict(list)
        results = defaultdict(list)
        for i, w in enumerate(dev, 1):
            tick("calibration", i, len(dev), w)
            x = get(w, "original_1_dev")
            for t, _ in set(SRC):
                a, b = sel.values(x, t)
                norms[t].append(float((b - a).norm()))
            scores = calibrate(x)
            logs["calibration"]({"world": w, "scores": scores})
            for k, v in scores.items():
                results[k].append(v)
        averages = {k: torch.tensor(v).mean(0).tolist() for k, v in results.items()}
        doses = {k: choose(v) for k, v in averages.items()}
        scales = {t: float(torch.tensor(v).median()) for t, v in norms.items()}
        if min(scales.values()) <= 0:
            raise ValueError("Degenerate sender scale")
        curves = defaultdict(list)
        for i, w in enumerate(dev, 1):
            tick("discovery", i, len(dev), w)
            x = get(w, "original_1_dev")
            for t, key in SRC:
                curves[t, key].append(discover(x, t, key, scales[t]))
        frozen = {}
        for (t, key), values in curves.items():
            avg = torch.stack(values).mean(0)
            frozen[c.name(t) + "_" + key] = {
                "scale": scales[t],
                "receivers": rank(t, avg),
                "scores": avg.tolist(),
            }
        m.atomic_json(
            root / "frozen.json",
            {"doses": doses, "averages": averages, "senders": frozen},
        )
        for i, w in enumerate(test, 1):
            tick("response", i, len(test), w)
            response(get(w), doses)
        for i, w in enumerate(paired, 1):
            tick("edges", i, len(paired), w)
            for key in keys:
                validate(get(w, key), frozen)
