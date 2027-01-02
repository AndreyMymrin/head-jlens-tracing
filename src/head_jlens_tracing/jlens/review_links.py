"""Counterfactual routing, early readouts, mediation and late semantic controls."""

import logging
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import review_paths as rp
from .review_paths import atomic_json, ax, sr

log = logging.getLogger(__name__)
EARLY = [(15, "h", 1), (19, "h", 11), (11, "h", 10), (15, "h", 11)]
GROUPS = {"h15": EARLY[:1], "h19": EARLY[1:2], "four": EARLY}
FORMS = ("original", "name", "contents", "paint")
NAMES = ["Alice", "Bob", "Tom", "Jane", "Ben", "Sam", "Mary", "Jack"]
LABELS = {
    "name": NAMES,
    "locker": ax.LETTERS,
    "object": sr.c.bd.ITEMS,
    "color": ax.COLORS,
}
METHODS = ("pooled", "same", "future", "direct", "mean", "probe", "random")
STAGES = ("identity", "position", "factors", "directions", "bridge", "restoration")


def panel():
    rows = []
    for w in range(259904, 260128):
        for form in FORMS if w >= 260000 else ("original",):
            for j in (0, 1):
                a = sr.c.bd.scene(w, "D:neutral", j)
                letters, items, colors = [
                    a[k].copy() for k in ("letters", "items", "colors")
                ]
                q = a["question"]
                if form == "name":
                    owner = {
                        f.split()[-1]: f.split()[0]
                        for f in q.split(". ")
                        if " has locker " in f
                    }
                    for i in (1, 2):
                        q = q.replace(
                            f"{owner[letters[i]]} has locker {letters[i]}.",
                            f"{owner[letters[i]]} has locker {letters[3 - i]}.",
                        )
                    letters[1:] = letters[1:][::-1]
                if form == "contents":
                    for i in (1, 2):
                        q = q.replace(
                            f"Locker {letters[i]} contains a {items[i]}.",
                            f"Locker {letters[i]} contains a {items[3 - i]}.",
                        )
                if form == "paint":
                    for i in (1, 2):
                        q = q.replace(
                            f"The {items[i]} is {colors[i]}.",
                            f"The {items[i]} is {colors[3 - i]}.",
                        )
                if form in ("name", "contents"):
                    items[1:] = items[1:][::-1]
                if form != "original":
                    colors[1:] = colors[1:][::-1]
                a.update(
                    question=q,
                    letters=letters,
                    items=items,
                    subjects=items,
                    colors=colors,
                    letter=letters[j],
                    locker=letters[j],
                    object=items[j],
                    country=items[j],
                    color=colors[j],
                    answer=colors[j],
                    aliases=[colors[j]],
                    id=len(rows),
                    pair=len(rows) // 2,
                    rel=form,
                    split="test" if w >= 260000 else "dev",
                )
                rows.append(a)
    return rows


def positions(x):
    left, right = rp.aligned(x)
    if left != right or len(left) <= len(x.dest) + 1:
        raise ValueError("Query alignment failed")
    return {
        "all": left,
        "name": left[:1],
        "question": left[1 : -len(x.dest)],
        "suffix": x.dest,
        "first": x.dest[:1],
        "middle": x.dest[1:-1],
        "last": x.dest[-1:],
    }


def train(z, labels, n):
    z = z.double()
    z = z - z.mean(0)
    y = F.one_hot(torch.as_tensor(labels, device=z.device), n).double()
    if y.sum(0).min() == 0:
        raise ValueError("Missing development class")
    means = (y.T @ z) / y.sum(0)[:, None]
    gram = z @ z.T
    ridge = 0.1 * gram.diag().mean().clamp_min(1e-9)
    probe = (
        torch.linalg.solve(gram + ridge * torch.eye(len(z), device=z.device), y).T @ z
    )
    return means.float(), probe.float()


def fit_maps(dev, context):
    feats = {t: [] for t in EARLY + rp.CORE}
    ys = []
    for w in dev:
        x = context(w, "original")
        for rec, row in zip(x.rec, (x.a, x.b), strict=True):
            ys.append(row)
            for t, vectors in feats.items():
                pos = positions(x)["all"] if t in EARLY else x.dest
                vectors.append(sr.c.get(rec, t, 0, pos).mean(0))
    return {
        (t, k): train(
            torch.stack(z), [LABELS[k].index(row[k]) for row in ys], len(LABELS[k])
        )
        for t, z in feats.items()
        for k in (LABELS if t in EARLY else ["color"])
    }


def axes(x, t, k, trained):
    pair = [x.words.index(a[k]) for a in (x.a, x.b)]
    i, j = [LABELS[k].index(a[k]) for a in (x.a, x.b)]
    out = {
        label: sr.c.axis(x.bank, t, pair, omega)
        for omega, label in enumerate(METHODS[:3])
    }
    direct = sr.sel.direct(x, t) if t[1] == "h" else x.u
    u = F.normalize(direct[pair], dim=-1)
    out["direct"] = u[1] - u[0]
    for label, weights in zip(("mean", "probe"), trained[t, k], strict=True):
        out[label] = weights[j] - weights[i]
    g = torch.Generator(device=x.u.device).manual_seed(
        x.a["world"] * 10000 + t[0] * 100 + t[2]
    )
    out["random"] = torch.randn(out["pooled"].shape, device=x.u.device, generator=g)
    return out


def scaled(d, v, length=None):
    p = ax.project(d, v)
    if length is None:
        return p
    return F.normalize(p, dim=-1) * length


def add(t, pos, d):
    return t, pos, lambda clean: clean + d


def source_cases(x, trained):
    pos = positions(x)
    diffs = {
        t: sr.c.get(x.rec[1], t, 0, pos["all"]) - sr.c.get(x.rec[0], t, 0, pos["all"])
        for t in EARLY
    }

    def subset(t, idx):
        return add(t, idx, diffs[t][[p - pos["all"][0] for p in idx]])

    jobs = [("identity", "sham", [], {})]
    for label, sites in GROUPS.items():
        for region, idx in pos.items():
            jobs.append(
                (
                    "identity" if region == "all" else "position",
                    label + "_" + region,
                    [subset(t, idx) for t in sites],
                    {},
                )
            )
    for j in range(3):
        ctrl = rp.controls(EARLY, 260000 + j)
        jobs.append(
            (
                "identity",
                f"ctrl{j}",
                [
                    add(
                        t,
                        pos["all"],
                        sr.c.get(x.rec[1], t, 0, pos["all"])
                        - sr.c.get(x.rec[0], t, 0, pos["all"]),
                    )
                    for t in ctrl
                ],
                {},
            )
        )
    for k in LABELS:
        vs = {t: axes(x, t, k, trained) for t in EARLY}
        for method in METHODS:
            for budget in ("natural", "equal"):
                edits = {}
                energy = {}
                for t, d in diffs.items():
                    v = vs[t][method]
                    p = scaled(d, v)
                    energy[t] = float(
                        p.square().sum() / d.square().sum().clamp_min(1e-12)
                    )
                    change = (
                        p
                        if budget == "natural"
                        else scaled(d, v, d.norm(dim=-1, keepdim=True))
                    )
                    edits[t] = add(t, pos["all"], change)
                for label, sites in GROUPS.items():
                    jobs.append(
                        (
                            "directions",
                            f"{label}_{k}_{method}_{budget}",
                            [edits[t] for t in sites],
                            {
                                "rho": [energy[t] for t in sites],
                                "norm": [
                                    float(
                                        edits[t][2](torch.zeros_like(diffs[t])).norm()
                                    )
                                    for t in sites
                                ],
                            },
                        )
                    )
    return jobs


def factor_cases(x):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    jobs = []
    pos = positions(x)["all"]
    for t in EARLY[:2]:
        l, _, h = t
        layer = x.model.layers[l]
        att = layer.self_attn
        rope = []

        def tap(_, args, kw, rope=rope):
            rope.extend(
                kw["position_embeddings"] if "position_embeddings" in kw else args[1]
            )

        with att.register_forward_pre_hook(tap, with_kwargs=True):
            x.model.forward(torch.cat([sr.c.cp.sequence(row) for row in (x.a, x.b)]))
        hidden = layer.input_layernorm(torch.cat([rec["input", l] for rec in x.rec]))
        q, g = att.q_proj(hidden).reshape(*hidden.shape[:2], 16, 2, -1).unbind(3)
        k = att.k_proj(hidden).reshape(*hidden.shape[:2], -1, q.size(-1))
        v = att.v_proj(hidden).reshape_as(k)
        kv = h * k.size(2) // 16
        q, k = apply_rotary_pos_emb(
            att.q_norm(q).transpose(1, 2), att.k_norm(k).transpose(1, 2), *rope
        )
        parts = [
            q[:, h, pos].float(),
            k[:, kv].float(),
            v[:, :, kv].float(),
            g[:, pos, h].float().sigmoid(),
        ]
        mask = (
            torch.arange(k.size(2), device=q.device)
            > torch.tensor(pos, device=q.device)[:, None]
        )

        def value(maskid, parts=parts, mask=mask, att=att):
            query, key, val, gate = [
                p[int(bool(maskid & (1 << i)))] for i, p in enumerate(parts)
            ]
            return (
                (query @ key.T * att.scaling).masked_fill(mask, -torch.inf).softmax(-1)
                @ val
            ) * gate

        z = value(0)
        actual = [sr.c.get(rec, t, 0, pos) for rec in x.rec]
        err = max(
            float((value(m) - a).norm() / a.norm().clamp_min(1e-9))
            for m, a in zip((0, 15), actual, strict=True)
        )
        if not err < 0.05:
            raise ValueError(f"Reconstruction failed {t} {err}")
        for m in range(1, 16):
            key = "".join(c for i, c in enumerate("qkvg") if m & (1 << i))
            jobs.append(
                (
                    "factors",
                    f"h{l}_{key}",
                    [add(t, pos, value(m) - z)],
                    {"relative_error": err},
                )
            )
    return jobs


class FixedLength:
    def __init__(self, v, length):
        self.v = v
        self.length = length

    def live(self, clean, current):
        return current - scaled(current - clean, self.v, self.length)


def bridge(x, jobs, old):
    out = []
    for stage, label, edit, _ in jobs:
        if stage != "identity" or label.startswith("ctrl"):
            continue
        for key, sites in [("l23", ax.HEADS), ("core", rp.CORE)]:
            out.append(
                (
                    "bridge",
                    label + "_" + key + "_restore",
                    edit + ax.clamp(x, sites),
                    {},
                )
            )
            for kind, pair in [("new", x.color), ("old", old.color), ("object", x.obj)]:
                patch = [
                    (t, x.dest, rp.Remove(sr.c.axis(x.bank, t, pair))) for t in sites
                ]
                out.append(("bridge", label + "_" + key + "_" + kind, edit + patch, {}))
        out.append(
            ("bridge", label + "_both", edit + ax.clamp(x, ax.HEADS + rp.CORE), {})
        )
    return out


def restoration(x, trained):
    patch = rp.sender(x)
    _, _, rec = sr.forward(
        x, [patch] + [[] for _ in range(24)], list({t[:2] for t in rp.CORE}), True
    )
    changes = {}
    maps = {}
    lengths = {}
    for t in rp.CORE:
        z = rec[t[:2]][:, x.dest, t[2]].float()
        changes[t] = z[0] - z[-1]
        maps[t] = axes(x, t, "color", trained)
        maps[t]["other"] = sr.c.axis(
            x.bank, t, [x.color[0], x.words.index(x.a["colors"][2])]
        )
        lengths[t] = scaled(changes[t], maps[t]["pooled"]).norm(dim=-1, keepdim=True)
    out = [
        ("restoration", "sender", patch, {}),
        ("restoration", "full", patch + ax.clamp(x, rp.CORE), {}),
    ]
    for method in (*METHODS, "other"):
        for budget in ("natural", "equal"):
            for group, sites in [
                ("all", rp.CORE),
                ("heads", rp.HEADS),
                ("mlps", rp.MLPS),
            ]:
                edits = []
                ref = []
                for t in sites:
                    v = maps[t][method]
                    ref.append(float(scaled(changes[t], v).norm()))
                    remove = (
                        rp.Remove(v)
                        if budget == "natural"
                        else FixedLength(v, lengths[t])
                    )
                    edits.append((t, x.dest, remove))
                out.append(
                    (
                        "restoration",
                        f"{group}_{method}_{budget}",
                        patch + edits,
                        {
                            "reference_norm": ref,
                            "budget_norm": [float(lengths[t].norm()) for t in sites],
                        },
                    )
                )
    return out


def evaluate(x, original, cases, logs, counts):
    keys = [(23, "h")]
    for chunk, logits, raw, rec in rp.batches(
        x, [(job, job[2]) for job in cases], keys, True
    ):
        new = sr.margin(x, logits)
        old = sr.margin(original, logits)
        values = torch.stack([new - new[-1], old - old[-1], new - old], 1).tolist()
        z = rec[23, "h"][:, x.dest].float()
        fields = {}
        for key, pair in [("new", x.color), ("old", original.color)]:
            fields[key] = torch.stack(
                [
                    (z[:, :, t[2]] - z[-1, :, t[2]]) @ sr.c.axis(x.bank, t, pair)
                    for t in ax.HEADS
                ],
                1,
            ).tolist()
        for i, ((stage, mode, _, meta), _) in enumerate(chunk):
            logs[stage](
                dict(
                    world=x.a["world"],
                    form=x.a["rel"],
                    mode=mode,
                    raw=raw[i],
                    clean=raw[-1],
                    eligible=sr.chain_data.hit(raw[-1], x.a),
                    hit=sr.chain_data.hit(raw[i], x.b),
                    old=sr.chain_data.hit(raw[i], original.b),
                    correct=sr.chain_data.hit(raw[i], x.a),
                    shift=values[i][0],
                    old_shift=values[i][1],
                    new_minus_old=values[i][2],
                    l23_new=fields["new"][i],
                    l23_old=fields["old"][i],
                    **meta,
                )
            )
            counts[stage] += 1


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(260000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)
    if not all(v["passed"] for v in stats.values()):
        raise ValueError("Paired gate below 80%")
    by = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a["ok"] and b["ok"] and len(a["ids"]) == len(b["ids"]):
            by.setdefault(a["world"], {})[a["rel"]] = (a, b)
    dev = [w for w in by if w < 260000]
    test = [w for w in by if w >= 260000 and len(by[w]) == 4][:96]
    if len(dev) < 48 or len(test) < 48:
        raise ValueError("Insufficient aligned scenes")
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, ax.LETTERS + NAMES)

    def context(w, form):
        x = sr.sel.context(model, s, words, bank, u, by[w][form], {})
        x.words = words
        return x

    with torch.no_grad(), ExitStack() as stack:
        status("baselines")
        trained = fit_maps(dev, context)
        atomic_json(
            root / "design.json",
            {
                "stats": stats,
                "words": words,
                "dev": dev,
                "test": test,
                "early": EARLY,
                "sender": ax.HEADS,
                "core": rp.CORE,
                "controls": [rp.controls(EARLY, 260000 + j) for j in range(3)],
            },
        )
        logs = {k: stack.enter_context(sr.m.journal(root, k)) for k in STAGES}
        counts = dict.fromkeys(logs, 0)
        for i, w in enumerate(test, 1):
            status("test", index=i, total=len(test))
            x = context(w, "original")
            jobs = source_cases(x, trained) + factor_cases(x)
            evaluate(x, x, restoration(x, trained), logs, counts)
            for form in FORMS[1:]:
                y = context(w, form)
                if positions(y) != positions(x):
                    raise ValueError("Cross-form position mismatch")
                evaluate(y, x, jobs + bridge(y, jobs, x), logs, counts)
            log.info("Test %d/%d world %d", i, len(test), w)
    for k, n in counts.items():
        with (root / (k + ".jsonl")).open() as f:
            if sum(1 for _ in f) != n or not n:
                raise ValueError(k + " incomplete")
    atomic_json(root / "counts.json", counts)

