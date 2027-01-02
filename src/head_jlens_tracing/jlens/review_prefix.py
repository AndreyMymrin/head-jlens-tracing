"""Frozen prefix interventions and semantic mediation in three-hop scenes."""

import logging
from contextlib import ExitStack
from types import SimpleNamespace

import torch

from . import review_links as rl
from .review_links import EARLY, add, atomic_json, ax, rp, sr

log = logging.getLogger(__name__)
STAGES = ("routing", "disclosure", "invariant", "edges", "continuation")
LATE = ax.HEADS
FORMS = ("base", "same", "original", "rotate", "reverse", "tie", "rebind")
A, B, C, D = EARLY
EDGES = [(C, A), (A, B), (D, B)] + [(B, t) for t in LATE]


def panel(start=270000, n=128):
    rows = []
    for w in range(start, start + n):
        for form in FORMS:
            for j in range(2):
                r = sr.c.bd.scene(w, "D:neutral", j)
                facts = r["question"].split(r["query"])[0].strip().split(". ")
                facts[-1] = facts[-1].rstrip(".")
                letters, items, colors = [
                    r[k][:] for k in ("letters", "items", "colors")
                ]
                if form in ("same", "tie"):
                    colors[1] = colors[0]
                if form == "rotate":
                    colors = colors[1:] + colors[:1]
                if form == "reverse":
                    colors = colors[-1:] + colors[:-1]
                if form == "rebind":
                    items[1:] = items[1:][::-1]
                    colors[1:] = colors[1:][::-1]
                for i, l in enumerate(letters):
                    facts[3 + i] = f"Locker {l} contains a {items[i]}"
                    facts[6 + i] = (
                        f"The {r['items'][i]} is {colors[items.index(r['items'][i])]}"
                    )
                # Preserve the original random order independently in each block.
                order = r["question"].split(r["query"])[0]
                facts[3:6] = sorted(facts[3:6], key=lambda f: order.index(f[:8]))
                facts[6:] = sorted(
                    facts[6:], key=lambda f: order.index(f.split(" is ")[0])
                )
                p1 = p2 = ""
                if form in ("base", "same"):
                    text = (
                        ". ".join(facts)
                        + ". "
                        + r["query"]
                        + " Reply with the color only."
                    )
                else:
                    p1 = ". ".join(facts[:3]) + f". The selected person is {r['name']}."
                    p2 = (
                        p1
                        + " "
                        + ". ".join(facts[3:6])
                        + ". Consider the object in the selected person's locker."
                    )
                    text = (
                        p2
                        + " "
                        + ". ".join(facts[6:])
                        + ". What color is the object in the selected person's locker? Reply with the color only."
                    )
                ans = colors[j]
                rows.append(
                    dict(
                        r,
                        id=len(rows),
                        pair=len(rows) // 2,
                        split="test",
                        rel=form,
                        question=text,
                        p1=p1,
                        p2=p2,
                        items=items,
                        subjects=items,
                        colors=colors,
                        object=items[j],
                        country=items[j],
                        locker=letters[j],
                        color=ans,
                        answer=ans,
                        aliases=[ans],
                        foil=next(c for c in colors if c != ans),
                    )
                )
    return rows


def annotate(s, r):
    sr.c.bd.locker_data.annotate(s, r)
    if not r["p1"]:
        return
    text, _ = sr.chain_data.encode_prompt(s.tok, r["question"], s.style)
    offsets = s.tok(
        text, add_special_tokens=s.style == "completion", return_offsets_mapping=True
    ).offset_mapping
    for k in ["p1", "p2"]:
        end = text.index(r["question"]) + len(r[k])
        r[k + "end"] = max(i for i, (a, b) in enumerate(offsets) if b == end and a < b)


def check(x, y):
    for a, b in zip((x.a, x.b), (y.a, y.b), strict=True):
        limit = a["p1end" if b["rel"] == "rebind" else "p2end"] + 1
        if a["ids"][:limit] != b["ids"][:limit]:
            raise ValueError("Prefix mismatch")
    if rl.positions(x)["name"] != rl.positions(y)["name"]:
        raise ValueError("Unaligned name")


def delta(x, t, pos):
    return sr.c.get(x.rec[1], t, 0, pos) - sr.c.get(x.rec[0], t, 0, pos)


def transfer(x, sites, pos):
    return [add(t, pos, delta(x, t, pos)) for t in sites]


def restore(sites, pos):
    return [(t, pos, lambda clean: clean) for t in sites]


def mix(parts, m, mask, scale):
    query, key, val, gate = [p[int(bool(m & (1 << i)))] for i, p in enumerate(parts)]
    return (
        (query @ key.T * scale).masked_fill(mask, -torch.inf).softmax(-1) @ val
    ) * gate


def reconstruct(x, t, pos, cache, actual, details=False):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    l, _, h = t
    att = x.model.layers[l].self_attn
    hidden, rope = cache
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
    z = {
        i: mix(parts, i, mask, att.scaling) for i in [0, 1, 3, 9, 12, 14, 13, 11, 7, 15]
    }
    err = max(
        float((z[i] - a).norm() / a.norm().clamp_min(1e-8))
        for i, a in zip((0, 15), actual, strict=True)
    )
    if not err < 0.05:
        raise ValueError(f"Reconstruction failed {t} {err}")
    if details:
        return z, err, parts, mask, att.scaling
    return z, err


def capture(x, layers, edit=None):
    buf = {}
    with ExitStack() as stack:
        for l in layers:

            def tap(_, args, kw, l=l):
                if l not in buf:
                    hidden = kw["hidden_states"] if "hidden_states" in kw else args[0]
                    rope = (
                        kw["position_embeddings"]
                        if "position_embeddings" in kw
                        else args[1]
                    )
                    buf[l] = (hidden[:2].clone(), tuple(p[:2].clone() for p in rope))

            stack.enter_context(
                x.model.layers[l].self_attn.register_forward_pre_hook(
                    tap, with_kwargs=True
                )
            )
        if edit is None:
            x.model.forward(torch.cat([sr.c.cp.sequence(a) for a in (x.a, x.b)]))
            # Match each reference output to its own single-example residual.
            for l in layers:
                residual = torch.cat([r["input", l] for r in x.rec])
                buf[l] = (x.model.layers[l].input_layernorm(residual), buf[l][1])
            return buf, None
        _, _, rec = sr.forward(
            x, [[], edit] + [[] for _ in range(23)], [(l, "h") for l in layers], True
        )
        return buf, rec


def routing(x):
    pos = rl.positions(x)
    span = pos["all"]
    buf, _ = capture(x, {t[0] for t in EARLY})
    edits = {}
    errors = []
    for t in EARLY:
        z, e = reconstruct(
            x, t, span, buf[t[0]], [sr.c.get(r, t, 0, span) for r in x.rec]
        )
        errors.append(e)
        edits[t] = {
            "full": delta(x, t, span),
            "q": z[1] - z[0],
            "qg": z[9] - z[0],
            "pattern": z[3] - z[0],
            "restore_pattern": z[12] - z[0],
        }
    jobs = [("sham", [], {})]
    regions = {k: pos[k] for k in ("name", "suffix", "all", "question")}
    regions.update({f"s{i}": [p] for i, p in enumerate(x.dest)})
    for label, sites in rl.GROUPS.items():
        for region, idx in regions.items():
            for mode in edits[A]:
                jobs.append(
                    (
                        f"{label}_{region}_{mode}",
                        [
                            add(t, idx, edits[t][mode][[p - span[0] for p in idx]])
                            for t in sites
                        ],
                        {"error": max(errors)},
                    )
                )
    return jobs


def edges(x):
    jobs = []
    for sender in (C, A, D, B):
        targets = [t for s, t in EDGES if s == sender]
        pos = rl.positions(x)["suffix" if sender == B else "name"]
        edit = transfer(x, [sender], pos)
        jobs.append((rp.name(sender), edit, {}))
        buf, rec = capture(x, {t[0] for t in targets}, edit)
        for t in targets:
            idx = x.dest if t in LATE else rl.positions(x)["all"]
            actual = rec[t[:2]][:2, idx, t[2]].float()
            z, e = reconstruct(x, t, idx, buf[t[0]], actual)
            key = rp.name(sender) + "_" + rp.name(t)
            jobs.append((key + "_restore", edit + restore([t], idx), {}))
            for mode, m in {
                "q": 14,
                "k": 13,
                "v": 11,
                "g": 7,
                "pattern": 12,
                "replay": 15,
            }.items():
                change = actual[1] - actual[0] + z[m] - z[15]
                jobs.append(
                    (key + "_" + mode, edit + [add(t, idx, change)], {"error": e})
                )
    return jobs


class RandomRemoval:
    def __init__(self, v, g):
        self.v = v
        self.r = torch.randn(v.shape, device=v.device, generator=g)

    def live(self, clean, current):
        d = current - clean
        return current - rl.scaled(
            d, self.r, ax.project(d, self.v).norm(dim=-1, keepdim=True)
        )


def cuts(x, idx):
    g = torch.Generator(device=x.u.device).manual_seed(x.a["world"])
    obj = [sr.c.axis(x.bank, t, x.obj) for t in LATE]
    out = {"restore": restore(LATE, idx)}
    for key, pair in [("object", x.obj), ("locker", x.locker), ("color", x.color)]:
        if pair[0] != pair[1]:
            out[key] = [(t, idx, rp.Remove(sr.c.axis(x.bank, t, pair))) for t in LATE]
    out["random"] = [
        (t, idx, RandomRemoval(v, g)) for t, v in zip(LATE, obj, strict=True)
    ]
    return out


def mediation(x):
    name = rl.positions(x)["name"]
    jobs = [("sham", [], {})]
    for key, sites in [("early", [C]), ("pair", [C, A, D]), ("four", EARLY)]:
        edit = transfer(x, sites, name)
        jobs.append((key, edit, {}))
        for t in [A, D, B, (16, "m", 0), (20, "m", 0), (22, "m", 0), (19, "h", 3)]:
            if t[0] > max(s[0] for s in sites):
                jobs.append(
                    (
                        key + "_" + rp.name(t),
                        edit + restore([t], rl.positions(x)["all"]),
                        {},
                    )
                )
        for mode, cut in cuts(x, x.dest).items():
            jobs.append((key + "_late_" + mode, edit + cut, {}))
        jobs.append((key + "_core", edit + ax.clamp(x, rp.CORE), {}))
    return jobs


def disclosure(x):
    p = rl.positions(x)["name"]
    span = list(range(p[0], x.a["p1end"] + 1))
    jobs = [("sham", [], {}), ("token", [], {"token": True})]
    for key, sites in [
        ("four", EARLY),
        ("control", rp.controls(EARLY, 270000)),
        ("h15", [A]),
        ("h19", [B]),
    ]:
        for region, idx in [("name", p), ("span", span)]:
            jobs.append((key + "_" + region, transfer(x, sites, idx), {}))
    return jobs


def continuation(x, frozen):
    jobs = []
    for key, edit, meta in frozen:
        if key not in ("four_name", "token"):
            continue
        for region, idx in [("prefix", x.marker), ("suffix", x.dest)]:
            for mode, cut in cuts(x, idx).items():
                jobs.append((key + "_" + region + "_" + mode, edit + cut, meta))
    return jobs


def metrics(x, z, idx):
    out = []
    for t in LATE:
        dz = z[:, idx, t[2]].float()
        dz = dz - dz[-1:]
        vectors = [sr.c.axis(x.bank, t, k) for k in (x.locker, x.obj, x.color)]
        direct = torch.nn.functional.normalize(sr.sel.direct(x, t)[x.obj], dim=-1)
        vectors.append(direct[1] - direct[0])
        out.append(dz.mean(1) @ torch.stack(vectors).T)
    return torch.stack(out, 1).tolist()


def evaluate(x, stage, jobs, logs, counts):
    for start in range(0, len(jobs), 24):
        batch = jobs[start : start + 24]
        rows = [i for i, (_, _, meta) in enumerate(batch) if meta.get("token")]
        pos = rl.positions(x)["name"][0]
        with ExitStack() as stack:
            if rows:

                def swap(_, args, y, rows=rows, pos=pos):
                    if y.size(1) == len(x.a["ids"]):
                        y = y.clone()
                        y[rows, pos] = x.s.model.get_input_embeddings().weight[
                            x.b["ids"][pos]
                        ]
                    return y

                stack.enter_context(
                    x.s.model.get_input_embeddings().register_forward_hook(swap)
                )
            logits, raw, rec = sr.forward(
                x,
                [ed for _, ed, _ in batch] + [[] for _ in range(25 - len(batch))],
                [(23, "h")],
                True,
            )
        margin = sr.margin(x, logits)
        shift = (margin - margin[-1]).tolist()
        z = rec[23, "h"]
        suffix = metrics(x, z, x.dest)
        marker = metrics(x, z, x.marker) if x.marker else [None] * 25
        for i, (mode, _, meta) in enumerate(batch):
            logs[stage](
                dict(
                    world=x.a["world"],
                    form=x.a["rel"],
                    mode=mode,
                    raw=raw[i],
                    clean=raw[-1],
                    eligible=sr.chain_data.hit(raw[-1], x.a),
                    correct=sr.chain_data.hit(raw[i], x.a),
                    hit=sr.chain_data.hit(raw[i], x.b)
                    if x.color[0] != x.color[1]
                    else None,
                    shift=shift[i],
                    suffix=suffix[i],
                    marker=marker[i],
                    **meta,
                )
            )
            counts[stage] += 1


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(270000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)
    by = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if not stats[a["rel"] + "_test"]["passed"] or not (a["ok"] and b["ok"]):
            continue
        if (
            len(a["ids"]) != len(b["ids"])
            or sum(i != j for i, j in zip(a["ids"], b["ids"], strict=True)) != 1
        ):
            continue
        for r in (a, b):
            annotate(s, r)
        by.setdefault(a["world"], {})[a["rel"]] = (a, b)
    chosen = {}
    for family, forms in [("standard", FORMS[:2]), ("delayed", FORMS[2:])]:
        passed = [f for f in forms if stats[f + "_test"]["passed"]]
        if forms[0] in passed:
            selected = [w for w in by if set(passed) <= by[w].keys()][:96]
            if len(selected) >= 24:
                chosen[family] = (passed, selected)
    atomic_json(
        root / "design.json",
        {
            "stats": stats,
            "chosen": chosen,
            "early": EARLY,
            "late": LATE,
            "edges": EDGES,
            "metrics": ["locker", "object", "color", "direct_object"],
        },
    )
    log.info("Selected %s", {k: (f, len(w)) for k, (f, w) in chosen.items()})
    if not chosen:
        raise ValueError("No eligible panel")
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, ax.LETTERS + rl.NAMES)

    def context(w, form):
        a, b = by[w][form]
        marker = []
        if a["p2"]:
            marker = list(range(a["p1end"] + 1, a["p2end"] + 1))

        def pair(k):
            return [words.index(r[k]) for r in (a, b)]

        return SimpleNamespace(
            model=model,
            s=s,
            bank=bank,
            u=u,
            words=words,
            a=a,
            b=b,
            marker=marker,
            obj=pair("object"),
            color=pair("color"),
            locker=pair("locker"),
            dest=list(range(a["chat"][4], len(a["ids"]))),
            rec=[sr.sel.capture(model, sr.c.cp.sequence(r), True) for r in (a, b)],
        )

    with torch.no_grad(), ExitStack() as stack:
        logs = {k: stack.enter_context(sr.m.journal(root, k)) for k in STAGES}
        counts = dict.fromkeys(logs, 0)
        for family, (forms, worlds) in chosen.items():
            for i, w in enumerate(worlds, 1):
                status(family, index=i, total=len(worlds))
                x = context(w, forms[0])
                if family == "standard":
                    evaluate(x, "routing", routing(x), logs, counts)
                    evaluate(x, "edges", edges(x), logs, counts)
                    for form in forms:
                        y = x if form == "base" else context(w, form)
                        evaluate(y, "invariant", mediation(y), logs, counts)
                else:
                    frozen = disclosure(x)
                    for form in forms:
                        y = x if form == "original" else context(w, form)
                        check(x, y)
                        evaluate(y, "disclosure", frozen, logs, counts)
                        evaluate(
                            y, "continuation", continuation(y, frozen), logs, counts
                        )
                log.info("%s %d/%d world %d %s", family, i, len(worlds), w, counts)
    for k, n in counts.items():
        if n and sum(1 for _ in (root / (k + ".jsonl")).open()) != n:
            raise ValueError(k + " incomplete")
    atomic_json(root / "counts.json", counts)
