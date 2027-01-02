"""Query mediation, serial replay, semantic routing and delayed circuit discovery."""

import logging
import random
import re
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import review_prefix as p
from .review_prefix import LATE, A, B, C, D, add, atomic_json, ax, rl, rp, sr

log = logging.getLogger(__name__)
SITES = sr.c.sites(0, 32)
TARGETS = [B, *LATE]
STAGES = ("mediation", "serial", "semantic", "qlens", "screen", "global_test")
REGIONS = ("name", "contents", "answer")


def panel():
    rows = []
    for i in range(279936, 280128):
        dev = i < 280000
        for r in p.panel(i, 1):
            if r["rel"] not in (
                ("base", "original") if dev else ("base", "same", "original", "rebind")
            ):
                continue
            r.update(id=len(rows), pair=len(rows) // 2, split="dev" if dev else "test")
            rows.append(r)
        if not dev:
            for r in p.panel(i, 1)[:2]:
                c = r["colors"]
                for j in (1, 2):
                    key = "The " + r["items"][j] + " is "
                    r["question"] = r["question"].replace(
                        key + c[j] + ".", key + c[3 - j] + "."
                    )
                c[1:] = c[1:][::-1]
                ans = c[r["side"]]
                r.update(
                    id=len(rows),
                    pair=len(rows) // 2,
                    rel="paint",
                    color=ans,
                    answer=ans,
                    aliases=[ans],
                )
                rows.append(r)
    return rows


def context(model, s, words, bank, u, pair):
    a, b = pair

    def ids(k):
        return [words.index(r[k]) for r in pair]

    return SimpleNamespace(
        model=model,
        s=s,
        bank=bank,
        u=u,
        words=words,
        a=a,
        b=b,
        marker=list(range(a["p1end"] + 1, a["p2end"] + 1)) if a["p2"] else [],
        obj=ids("object"),
        color=ids("color"),
        locker=ids("locker"),
        dest=list(range(a["chat"][4], len(a["ids"]))),
        rec=[sr.sel.capture(model, sr.c.cp.sequence(r), True) for r in pair],
    )


def query_gradient(q, k, v, g, mask, scale, axis):
    """Gradient of z dot axis w.r.t. post-RoPE query with K, V, gate fixed."""
    a = (q @ k.T * scale).masked_fill(mask, -torch.inf).softmax(-1)
    u = (g * axis) @ v.T
    return (a * (u - (a * u).sum(-1, keepdim=True))) @ k * scale


def groups(x):
    r = x.a
    text, _ = sr.chain_data.encode_prompt(x.s.tok, r["question"], x.s.style)
    enc = x.s.tok(
        text, add_special_tokens=x.s.style == "completion", return_offsets_mapping=True
    )
    start = text.index(r["question"])
    end = start + len(r["question"])
    keys = defaultdict(list)
    query_pos = rl.positions(x)["name"]
    for i, (l, h) in enumerate(enc.offset_mapping):
        word = text[l:h].strip()
        if i in query_pos:
            label = "query_name"
        elif l >= end:
            label = "chat"
        elif h <= start:
            label = "prefix"
        elif word and re.fullmatch(r"[^\w\s]+", word):
            label = "punctuation"
        elif word.lower() in (
            "has",
            "contains",
            "is",
            "in",
            "locker",
            "object",
            "color",
        ):
            label = "relation"
        else:
            label = "other"
            for kind, field in [
                ("name", "name"),
                ("locker", "locker"),
                ("object", "object"),
                ("color", "color"),
            ]:
                if word in rl.LABELS[kind]:
                    role = (
                        "source"
                        if word == x.a[field]
                        else "donor"
                        if word == x.b[field]
                        else "other"
                    )
                    label = kind + "_" + role
                    break
        keys[label].append(i)
    return keys


def semantic(parts, mask, scale, keys):
    q, k, _, _ = parts
    out = {}
    for label, i, j in [
        ("clean", 0, 0),
        ("query", 1, 0),
        ("key", 0, 1),
        ("both", 1, 1),
    ]:
        score = q[i] @ k[j].T * scale
        a = score.masked_fill(mask, -torch.inf).softmax(-1)
        values = []
        for idx in keys.values():
            valid = ~mask[:, idx]
            values.extend(
                [
                    (score[:, idx] * valid).sum() / valid.sum().clamp_min(1),
                    a[:, idx].sum(1).mean(),
                    valid.sum(),
                ]
            )
        out[label] = dict(
            zip(keys, torch.stack(values).view(-1, 3).tolist(), strict=True)
        )
    return out


def mediation(x, logs, counts):
    pos = rl.positions(x)
    keys = groups(x)
    jobs = [("sham", [], {})]
    for label, sites, idx, targets in [
        ("early", [C, A, D], pos["name"], [B, *LATE]),
        ("h19", [B], x.dest, LATE),
    ]:
        edit = p.transfer(x, sites, idx)
        jobs.append((label, edit, {}))
        buf, rec = p.capture(x, {t[0] for t in targets}, edit)
        joint = defaultdict(list)
        for t in targets:
            where = pos["all"] if t == B else x.dest
            actual = rec[t[:2]][:2, where, t[2]].float()
            z, err, parts, mask, scale = p.reconstruct(
                x, t, where, buf[t[0]], actual, details=True
            )
            name = label + "_" + rp.name(t)
            logs["semantic"](
                {
                    "world": x.a["world"],
                    "form": x.a["rel"],
                    "mode": name,
                    "groups": semantic(parts, mask, scale, keys),
                    "positions": where,
                    "error": err,
                }
            )
            counts["semantic"] += 1
            cuts = {"restore": p.restore([t], where)}
            for op, m in [
                ("q", 14),
                ("k", 13),
                ("v", 11),
                ("gate", 7),
                ("pattern", 12),
                ("replay", 15),
            ]:
                cuts[op] = [add(t, where, actual[1] - actual[0] + z[m] - z[15])]
            for op, patch in cuts.items():
                jobs.append((name + "_" + op, edit + patch, {"error": err}))
                if t in LATE:
                    joint[op] += patch
        for op, patch in joint.items():
            jobs.append((label + "_joint_" + op, edit + patch, {}))
    return jobs


def responses(x, edits, targets, idx):
    _, _, rec = sr.forward(
        x, [edits] + [[] for _ in range(24)], list({t[:2] for t in targets}), True
    )
    return {
        t: add(
            t, idx, rec[t[:2]][0, idx, t[2]].float() - rec[t[:2]][-1, idx, t[2]].float()
        )
        for t in targets
    }


def serial(x):
    pos = rl.positions(x)
    allpos = pos["all"]
    seed = p.transfer(x, [C], pos["name"])
    mid = [A, D, B]
    jobs = [("sham", [], {}), ("sender", seed, {})]
    a = responses(x, seed, mid, allpos)
    late = responses(x, seed, LATE, x.dest)
    for name, sites in [
        ("a", [A]),
        ("d", [D]),
        ("ad", [A, D]),
        ("b", [B]),
        ("ad_b", mid),
        ("control", [(15, "h", 3), (15, "h", 4), (19, "h", 3)]),
    ]:
        block = p.restore(sites, allpos)
        jobs.append(("block_" + name, seed + block, {}))
        if name in ("a", "ad"):
            jobs.append(("rescue_" + name + "_b", seed + block + [a[B]], {}))
    jobs.extend(
        [
            ("block_late", seed + p.restore(LATE, x.dest), {}),
            ("rescue_b_late", seed + p.restore([B], allpos) + list(late.values()), {}),
            ("replay_b", [a[B]], {}),
            ("replay_late", list(late.values()), {}),
        ]
    )
    for key, sites in [("a", [A]), ("ad", [A, D])]:
        first = [a[t] for t in sites]
        second = [responses(x, first, [B], allpos)[B]]
        third = responses(x, second, LATE, x.dest)
        jobs.extend(
            [
                (key + "_only", first, {}),
                (key + "_to_b", second, {}),
                (key + "_to_b_h0", [third[LATE[0]]], {}),
                (key + "_to_b_late", list(third.values()), {}),
                (key + "_without_b", first + p.restore([B], allpos), {}),
            ]
        )
    return jobs


def inputs(x):
    cache = p.capture(x, {19, 23})[0]
    for t in TARGETS:
        ref = [sr.c.get(r, t, 0, x.dest) for r in x.rec]
        z, e, parts, mask, scale = p.reconstruct(
            x, t, x.dest, cache[t[0]], ref, details=True
        )
        yield t, z, e, parts, mask, scale


def means(data):
    sums = defaultdict(list)
    for x in data:
        for t, _, _, parts, _, _ in inputs(x):
            for j, r in enumerate((x.a, x.b)):
                for field in ("locker", "object"):
                    sums[t, field, r[field]].append(parts[0][j])
    return {k: torch.stack(v).mean(0) for k, v in sums.items()}


def lens(x, mu):
    jobs = [("sham", [], {})]
    patches = defaultdict(list)
    meta = defaultdict(list)
    for t, z, e, parts, mask, scale in inputs(x):
        q, k, v, g = parts
        d = q[1] - q[0]
        direct = F.normalize(sr.sel.direct(x, t), dim=-1)
        rng = torch.Generator(device=q.device).manual_seed(x.a["world"] * 100 + t[2])
        changes = {"query": z[1] - z[0], "full": p.delta(x, t, x.dest)}
        for field, pair in [("object", x.obj), ("locker", x.locker)]:
            j = sr.c.axis(x.bank, t, pair)
            vec = direct[pair[1]] - direct[pair[0]]
            axes = {
                "j": query_gradient(q[0], k[0], v[0], g[0], mask, scale, j),
                "direct": query_gradient(q[0], k[0], v[0], g[0], mask, scale, vec),
                "mean": mu[t, field, x.b[field]] - mu[t, field, x.a[field]],
                "random": torch.randn(d.shape, device=d.device, generator=rng),
            }
            changes[field + "_output"] = ax.project(changes["full"], j)
            for method, axis in axes.items():
                proj = ax.project(d, axis)
                for budget, dq in [
                    ("natural", proj),
                    ("equal", F.normalize(proj, dim=-1) * d.norm(dim=-1, keepdim=True)),
                ]:
                    patched = [torch.stack([q[0] + dq, q[1]]), k, v, g]
                    changes[field + "_" + method + "_" + budget] = (
                        p.mix(patched, 0, mask, scale) - z[0]
                    )
        for mode, dz in changes.items():
            key = ("h19_" if t == B else "late_") + mode
            patches[key].append(add(t, x.dest, dz))
            meta[key].append([e, float(dz.norm()), float(changes["query"].norm())])
    return jobs + [(k, ed, {"diagnostics": meta[k]}) for k, ed in patches.items()]


def regions(x):
    i = rl.positions(x)["name"][0]
    return {
        "name": list(range(i, x.a["p1end"] + 1)),
        "contents": x.marker,
        "answer": list(range(x.a["p2end"] + 1, len(x.a["ids"]))),
    }


def screen(x, write, counts):
    # In the donor context replacing a write with its source value measures
    # restoration under an exact input swap, including sites before L11.
    scores = {}
    for role in ("send", "restore"):
        y = (
            x
            if role == "send"
            else SimpleNamespace(**{**vars(x), "a": x.b, "b": x.a, "rec": x.rec[::-1]})
        )
        for region, idx in regions(x).items():
            jobs = [(t, p.transfer(y, [t], idx)) for t in SITES]
            for chunk, logits, _, rec in rp.batches(y, jobs, [(23, "h")], False):
                margin = sr.margin(y, logits)
                shift = (margin - margin[-1]).tolist()
                obj = p.metrics(x, rec[23, "h"], x.dest)
                for i, (t, _) in enumerate(chunk):
                    scores[role, region, t] = shift[i]
                    write(
                        {
                            "world": x.a["world"],
                            "role": role,
                            "region": region,
                            "site": rp.name(t),
                            "shift": shift[i],
                            "suffix": obj[i],
                        }
                    )
                    counts["screen"] += 1
            log.info(
                "Scan %s %s world %s rows %s",
                role,
                region,
                x.a["world"],
                counts["screen"],
            )
    return scores


def rank(scores):
    frozen = {}
    for role in ("send", "restore"):
        for region in REGIONS:
            for kind, n in (("h", 4), ("m", 2)):
                pool = [t for t in SITES if t[1] == kind]

                def score(t, role=role, region=region):
                    return sum(d[role, region, t] for d in scores) / len(scores)

                frozen[role, region, kind] = sorted(pool, key=score, reverse=True)[:n]
    return frozen


def control(sites):
    rng = random.Random(280000)
    out = []
    for l, k, _ in sites:
        pool = [
            t
            for t in SITES
            if t[1] == k and (k == "m" or t[0] == l) and t not in sites + out
        ]
        out.append(rng.choice(pool))
    return out


def validation(x, frozen):
    jobs = [("sham", [], {}), ("embedding", [], {"token": True})]
    idx = regions(x)
    for (role, region, k), sites in frozen.items():
        for op, group in [
            ("best", sites[:1]),
            ("group", sites),
            ("control", control(sites)),
        ]:
            patch = (
                p.transfer(x, group, idx[region])
                if role == "send"
                else p.restore(group, idx[region])
            )
            jobs.append(
                (
                    role + "_" + region + "_" + k + "_" + op,
                    patch,
                    {"token": role == "restore"},
                )
            )
    send = frozen["send", "name", "h"]
    patch = p.transfer(x, send, idx["name"])
    for region in ("contents", "answer"):
        for kind in ("h", "m"):
            group = frozen["restore", region, kind]
            for mode, sites in [("group", group), ("control", control(group))]:
                jobs.append(
                    (
                        f"linked_{region}_{kind}_{mode}",
                        patch + p.restore(sites, idx[region]),
                        {},
                    )
                )
    return jobs


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(280000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)
    if not all(v["passed"] for v in stats.values()):
        raise ValueError("Gate below 80%")
    by = defaultdict(dict)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if not (a["ok"] and b["ok"] and len(a["ids"]) == len(b["ids"])):
            continue
        if sum(i != j for i, j in zip(a["ids"], b["ids"], strict=True)) != 1:
            continue
        for r in (a, b):
            p.annotate(s, r)
        by[a["world"]][a["rel"]] = (a, b)
    dev = [w for w in by if w < 280000 and "base" in by[w]]
    screen_dev = [w for w in by if w < 280000 and "original" in by[w]][:8]
    test = [w for w in by if w >= 280000 and len(by[w]) == 5][:64]
    if len(dev) < 32 or len(screen_dev) < 8 or len(test) < 40:
        raise ValueError("Too few matched scenes")
    atomic_json(
        root / "design.json",
        {
            "stats": stats,
            "dev": dev,
            "screen": screen_dev,
            "test": test,
            "sites": len(SITES),
            "targets": TARGETS,
            "metrics": ["locker", "object", "color", "direct_object"],
        },
    )
    log.info(
        "Selected %d mean, %d screen, %d test", len(dev), len(screen_dev), len(test)
    )
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, ax.LETTERS + rl.NAMES)

    def ctx(w, f):
        return context(model, s, words, bank, u, by[w][f])

    with torch.no_grad(), ExitStack() as stack:
        logs = {k: stack.enter_context(sr.m.journal(root, k)) for k in STAGES}
        counts = dict.fromkeys(logs, 0)
        status("mean")
        mu = means(ctx(w, "base") for w in dev)
        for t in TARGETS:
            for field in ("object", "locker"):
                if any((t, field, v) not in mu for v in rl.LABELS[field]):
                    raise ValueError("Missing mean class")
        for i, w in enumerate(test, 1):
            status("query", index=i, total=len(test))
            x = ctx(w, "base")
            frozen_lens = lens(x, mu)
            for f in ("base", "same", "paint"):
                y = x if f == "base" else ctx(w, f)
                if y.dest != x.dest:
                    raise ValueError("Unequal chat alignment")
                p.evaluate(y, "qlens", frozen_lens, logs, counts)
                if f != "paint":
                    p.evaluate(y, "mediation", mediation(y, logs, counts), logs, counts)
                    p.evaluate(y, "serial", serial(y), logs, counts)
            log.info("Query %d/%d world %d %s", i, len(test), w, counts)
        scores = []
        for i, w in enumerate(screen_dev, 1):
            status("screen", index=i, total=len(screen_dev))
            scores.append(screen(ctx(w, "original"), logs["screen"], counts))
        frozen = rank(scores)
        atomic_json(
            root / "frozen.json",
            {"_".join(key): [rp.name(t) for t in val] for key, val in frozen.items()},
        )
        for i, w in enumerate(test, 1):
            status("validation", index=i, total=len(test))
            x = ctx(w, "original")
            for f in ("original", "rebind"):
                y = x if f == "original" else ctx(w, f)
                p.check(x, y)
                p.evaluate(y, "global_test", validation(y, frozen), logs, counts)
            log.info("Validation %d/%d world %d %s", i, len(test), w, counts)
    for k, n in counts.items():
        if not n or sum(1 for _ in (root / (k + ".jsonl")).open()) != n:
            raise ValueError(k + " incomplete")
    atomic_json(root / "counts.json", counts)
