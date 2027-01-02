"""Replay, online semantic restoration and counterfactual early search."""

import json
import logging
import os
import random
from contextlib import ExitStack
from pathlib import Path

import torch

from . import review_axes as ax
from .review_circuit import atomic_json, sr

log = logging.getLogger(__name__)
HEADS = [
    (l, "h", h)
    for l, h in [
        (27, 1),
        (26, 17),
        (30, 21),
        (29, 3),
        (29, 9),
        (30, 20),
        (30, 7),
        (29, 2),
    ]
]
MLPS = [(28, "m", 0), (27, "m", 0)]
CORE = HEADS + MLPS
EARLY = sr.c.sites(0, 23)
FORMS = ("original", "paint", "contents")
name = sr.c.name


def panel():
    rows = []
    for w in range(249968, 250128):
        for form in FORMS:
            for j in (0, 1):
                r = sr.c.bd.scene(w, "D:neutral", j)
                obj, colors = r["items"][:], r["colors"][:]
                if form != "original":
                    colors[1:] = colors[1:][::-1]
                    if form == "paint":
                        for o, c, d in zip(obj, r["colors"], colors, strict=True):
                            r["question"] = r["question"].replace(
                                f"The {o} is {c}.", f"The {o} is {d}."
                            )
                    else:
                        obj[1:] = obj[1:][::-1]
                        for l, a, b in zip(r["letters"], r["items"], obj, strict=True):
                            r["question"] = r["question"].replace(
                                f"Locker {l} contains a {a}.",
                                f"Locker {l} contains a {b}.",
                            )
                r.update(
                    id=len(rows),
                    pair=len(rows) // 2,
                    rel=form,
                    split="test" if w >= 250000 else "dev",
                    items=obj,
                    subjects=obj,
                    colors=colors,
                    color=colors[j],
                    answer=colors[j],
                    aliases=[colors[j]],
                    country=obj[j],
                    object=obj[j],
                )
                rows.append(r)
    return rows


def controls(sites, seed):
    rng = random.Random(seed)
    result = []
    for l, k, _ in sites:
        pool = [
            t
            for t in sr.c.sites(l, l + 1)
            if t[1] == k and t not in sites + result + CORE
        ]
        if k == "m":
            pool = [
                t
                for t in sr.c.sites(24, 31)
                if t[1] == "m" and t not in CORE + result + sites
            ]
        result.append(rng.choice(pool))
    return result


def batches(x, jobs, record=(), gen=True):
    for i in range(0, len(jobs), 24):
        chunk = jobs[i : i + 24]
        logits, raw, rec = sr.forward(
            x,
            [ed for _, ed in chunk] + [[] for _ in range(25 - len(chunk))],
            record,
            gen,
        )
        yield chunk, logits, raw, rec


def sender(x):
    z = ax.captures(x)
    axes = torch.stack([sr.c.axis(x.bank, t, x.color) for t in ax.HEADS])
    return ax.edit(x, ax.project(z[1] - z[0], axes[:, None]))


def replay(x, patch, groups):
    keys = list({t[:2] for sites in groups.values() for t in sites})
    _, _, rec = sr.forward(x, [patch] + [[] for _ in range(24)], keys, True)

    def make(t):
        values = rec[t[:2]][0, x.dest, t[2]].clone()
        return (t, x.dest, lambda clean: values)

    cases = [("clean", []), ("sender", patch)]
    for key, sites in groups.items():
        cases.append(("replay_" + key, [make(t) for t in sites]))
        cases.append(("restore_" + key, patch + ax.clamp(x, sites)))
    return cases


class Remove:
    def __init__(self, v, keep=False):
        self.v = v
        self.keep = keep

    def live(self, clean, current):
        p = ax.project(current - clean, self.v)
        return clean + p if self.keep else current - p


def semantic(x, patch):
    gen = torch.Generator(device=x.u.device).manual_seed(x.a["world"])
    axes = {}
    for t in CORE:
        axes[t] = {k: sr.c.axis(x.bank, t, v) for k, v in sr.pairs(x).items()}
        axes[t]["random"] = torch.randn(
            axes[t]["color"].shape, device=x.u.device, generator=gen
        )
        axes[t]["wrong"] = sr.c.axis(
            x.bank, t, [x.color[0], x.words.index(x.a["colors"][2])]
        )
    jobs = [("sender", patch), ("restore_all", patch + ax.clamp(x, CORE))]
    for label, sites in [("all", CORE), ("heads", HEADS), ("mlps", MLPS)] + [
        (name(t), [t]) for t in CORE
    ]:
        for k in ("color", "object", "locker", "random", "wrong"):
            jobs.append(
                (
                    label + "_drop_" + k,
                    patch + [(t, x.dest, Remove(axes[t][k])) for t in sites],
                )
            )
        jobs.append(
            (
                label + "_keep_color",
                patch + [(t, x.dest, Remove(axes[t]["color"], True)) for t in sites],
            )
        )
    return jobs


def scores(x, jobs, write):
    for chunk, logits, raw, _ in batches(x, jobs):
        m = sr.margin(x, logits).tolist()
        for i, (mode, _) in enumerate(chunk):
            write(
                {
                    "world": x.a["world"],
                    "mode": mode,
                    "eligible": sr.chain_data.hit(raw[-1], x.a),
                    "hit": sr.chain_data.hit(raw[i], x.b),
                    "correct": sr.chain_data.hit(raw[i], x.a),
                    "raw": raw[i],
                    "clean": raw[-1],
                    "shift": m[i] - m[-1],
                    "margin": m[i],
                }
            )


def aligned(x):
    # Align from the last differing query token to the final input token.
    a, b = x.a["ids"], x.b["ids"]
    n = 0
    while n < min(len(a), len(b)) and a[-n - 1] == b[-n - 1]:
        n += 1
    if n == min(len(a), len(b)) or n < len(x.dest):
        raise ValueError("No aligned query difference")
    return list(range(len(a) - n - 1, len(a))), list(range(len(b) - n - 1, len(b)))


def early_edits(x, sites):
    left, right = aligned(x)
    result = {}
    for t in sites:
        d = sr.c.get(x.rec[1], t, 0, right) - sr.c.get(x.rec[0], t, 0, left)
        result[t] = {"full": d}
        for k, pair in sr.pairs(x).items():
            result[t][k] = ax.project(d, sr.c.axis(x.bank, t, pair))
    return result


def early_jobs(x, deltas, groups, screen):
    left, _ = aligned(x)

    def apply(delta):
        return lambda clean: clean + delta

    cases = [("sham", [])]
    if not screen:
        cases.append(("local_color", sender(x)))
    for label, sites in groups.items():
        for k in ("full",) if screen else ("full", "object", "locker", "color"):
            cases.append(
                (label + "_" + k, [(t, left, apply(deltas[t][k])) for t in sites])
            )
    return cases


def measure_early(x, original, deltas, groups, screen, write):
    if len(aligned(x)[0]) != len(aligned(original)[0]):
        raise ValueError("Suffix mismatch")
    values = {}
    for chunk, logits, raw, _ in batches(
        x, early_jobs(x, deltas, groups, screen), gen=not screen
    ):
        new = sr.margin(x, logits)
        old = sr.margin(original, logits)
        # Worst margin against the original source and the stale donor.
        robust = torch.minimum(new, new - old)
        shifts = torch.stack(
            [new - new[-1], old - old[-1], robust - robust[-1], new - old], 1
        ).tolist()
        for i, (key, _) in enumerate(chunk):
            a, b, c, d = shifts[i]
            values[key] = (a, b, c, d)
            if not screen:
                write(
                    {
                        "world": x.a["world"],
                        "form": x.a["rel"],
                        "mode": key,
                        "shift": a,
                        "old_shift": b,
                        "robust_shift": c,
                        "new_minus_old": d,
                        "raw": raw[i],
                        "clean": raw[-1],
                        "eligible": sr.chain_data.hit(raw[-1], x.a),
                        "hit": sr.chain_data.hit(raw[i], x.b),
                        "old": sr.chain_data.hit(raw[i], original.b),
                        "correct": sr.chain_data.hit(raw[i], x.a),
                    }
                )
    return values


def select(records):
    def score(t, kind):
        key = name(t) + "_full"
        vals = []
        for rec in records:
            p, q = rec["paint"][key], rec["contents"][key]
            # Demand a rise of the predicted answer over both alternatives.
            a = min(p[0], p[0] - p[1])
            b = min(q[0], q[0] - q[1]) if kind == "locker" else min(q[1], q[1] - q[0])
            vals.append(min(a, b))
        return sum(vals) / len(vals)

    groups = {}
    for kind in ("locker", "object"):
        rank = sorted(EARLY, key=lambda t: -score(t, kind))
        for n in (1, 4, 8):
            groups[kind + str(n)] = rank[:n]
        groups[kind + "_mlp"] = [t for t in rank if t[1] == "m"][:2]
        groups[kind + "_heads"] = [t for t in rank if t[1] == "h"][:4]
        rng = random.Random(250000)
        ctrl = []
        for l, k, h in rank[:8]:
            pool = [
                t
                for t in EARLY
                if t[1] == k and (k == "m" or t[0] == l) and t not in rank[:8] + ctrl
            ]
            ctrl.append(rng.choice(pool))
        groups[kind + "_control"] = ctrl
        for t in rank[:8]:
            groups[name(t)] = [t]
    return groups


def core_groups():
    groups = {"all": CORE, "heads": HEADS, "mlps": MLPS}
    for n in (1, 2, 4, 6):
        groups[f"first{n}_mlps"] = HEADS[:n] + MLPS
        groups[f"first{n}"] = HEADS[:n]
    for t in CORE:
        groups["without_" + name(t)] = [v for v in CORE if v != t]
        groups[name(t)] = [t]
    for j in range(3):
        group = controls(CORE, 250000 + j)
        groups[f"control{j}"] = group
        groups[f"same_mlp{j}"] = group[:8] + MLPS
    return groups


def run(model, s, prompts, widths, root, status):
    torch.manual_seed(250000)
    status("behavior")
    rows, _ = sr.chain_data.prepare(s, root, panel())
    stats, _ = sr.chain_data.qualify(rows)
    if not all(v["passed"] for v in stats.values()):
        raise ValueError("Below paired gate")
    by = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a["ok"] and b["ok"]:
            by.setdefault(a["world"], {})[a["rel"]] = (a, b)
    shared = [w for w, v in by.items() if len(v) == 3]
    dev = [w for w in shared if w < 250000][:16]
    test = [w for w in shared if w >= 250000][:96]
    if len(dev) < 12 or len(test) < 64:
        raise ValueError("Insufficient common worlds")
    status("fit")
    words, bank, u = sr.c.fit(model, s, prompts[:4], widths, ax.LETTERS)

    def context(w, form):
        x = sr.sel.context(model, s, words, bank, u, by[w][form], {})
        x.words = words
        return x

    with torch.no_grad(), ExitStack() as stack:
        logs = {
            k: stack.enter_context(sr.m.journal(root, k))
            for k in ("screen", "replay", "semantic", "early")
        }
        records = []
        candidates = {name(t): [t] for t in EARLY}
        previous = os.environ.get("PATHS_SCREEN_RUN")
        if previous:
            old = Path(previous)

            def read(folder, key):
                return json.loads((folder / (key + ".json")).read_bytes())

            if read(old, "protocol") != read(root, "protocol"):
                raise ValueError("Different screening protocol")
            before, now = read(old, "behavior"), read(root, "behavior")
            for row in now["rows"]:
                row.pop("color", None)
            if before != now and read(old, "behavior") != read(root, "behavior"):
                raise ValueError("Different behavioral data")
            with (old / "screen.jsonl").open() as f:
                saved = [json.loads(line) for line in f]
            if [r["world"] for r in saved] != dev or any(
                set(r[k]) != {"sham"} | {name(t) + "_full" for t in EARLY}
                for r in saved
                for k in FORMS[1:]
            ):
                raise ValueError("Incomplete or mismatched screening")
            for row in saved:
                logs["screen"](row)
                records.append(row)
            atomic_json(root / "screen_source.json", {"source": str(old)})
            log.info("Reused %d verified screen worlds", len(saved))
        for i, w in enumerate([] if previous else dev, 1):
            status("screen", index=i, total=len(dev))
            x = context(w, "original")
            d = early_edits(x, EARLY)
            rec = {
                form: measure_early(context(w, form), x, d, candidates, True, None)
                for form in FORMS[1:]
            }
            records.append(rec)
            logs["screen"](dict(world=w, **rec))
            log.info("Screen %d/%d", i, len(dev))
        groups = select(records)
        sites = sorted({t for ts in groups.values() for t in ts})
        core = core_groups()
        atomic_json(
            root / "design.json",
            {
                "stats": stats,
                "dev": dev,
                "test": test,
                "early": groups,
                "core": core,
                "words": words,
            },
        )
        if previous and read(old, "design") != read(root, "design"):
            raise ValueError("Selection changed")
        for i, w in enumerate(test, 1):
            status("test", index=i, total=len(test))
            x = context(w, "original")
            patch = sender(x)
            scores(x, replay(x, patch, core), logs["replay"])
            scores(x, semantic(x, patch), logs["semantic"])
            d = early_edits(x, sites)
            for form in FORMS[1:]:
                measure_early(context(w, form), x, d, groups, False, logs["early"])
            log.info("Test %d/%d world %d", i, len(test), w)
    counts = {
        "screen": len(dev),
        "replay": len(test) * (2 + 2 * len(core)),
        "semantic": len(test) * 80,
        "early": len(test) * 2 * (2 + 4 * len(groups)),
    }
    for k, n in counts.items():
        with (root / (k + ".jsonl")).open() as f:
            if sum(1 for _ in f) != n:
                raise ValueError(k + " incomplete")
    atomic_json(root / "counts.json", counts)
