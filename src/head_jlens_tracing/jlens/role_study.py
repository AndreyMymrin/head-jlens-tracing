"""Verify interpretable circuit roles, with one checkpoint and one projected lens fit."""

import logging
import time
from contextlib import ExitStack
from functools import partial

import torch

from . import crossed_patch as cp
from . import query_grad as g
from . import (
    role_data as data,
)
from . import (
    role_edits as edits,
)
from . import (
    role_scores as scores,
)
from . import (
    role_spaces as spaces,
)
from . import trace_scan as scan
from . import trace_study as prev
from . import transfer_map
from .routes import chain_data, m

log = logging.getLogger(__name__)
LOGS = (
    "features",
    "boundary",
    "replicate",
    "spaces",
    "norms",
    "remap",
    "position",
    "matched",
    "opposition",
)
ITEMS = ("ring", "book", "key", "coin", "pen", "ball", "cup", "hat")


def inputs(model, s, rows, j, bank, words):
    a, b = [rows[j["rel"], j["world"], side] for side in (j["side"], 1 - j["side"])]
    idx = data.references(rows, a, b, words)
    axes = scan.contrasts(bank, idx)
    x, y = cp.sequence(a), cp.sequence(b)
    with scan.patterns(model) as pat:
        natural, qu = prev.capture_pair(model, s, torch.cat([x, y]), a)
    return a, b, x, natural, qu, axes, pat


def evaluate(model, s, write, meta, args, cases):
    a, b, x, natural, _, axes, _ = args
    cases = list(cases)
    if len({j[0] for j in cases}) != len(cases):
        raise ValueError("Duplicate intervention")
    read = {t[:2] for t in edits.PROBES + edits.TRIPLE}
    for start in range(0, len(cases), 12):
        batch = cases[start : start + 12]
        jobs = [v for _, v, _ in batch] + [[] for _ in range(14 - len(batch))]
        with g.tap(model, a["pos"], [q for _, _, q in batch]) as tap:
            logits, raw, z = cp.forward(model, s, x, jobs, read, generate=True)
            qk = g.scores(model, tap, a)
            fixed = g.scores(model, {**tap, "k": tap["k"][-1:].expand_as(tap["k"])}, a)
        margin = scan.margin(s, logits, a, b)
        probes = edits.probe_values(z, natural, axes)
        vals = z[23, "h"][:, -1].float()
        responses = torch.einsum("bhd,chd->bhc", vals - vals[-1], axes[23, "h"][0, 1:])
        responses = responses[:, [t[2] for t in edits.TRIPLE]]
        for i, (label, _, _) in enumerate(batch):
            write(
                dict(
                    **meta,
                    mode=label,
                    raw=raw[i],
                    clean=raw[-1],
                    clean_ok=chain_data.hit(raw[-1], a),
                    correct=chain_data.hit(raw[i], a),
                    donor_hit=chain_data.hit(raw[i], b),
                    base=float(margin[-1]),
                    shift=float(margin[i] - margin[-1]),
                    sham=float(margin[-2] - margin[-1]),
                    qk_shift=float(qk[i, 0] - qk[-1, 0]),
                    fixed_shift=float(fixed[i, 0] - fixed[-1, 0]),
                    triple=responses[i].tolist(),
                    probes=probes[i].tolist(),
                )
            )


def observe(model, s, rows, j, args, write, models, rec=None, patterns=None):
    a, _, x, natural, qu, axes, pat = args
    ra, rb = [rows["D", j["world"], side] for side in (j["side"], 1 - j["side"])]
    role = j["rel"] in data.ROLES
    # Use D's color contrast regardless of the hidden label. Keep the same 3 alternatives.
    grad = scan.gradients(
        model, s, x, {**ra, "pos": a["pos"]}, rb, qu[0 if role else 1]
    )
    if role:
        v = scores.features(model, natural, axes, grad, pat, a["pos"], 1, 0)
    else:
        v = scores.features(model, rec, axes, grad, patterns, a["pos"], 0, 2)
    write(
        dict(
            **j,
            features=v.tolist(),
            predictions=scores.predict(v, models) if role else {},
        )
    )
    return v, grad


def train(model, s, rows, bank, words, jobs, root, logs, status):
    dev = []
    labeled = []
    samples = {"empirical": [], "color_svd": []}
    for i, j in enumerate(jobs):
        args = inputs(model, s, rows, j, bank, words)
        a, _, x, natural, qu, _, _ = args
        if j["stage"] == "dev_d":
            rec, _, pat = prev.collect(model, s, x, a, natural, qu, True)
            v, _ = observe(model, s, rows, j, args, logs["features"], {}, rec, pat)
            dev.append(v)
        else:
            v, _ = observe(model, s, rows, j, args, logs["features"], {})
            labeled.append((j["rel"], v))
            if j["side"] == 0 and j["rel"] in ("F", "E"):
                label = "empirical" if j["rel"] == "F" else "color_svd"
                samples[label].append(spaces.collect(natural, a))
        if (i + 1) % 8 == 0 or i + 1 == len(jobs):
            status("development", done=i + 1, total=len(jobs))
    ranks = scores.freeze(dev)
    models = scores.compare(labeled, ranks)
    basis = spaces.basis(samples, bank[23, "h"].device)
    torch.save({k: v.cpu() for k, v in basis.items()}, root / "basis.pt")
    m.atomic_json(
        root / "selection.json",
        {
            "ranks": ranks,
            "models": models,
            "basis": {k: list(v.shape) for k, v in basis.items()},
        },
    )
    return ranks, models, basis


def test_job(model, s, rows, j, bank, words, logs, params, items, remap):
    ranks, models, basis = params
    args = inputs(model, s, rows, j, bank, words)
    a, _, x, natural, qu, axes, _ = args
    if j["stage"] == "roles":
        observe(model, s, rows, j, args, logs["features"], models)
        return
    run = partial(evaluate, model, s)
    if j["stage"] in ("short", "long"):
        run(logs["position"], j, args, edits.position(a, natural, qu))
        return
    rec, _, pat = prev.collect(model, s, x, a, natural, qu, j["stage"] == "d")
    run(logs["opposition"], j, args, edits.opposition(rec, qu))
    if j["stage"] == "c":
        return
    _, grad = observe(model, s, rows, j, args, logs["features"], {}, rec, pat)
    run(logs["replicate"], j, args, edits.replicate(rec, qu))
    run(logs["boundary"], j, args, edits.boundary(natural, rec))
    run(logs["matched"], j, args, scores.resets(a, rec, qu, ranks))
    vec = spaces.vectors(
        rec, natural, axes, grad, basis, items, 31 * j["world"] + j["side"]
    )
    logs["norms"](dict(**j, vectors=spaces.diagnostics(vec)))
    run(logs["spaces"], j, args, spaces.probes(vec, qu[1]))
    if j["world"] in remap:
        twin = {**j, "rel": "R"}
        other = inputs(model, s, rows, twin, bank, words)
        y = other[3][23, "h"][0][:, [t[2] for t in edits.TRIPLE]].float()
        # The displacement comes entirely from D. Use R only as the background and for scoring.
        cases = [
            ("native_query", [], other[4][1]),
            ("clean", [], None),
            *spaces.probes(vec, qu[1], y),
        ]
        run(logs["remap"], twin, other, cases)


def run(model, s, prompts, widths, args, root, status):
    status("behavior")
    raw, _ = chain_data.prepare(s, root, data.panel())
    plan = data.schedule(raw)
    data.prepare(s, raw)
    rows = {(r["rel"], r["world"], r["side"]): r for r in raw}
    jobs = list(data.jobs(plan))
    dev = [j for j in jobs if j["stage"].startswith("dev")]
    test = [j for j in jobs if not j["stage"].startswith("dev")]
    words = sorted(set(ITEMS) | {r[k] for r in raw for k in data.base.FIELDS})
    m.atomic_json(
        root / "plan.json",
        dict(
            **plan,
            jobs=jobs,
            words=words,
            up=data.base.UP,
            triple=edits.TRIPLE,
            legacy=edits.LEGACY,
            probes=edits.PROBES,
            boundaries=edits.BOUNDARIES,
            groups=edits.GROUPS,
            methods=scores.METHODS,
            positions=scores.POSITIONS,
            budgets=scores.BUDGETS,
            doses=spaces.DOSES,
            logs=LOGS,
            locations=[
                {
                    "id": r["id"],
                    "offsets": r["offsets"],
                    "groups": r["groups"],
                    "pos": r["pos"],
                }
                for r in raw
            ],
        ),
    )
    if not test:
        raise ValueError("No qualified tests")
    status("lens")
    bank = transfer_map.fit(model, s, prompts, widths, words)
    with torch.no_grad(), ExitStack() as st:
        logs = {name: st.enter_context(m.journal(root, name)) for name in LOGS}
        w = bank[23, "h"][0, [words.index(k) for k in ITEMS]][
            :, [t[2] for t in edits.TRIPLE]
        ].transpose(0, 1)
        items = w - w.mean(1, keepdim=True)
        params = train(model, s, rows, bank, words, dev, root, logs, status)
        for i, j in enumerate(test):
            status(
                "testing",
                done=i,
                total=len(test),
                rel=j["rel"],
                world=j["world"],
                side=j["side"],
            )
            start = time.monotonic()
            test_job(
                model,
                s,
                rows,
                j,
                bank,
                words,
                logs,
                params,
                items,
                plan["worlds"]["remap"],
            )
            log.info(
                "Role test %d/%d %s world=%d side=%d %.2fs",
                i + 1,
                len(test),
                j["rel"],
                j["world"],
                j["side"],
                time.monotonic() - start,
            )
        status("tested", done=len(test), total=len(test))
    log.info("Peak allocation %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
