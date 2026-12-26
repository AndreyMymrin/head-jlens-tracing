"""One-session study of receiver specificity and adaptive routing."""

import logging
from contextlib import ExitStack
from types import SimpleNamespace

import torch

from . import (
    binding_data as bd,
)
from . import (
    binding_path as bp,
)
from . import (
    relay_core as c,
)
from . import (
    relay_factor as factor,
)
from . import (
    relay_mediation as med,
)
from . import (
    relay_rank as rank,
)
from .routes import chain_data, m
from .universal import capture

log = logging.getLogger(__name__)
LOGS = [
    "screen",
    "importance",
    "groups",
    "geometry",
    "directions",
    "factorial",
    "interaction",
    "omega",
    "neural",
    "neurons",
    "mediation",
    "opposition",
    "natural",
    "recovery_scan",
    "global",
]


def context(model, s, rows, i, words, bank, u, logs):
    a, b, k, _ = rows[i : i + 4]
    for r in (a, b, k):
        bd.annotate(s, r)
    ctx = SimpleNamespace(
        model=model,
        s=s,
        a=a,
        b=b,
        k=k,
        logs=logs,
        bank=bank,
        u=u,
        paths={},
        rec={},
        dest=list(range(a["pos"], len(a["ids"]))),
    )
    ctx.obj = [words.index(r["object"]) for r in (a, b)]
    ctx.color = [words.index(r["answer"]) for r in (a, b)]
    for arm, donor in (("q", b), ("k", k)):
        rec, query, rope = bp.record(model, a, donor, arm == "k")
        ctx.rec[arm] = rec
        ctx.paths[arm] = bp.Path(model, rec, rope, a, arm == "k")
        if arm == "q":
            ctx.query = query
    with c.g.tap(model, a["pos"]) as buf:
        ctx.natural = capture(
            model, torch.cat([c.cp.sequence(b), c.cp.sequence(a)]), True
        )
        ctx.clean_query = buf["q"][1, a["pos"], 11].clone()
    ctx.grads = c.derivatives(model, s, a, b, bank, ctx.obj, ctx.color)
    return ctx


def omega_scores(ctx):
    keys = c.sites(19, 23)
    vals = []
    for t in keys:
        delta = c.get(ctx.rec["q"], t, 1, ctx.dest) - c.get(
            ctx.rec["q"], t, 0, ctx.dest
        )
        vals.append(
            torch.stack([delta @ c.axis(ctx.bank, t, ctx.obj, i) for i in range(3)])
        )
    return torch.stack(vals).cpu()


def omega_sites(scores):
    values = torch.stack(scores).abs().mean(0)
    keys = c.sites(19, 23)
    return {
        key: [
            (keys[i // values.size(2)], i % values.size(2))
            for i in values[:, j].flatten().topk(6).indices.tolist()
        ]
        for j, key in enumerate(["pooled", "same", "future"])
    }


def grouped(ctx, selected):
    cases = {}
    for arm, group in rank.FIXED.items():
        for j in (0, 4):
            cases[arm + "_" + str(j)] = (
                [rank.native(ctx, arm, t) for t in group[j : j + 4]],
                None,
            )
    for label, sites in selected.items():
        for j, (t, offset) in enumerate(sites):
            for row in [0, 1]:
                cases[f"{label}_{j}_{row}"] = (
                    [rank.write_edit(ctx.rec["q"], t, [ctx.dest[offset]], row)],
                    ctx.query if row == 0 else None,
                )
    c.evaluate(ctx, "groups", cases)


def run(model, s, prompts, widths, root, status):
    status("behavior")
    rows, _ = chain_data.prepare(s, root, c.panel())
    counts, jobs = c.schedule(rows)
    m.atomic_json(
        root / "design.json",
        {
            "counts": counts,
            "jobs": jobs,
            "deep": 8,
            "direction": 12,
            "scan": [c.name(t) for t in c.sites(0, 32)],
            "arms": {
                arm: [c.name(t) for t in c.sites(0 if arm == "k" else 19, 23)]
                for arm in ("k", "q")
            },
            "features": [
                "j",
                "direct",
                "write_norm",
                "grad",
                "native_norm",
                "h0",
                "h9",
                "h6",
            ],
        },
    )
    log.info("Four-corner eligibility %s", counts)
    if (
        any(5 * ok < 4 * total for ok, total in counts.values())
        or min(map(len, jobs.values())) < 8
    ):
        raise ValueError("Insufficient behavioral support")
    status("lens")
    words, bank, u = c.fit(model, s, prompts, widths)
    with torch.no_grad(), ExitStack() as st:
        logs = {k: st.enter_context(m.journal(root, k)) for k in LOGS}
        pool = {}
        scores = []
        omega = []
        means, selected, chosen = {}, {}, {}
        for stage in ("dev", "test"):
            ids = jobs[stage]
            status(stage, total=len(ids))
            for n, i in enumerate(ids):
                ctx = context(model, s, rows, i, words, bank, u, logs)
                dev = stage == "dev"
                log.info(
                    "Relay %s %d/%d world=%s screening",
                    stage,
                    n + 1,
                    len(ids),
                    ctx.a["world"],
                )
                for arm in ("k", "q"):
                    rank.rank(ctx, arm, not dev and n < 8)
                if dev:
                    rank.dev_vectors(ctx, pool)
                    scores.append(med.neural(ctx, None))
                    omega.append(omega_scores(ctx))
                else:
                    if n < 8:
                        rank.global_cases(ctx)
                    if n < 12:
                        log.info("World %d receiver VJPs", ctx.a["world"])
                        rank.directions(ctx, means)
                    log.info("World %d factorial and mediation", ctx.a["world"])
                    factor.factorial(ctx)
                    med.neural(ctx, selected)
                    med.mediation(ctx)
                    grouped(ctx, chosen)
                    med.opposition(ctx)
                del ctx
                log.info("Finished %s %d/%d", stage, n + 1, len(ids))
            if stage == "dev":
                means = {k: torch.stack(v).mean(0) for k, v in pool.items()}
                selected = med.freeze(scores)
                chosen = omega_sites(omega)
                m.atomic_json(
                    root / "frozen.json",
                    {
                        "neurons": selected,
                        "omega": chosen,
                        "dev": jobs["dev"],
                        "fixed": rank.FIXED,
                    },
                )
                torch.save(means, root / "directions.pt")
        log.info("Peak %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
