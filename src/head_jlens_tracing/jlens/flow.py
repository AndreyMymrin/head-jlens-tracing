"""One-load circuit completion, abstraction, integration, sparsity and opposition."""

import logging
from contextlib import ExitStack

import torch

from . import (
    flow_binding as binding,
)
from . import (
    flow_grad as grad,
)
from . import (
    flow_paths as paths,
)
from . import (
    flow_sparse as sparse,
)
from . import (
    relay,
)
from . import (
    relay_core as c,
)
from .routes import chain_data, m

LOGS = [
    "routing",
    "completion",
    "subsets",
    "binding",
    "quadrature",
    "integrated",
    "ablation",
    "sparse",
    "opposition",
    "reverse",
    "scan",
    "reverse_scan",
]


def run(model, s, prompts, widths, root, status):
    status("behavior")
    rows, _ = chain_data.prepare(s, root, c.panel(offset=98500))
    counts, jobs = c.schedule(rows)
    logging.getLogger(__name__).info("Core gates %s", counts)
    m.atomic_json(
        root / "design.json",
        {
            "counts": counts,
            "jobs": jobs,
            "scan": [c.name(t) for t in c.sites(0, 32)],
            "heads": c.HEADS,
        },
    )
    if (
        any(5 * ok < 4 * n for ok, n in counts.values())
        or min(map(len, jobs.values())) < 8
    ):
        raise ValueError("Core behavioral gate failed")
    status("families")
    panels = binding.prepare(s, root)
    status("lens")
    extra = binding.NEW + [a for a, b in binding.ALIASES] + ["cap", "can"]
    words, bank, u = c.fit(model, s, prompts, widths, extra)
    with torch.no_grad(), ExitStack() as st:
        logs = {k: st.enter_context(m.journal(root, k)) for k in LOGS}
        pool = {}
        scores = {"q": [], "k": []}
        ablations = []
        donors = {}
        for n, i in enumerate(jobs["dev"]):
            status("dev", world=n + 1, total=len(jobs["dev"]))
            logging.getLogger(__name__).info(
                "Dev %d/%d world %d", n + 1, len(jobs["dev"]), rows[i]["world"]
            )
            ctx = relay.context(model, s, rows, i, words, bank, u, logs)
            length = len(ctx.a["ids"])
            if length not in donors:
                donors[length] = (
                    ctx.a["world"],
                    {l: ctx.rec["q"]["z", l][0].clone() for l in range(32)},
                )
            for arm, samples in scores.items():
                samples.append(paths.score_missing(ctx, arm))
            grad.test(ctx, pool, True)
            if n < 4:
                logging.getLogger(__name__).info("Single-head ablations %d/4", n + 1)
                ablations.append(sparse.screen(ctx))
            del ctx
        orders = {
            k: [
                c.sites(0, 23)[j]
                for j in torch.stack(v).mean(0).argsort(descending=True).tolist()
            ]
            for k, v in scores.items()
        }
        ranks = sparse.choose(ablations, orders)
        plan = [i for i in jobs["test"] if len(rows[i]["ids"]) in donors][:8]
        if not plan:
            raise ValueError("No aligned donors")
        m.atomic_json(
            root / "frozen.json",
            {
                "orders": orders,
                "ranks": ranks,
                "donors": {str(k): x[0] for k, x in donors.items()},
                "sparse": plan,
            },
        )
        torch.save(
            {key: [(x.cpu(), sorted(y)) for x, y in val] for key, val in pool.items()},
            root / "dev.pt",
        )
        for n, i in enumerate(jobs["test"]):
            ctx = relay.context(model, s, rows, i, words, bank, u, logs)
            for stage, fun in [
                ("completion_subsets", lambda ctx=ctx: paths.paths(ctx, orders)),
                ("integrated", lambda ctx=ctx: grad.test(ctx, pool, False)),
                ("opposition", lambda ctx=ctx: paths.opposition(ctx)),
                (
                    "sparse",
                    lambda ctx=ctx, i=i: sparse.evaluate(
                        ctx, rows[i : i + 4], ranks, donors[len(ctx.a["ids"])][1]
                    ),
                ),
            ]:
                if (stage == "integrated" and n >= 12) or (
                    stage == "sparse" and i not in plan
                ):
                    continue
                logging.getLogger(__name__).info(
                    "Test %d/%d world %d %s",
                    n + 1,
                    len(jobs["test"]),
                    ctx.a["world"],
                    stage,
                )
                status(stage, world=n + 1, total=len(jobs["test"]))
                fun()
            del ctx
        status("binding", total=len(panels))
        for i, g in enumerate(panels):
            logging.getLogger(__name__).info(
                "Binding %d/%d %s %d", i + 1, len(panels), g[0]["rel"], g[0]["world"]
            )
            binding.evaluate(model, s, g, words, bank, logs)
        logging.getLogger(__name__).info(
            "Peak GPU %.2f GiB", torch.cuda.max_memory_allocated() / 2**30
        )
