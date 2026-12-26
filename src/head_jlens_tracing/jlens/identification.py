"""Semantic identification, controlled relevance and attention mechanisms in one session."""

import logging
from contextlib import ExitStack

import torch

from . import (
    identification_data as data,
)
from . import (
    identification_lens as lens,
)
from . import (
    identification_qk as qk,
)
from .routes import chain_data, m


def run(model, s, prompts, corpus, args, root, status):
    status("behavior")
    words, panels = lens.lexicon(s.tok, corpus)
    rows, _ = chain_data.prepare(s, root, data.panel())
    stats, _ = chain_data.qualify(rows)
    pairs = data.select(rows, stats)
    natural = [(a, b) for a, b in pairs if a["rel"] != "D"]
    deep = [(a, b) for a, b in pairs if a["rel"] == "D"][:32]
    directions = [t for a, b in deep for t in ((a, b), (b, a))]
    m.atomic_json(
        root / "plan.json",
        {
            "words": words,
            "panels": panels,
            "stats": stats,
            "heads": lens.HEADS,
            "methods": lens.METHODS,
            "pairs": [a["pair"] for a, b in natural],
            "deep": [a["world"] for a, b in deep],
        },
    )
    if not any(a["split"] == "dev" for a, b in natural):
        raise ValueError("No development calibration pairs")
    status("lens")
    bank, res = lens.fit(model, s, prompts, words, args.dim_batch)
    torch.save((bank.cpu(), res.cpu()), root / "maps.pt")
    with ExitStack() as st:
        logs = {
            k: st.enter_context(m.journal(root, k))
            for k in ("identity", "structure", "attention", "mechanism")
        }
        status("natural")
        records = []
        for i, (a, b) in enumerate(natural, 1):
            records.append((a, lens.observe(model, a, b, bank, res)))
            if i % 32 == 0:
                logging.getLogger(__name__).info("Natural %d/%d", i, len(natural))
        status("ranking")
        sd, scale = lens.evaluate(records, words, panels, logs)
        torch.save(
            {
                "dev_sd": sd,
                "contrast_sd": scale,
                "responses": torch.stack([v for a, v in records]),
            },
            root / "responses.pt",
        )
        logging.getLogger(__name__).info("Identity and structure complete")
        for i, (a, b) in enumerate(directions, 1):
            if len(a["ids"]) != len(b["ids"]):
                raise ValueError("Misaligned query")
            status("mechanism", job=i, total=len(directions))
            qk.run_pair(model, s, a, b, bank, words, logs)
            logging.getLogger(__name__).info("Mechanism %d/%d", i, len(directions))
        logging.getLogger(__name__).info(
            "Peak %.2f GiB; D gate passed=%s",
            torch.cuda.max_memory_allocated() / 2**30,
            stats["D_test"]["passed"],
        )
