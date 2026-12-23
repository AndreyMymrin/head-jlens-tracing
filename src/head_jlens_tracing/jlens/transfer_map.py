"""Single-load transfer, mediation, balanced retention and independent discovery."""

import logging
import random
from contextlib import ExitStack

import torch

from . import dose
from . import routes as r
from . import transfer_paths as paths
from .routes import chain_data, m

logger = logging.getLogger(__name__)
GEO = ("capital", "currency", "language", "continent")
KEEP = (0.10, 0.25, 0.5, 0.75, 0.875, 0.95)
FRESH = """Bremen Germany Berlin
Lille France Paris
Nagoya Japan Tokyo
Seville Spain Madrid
Turin Italy Rome
Curitiba Brazil Brasilia
Bergen Norway Oslo
Manchester United_Kingdom London
Adelaide Australia Canberra
Monterrey Mexico Mexico_City
Malmo Sweden Stockholm
Chengdu China Beijing
Incheon South_Korea Seoul
Alexandria Egypt Cairo
Braga Portugal Lisbon
Da_Nang Vietnam Hanoi
Calgary Canada Ottawa
Turku Finland Helsinki
Graz Austria Vienna
Gdansk Poland Warsaw
Granada Spain Madrid
Dresden Germany Berlin
Sapporo Japan Tokyo
Bordeaux France Paris"""


def panel():
    rows = chain_data.make_rows()
    for i, line in enumerate(FRESH.splitlines()):
        city, country, answer = [v.replace("_", " ") for v in line.split()]
        t = i // 2 % 2
        q = (
            f"Which national capital governs the country containing {city}?"
            if t
            else f"Identify the capital of the nation containing {city}."
        )
        rows.append(
            {
                "id": len(rows),
                "pair": len(rows) // 2,
                "rel": "fresh",
                "split": "test",
                "template": t,
                "country": country,
                "answer": answer,
                "aliases": [answer],
                "question": q + " Answer with just the name.",
            }
        )
    return rows


def plans(rows, tests):
    result = {}
    for rel in sorted({j["rel"] for j in tests}):
        dev = [
            {
                "rel": rel,
                "pair": a["pair"],
                "source": a["id"],
                "donor": b["id"],
                "template": a["template"],
            }
            for a, b in zip(rows[::2], rows[1::2])
            if a["rel"] == rel and a["split"] == "dev" and a["ok"] and b["ok"]
        ]
        eligible = [j for j in tests if j["rel"] == rel]
        if rel != "fresh" and len(dev) < 2:
            logger.warning("Skipping %s: fewer than two eligible dev pairs", rel)
            continue
        sample = eligible if rel == "fresh" else random.Random(921).sample(eligible, 12)
        result[rel] = {"dev": dev, "test": sample}
    if not result:
        raise RuntimeError("No eligible tasks")
    return result


def masks(scores):
    """Match head counts in every layer. Percentages apply to unprotected layers."""
    for name, v in scores.items():
        rank = []
        for l in range(32):
            idx = [i for i, t in enumerate(r.HEADS) if t[0] == l]
            rank.append(sorted(idx, key=lambda i: float(v[i]), reverse=True))
        for protect in (0, 4):
            for f in KEEP:
                keep = torch.zeros(len(r.HEADS), dtype=torch.bool)
                for l, ids in enumerate(rank):
                    n = len(ids) if l < protect else max(1, round(len(ids) * f))
                    keep[ids[:n]] = True
                yield name + f"_protect{protect}", f, keep


def ranking(dev):
    values = torch.stack(dev).mean(0)
    scores = dict(zip(("pooled", "attribution", "same", "future", "norm"), values))

    def percentile(x):
        return x.argsort().argsort().float() / (len(x) - 1)

    scores["hybrid"] = (
        percentile(scores["pooled"]) + percentile(scores["attribution"])
    ) / 2
    for i in range(3):
        scores["random" + str(i)] = torch.rand(
            len(r.HEADS), generator=torch.Generator().manual_seed(920 + i)
        )
    return scores


def dev_metrics(model, s, x, clean, bank, idx, delta, answers):
    basic = r.dev_scores(model, x, bank, idx, delta, s, answers)
    extra = []
    for l in range(32):
        v = clean[l, "h"][0].float()
        diff = torch.stack([delta[l, "h", i] for i in range(v.size(1))], 1)
        axes = bank[l, "h"][1:, idx[1]] - bank[l, "h"][1:, idx[0]]
        scores = torch.einsum("phd,khd->kph", diff, axes).abs().sum(1)
        extra.append(torch.cat([scores, v.norm(dim=-1).mean(0)[None]]))
    return torch.cat([basic, torch.cat(extra, 1).cpu()])


def fit(model, s, prompts, widths, words):
    w = s.model.lm_head.weight.detach()
    u = torch.stack(
        [
            w[s.tok.encode(" " + word, add_special_tokens=False)].float().mean(0)
            for word in words
        ]
    ) * (1 + s.model.model.norm.weight.detach().float())
    parts = []
    for i in range(0, len(words), 64):
        logger.info("Omega chunk %d/%d", i // 64 + 1, (len(words) + 63) // 64)
        parts.append(r.fit_chunk(model, prompts, u[i : i + 64], widths, 8))
    return {k: m.unit(torch.cat([p[k] for p in parts], 1).cuda()) for k in r.KEYS}


def inputs(model, s, rows, j, bank, words):
    a, b = rows[j["source"]], rows[j["donor"]]
    x = m.sequence(a)
    idx = [words.index(v[k]) for k in ("country", "answer") for v in (a, b)]
    answers = [s.tok.encode(v["answer"], add_special_tokens=False) for v in (a, b)]
    _, _, clean = m.forward(model, s, x, [[]], r.KEYS)
    _, _, donor = m.forward(model, s, m.sequence(b), [[]], r.KEYS)
    order = r.mapped(a, b)
    delta = {}
    for l in range(32):
        change = donor[l, "h"][0, order].float() - clean[l, "h"][0].float()
        for n in range(change.size(1)):
            delta[l, "h", n] = change[:, n]
    return a, b, x, idx, answers, clean, delta, dose.contrasts(bank, idx, r.KEYS)


def development(model, s, rows, plan, bank, words, rel, root):
    metrics = []
    channel = []
    for j in plan["dev"]:
        _a, _b, x, idx, answers, clean, delta, axes = inputs(
            model, s, rows, j, bank, words
        )
        metrics.append(dev_metrics(model, s, x, clean, bank, idx, delta, answers))
        if rel in GEO:
            direction = axes[r.H[:2]][r.H[2], :, 0]
            _, effect = dose.derivative(
                model, s, x, r.z(clean, r.B), delta[r.B], direction, [0.0, 0.25], True
            )
            channel.append(effect.cpu())
    scores = ranking(metrics)
    groups = {}
    info = {"scores": {k: v.tolist() for k, v in scores.items()}}
    if channel:
        avg = torch.stack(channel).mean(0)
        groups = dose.controls(avg)
        info.update(
            groups={k: "all" if isinstance(v, slice) else v for k, v in groups.items()},
            signed_contribution=avg.tolist(),
        )
    selection = {}
    if rel in ("capital", "locker"):
        senders = paths.candidate_senders(scores)
        scans = []
        for j in plan["dev"]:
            _a, _b, x, idx, answers, clean, delta, axes = inputs(
                model, s, rows, j, bank, words
            )
            scans.append(paths.scan(model, s, x, clean, delta, axes, senders).cpu())
        selection = paths.receivers(senders, scans)
        info.update(
            discovery=[{"sender": t, "targets": v} for t, v in selection.items()],
            dev_response=torch.stack(scans).tolist(),
        )
    cases = list(masks(scores))
    info["budgets"] = [(name, f, int(mask.sum())) for name, f, mask in cases]
    m.atomic_json(root / f"{rel}_selection.json", info)
    return cases, groups, selection


def letter(row):
    facts = row["question"].split(". ")
    q = " ".join(facts[12:])
    return next(f[-1] for f in facts if " has locker " in f and f.split()[0] in q)


def token_maps(a, b, bank, words, clean, axes):
    # All clean scores use donor minus source axes. Save position x site x contrast.
    cols = []
    for k, g in axes.items():
        if a["rel"] == "locker":
            src, dst = (words.index(letter(v)) for v in (a, b))
            extra = bank[k][0, dst] - bank[k][0, src]
            g = torch.cat([g, extra[..., None]], -1)
        cols.append(torch.einsum("phd,hdc->phc", clean[k][0].float(), g))
    return torch.cat(cols, dim=1).cpu()


def run(model, s, prompts, widths, args, root, status):
    status("behavior")
    rows, tests = chain_data.prepare(s, root, panel())
    jobs = plans(rows, tests)
    for a in rows:
        a["groups"] = r.positions(s, a)
    words = sorted(
        {a[k] for a in rows if a["rel"] in jobs for k in ("country", "answer")}
    )
    words = sorted(set(words).union("KLMN"))
    m.atomic_json(
        root / "plan.json",
        {
            "plans": jobs,
            "words": words,
            "sites": r.SITES,
            "heads": r.HEADS,
            "curve_sites": dose.SITES,
            "alphas": dose.ALPHAS,
            "positions": [v["groups"] for v in rows],
        },
    )
    status("omega")
    bank = fit(model, s, prompts, widths, words)
    total = sum(len(v["test"]) for v in jobs.values())
    done = 0
    with ExitStack() as stack, torch.no_grad():

        def log(name):
            return stack.enter_context(m.journal(root, name))

        curve, serial, prune, discover = [
            log(k) for k in ("curve", "serial", "pruning", "discovery")
        ]
        for rel, plan in jobs.items():
            status("development", family=rel, done=done, total=total)
            if rel != "fresh":
                cases, groups, selection = development(
                    model, s, rows, plan, bank, words, rel, root
                )
            scans = []
            for j in plan["test"]:
                status("test", family=rel, pair=j["pair"], done=done, total=total)
                a, b, x, _idx, answers, clean, delta, axes = inputs(
                    model, s, rows, j, bank, words
                )
                if rel in GEO:
                    logger.info("Dose and clamps %s pair %s", rel, j["pair"])
                    downstream = {k: axes[k] for k in dose.DOWN}
                    y = dose.curve(
                        model,
                        s,
                        x,
                        a,
                        b,
                        j,
                        clean,
                        delta,
                        downstream,
                        answers,
                        groups,
                        curve,
                    )
                    if not torch.isfinite(y).all():
                        raise ValueError("Nonfinite response")
                    torch.save(y, root / f"curve_{j['pair']}.pt")
                if rel in (*GEO, "fresh"):
                    logger.info("Path tests %s pair %s", rel, j["pair"])
                    paths.serial(
                        model, s, x, a, b, j, clean, delta, answers, axes, serial
                    )
                if rel != "fresh":
                    logger.info("Balanced masks %s pair %s", rel, j["pair"])
                    r.prune_cases(
                        model,
                        s,
                        x,
                        a,
                        b,
                        cases,
                        j,
                        lambda v: prune(v) if v["ranking"] != "clean" else None,
                    )
                    if selection:
                        logger.info("Independent discovery %s pair %s", rel, j["pair"])
                        torch.save(
                            token_maps(a, b, bank, words, clean, axes),
                            root / f"tokens_{j['pair']}.pt",
                        )
                        scans.append(
                            paths.scan(
                                model, s, x, clean, delta, axes, list(selection)
                            ).cpu()
                        )
                        paths.discover(
                            model,
                            s,
                            x,
                            a,
                            b,
                            j,
                            clean,
                            delta,
                            axes,
                            answers,
                            selection,
                            discover,
                        )
                done += 1
                logger.info("Finished %d/%d %s pair %d", done, total, rel, j["pair"])
            if scans:
                torch.save(torch.stack(scans), root / f"{rel}_discovery.pt")
    logger.info("Peak allocated %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
