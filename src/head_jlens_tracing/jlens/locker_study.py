"""Frozen Locker replication, concept-specific edits and distributed mediation."""

import logging
from contextlib import ExitStack

import torch

from . import locker_data as data
from . import locker_qk as qk
from . import routes as r
from . import transfer_map
from .locker_qk import T
from .routes import chain_data, m

log = logging.getLogger(__name__)
RECEIVER = (23, "h", 0)
CONTROL = [(19, "h", i) for i in (1, 4, 7)]
KEYS = [k for k in r.KEYS if k > (19, "h")]
SITES = [t for t in r.SITES if t[:2] in KEYS]
READ = [T, RECEIVER, (23, "h", 8), (24, "h", 25), (27, "h", 2)]
SIZES = (1, 2, 4, 8, 12)


def align(a, b):
    n, z = len(a["ids"]), len(b["ids"])
    if len(a["chat"]) != len(b["chat"]):
        raise ValueError("Chat roles differ")
    # Match common prefix and suffix exactly, interpolate the edited span.
    l = 0
    while l < min(n, z) and a["ids"][l] == b["ids"][l]:
        l += 1
    h = 0
    while h < min(n, z) - l and a["ids"][n - h - 1] == b["ids"][z - h - 1]:
        h += 1
    width = z - h - l
    return (
        list(range(l))
        + [min(z - 1, l + (i * width) // (n - l - h)) for i in range(n - l - h)]
        + list(range(z - h, z))
    )


def pair_axes(bank, words, a, b):
    idx = [words.index(v[k]) for k in data.FIELDS for v in (a, b)]
    return {k: bank[k][0, idx] for k in [T[:2], *KEYS]}


def packet(model, s, rows, j, bank, words):
    a, b = rows[j["source"]], rows[j["donor"]]
    x, y = m.sequence(a), m.sequence(b)
    keys = [T[:2], *KEYS]
    _, _, clean = m.forward(model, s, x, [[]], keys)
    _, _, donor = m.forward(model, s, y, [[]], [T[:2], RECEIVER[:2]])
    order = align(a, b)
    diff = {t: r.z(donor, t)[order] - r.z(clean, t) for t in [T, RECEIVER, *CONTROL]}
    return a, b, x, y, clean, diff, pair_axes(bank, words, a, b)


def suffix(clean, diff, pos, t=T):
    value = r.z(clean, t).clone()
    value[pos] += diff[t][pos]
    return value


def jobs(edits):
    return [
        (t, list(range(v.size(0))) if v.ndim == 2 else [-1], v)
        for t, v in edits.items()
    ]


def scan(model, s, x, a, clean, diff, axes):
    patch = suffix(clean, diff, a["chat"])
    _, _, rec = m.forward(model, s, x, [jobs({T: patch}), []], KEYS)
    outputs = []
    for k in KEYS:
        delta = rec[k][0].float() - rec[k][1].float()
        g = axes[k][1::2] - axes[k][::2]
        semantic = torch.einsum("phd,chd->phc", delta, g)
        outputs.append(torch.cat([semantic, delta.norm(dim=-1, keepdim=True)], -1))
    y = torch.cat(outputs, 1)
    if not y.isfinite().all():
        raise ValueError("Invalid scan")
    return y.cpu()


def candidates(scans):
    # Rank by mean peak object or color response over prompt positions.
    score = torch.stack([v[:, :, 2:4].abs().amax((0, 2)) for v in scans]).mean(0)
    eligible = [i for i in score.argsort(descending=True).tolist() if SITES[i][0] < 31]
    pool = [RECEIVER]
    for kind, n in [("h", 12), ("m", 6)]:
        pool.extend(
            [
                SITES[i]
                for i in eligible
                if SITES[i][1] == kind and SITES[i] != RECEIVER
            ][:n]
        )
    return pool, score.tolist()


def color_score(tok, logits, word):
    ids = sorted(
        {tok.encode(v, add_special_tokens=False)[0] for v in [word, word.capitalize()]}
    )
    return torch.logsumexp(logits[:, ids].float(), -1)


def measure(model, s, x, a, b, j, cases, axes, write, generate=True):
    target = b["answer"] if a["answer"] != b["answer"] else a["foil"]
    records = {t[:2] for t in READ} if generate else set()
    for start in range(0, len(cases), 12):
        batch = cases[start : start + 12]
        pack = [jobs(e) for _, e in batch] + [[] for _ in range(14 - len(batch))]
        logits, raw, rec = m.forward(model, s, x, pack, records, generate=generate)
        margins = color_score(s.tok, logits, target) - color_score(
            s.tok, logits, a["answer"]
        )
        if generate:
            vectors = []
            for t in READ:
                v = rec[t[:2]][:, :, t[2]].float()
                z = torch.stack([v[:, a["chat"]].mean(1), v[:, -1]], 1)
                vectors.append(z @ axes[t[:2]][:, t[2]].T)
            scores = torch.stack(vectors, 1)
        for i, (mode, _) in enumerate(batch):
            item = dict(
                **j,
                mode=mode,
                target=target,
                delta=float(margins[i] - margins[-1]),
                clean_margin=float(margins[-1]),
                sham=float(margins[-2] - margins[-1]),
            )
            if generate:
                item.update(
                    raw=raw[i],
                    baseline=raw[-1],
                    clean_ok=chain_data.hit(raw[-1], a),
                    correct=chain_data.hit(raw[i], a),
                    donor_hit=chain_data.hit(raw[i], b),
                    scores=scores[i].tolist(),
                    baseline_scores=scores[-1].tolist(),
                )
            write(item)


def develop(model, s, rows, plan, bank, words, root, write):
    scans = []
    for j in plan["dev"]:
        a, _b, x, _y, clean, diff, axes = packet(model, s, rows, j, bank, words)
        scans.append(scan(model, s, x, a, clean, diff, axes))
    pool, score = candidates(scans)
    impacts = []
    for j in plan["dev"]:
        a, b, x, _y, clean, diff, axes = packet(model, s, rows, j, bank, words)
        patch = suffix(clean, diff, a["chat"])
        cases = [("chat", {T: patch})] + [
            (str(t), {T: patch, t: r.z(clean, t)}) for t in pool
        ]
        out = []
        measure(model, s, x, a, b, j, cases, axes, out.append, False)
        for row in out:
            write(row)
        impacts.append([out[0]["delta"] - v["delta"] for v in out[1:]])
    effect = torch.tensor(impacts).mean(0)
    rank = [pool[i] for i in effect.argsort(descending=True).tolist()[: max(SIZES)]]
    controls = []
    for t in rank:
        # MLP controls use a different nearby layer (one MLP per layer).
        valid = [
            v for v in SITES if v[0] < 31 and v[1] == t[1] and v not in rank + controls
        ]
        controls.append(min(valid, key=lambda v: abs(v[0] - t[0])))
    m.atomic_json(
        root / "receivers.json",
        {
            "pool": pool,
            "score": score,
            "impact": effect.tolist(),
            "rank": rank,
            "controls": controls,
        },
    )
    return rank, controls


def restore(clean, chat, rank, controls):
    cases = [
        ("chat", {T: chat}),
        ("receiver_last", {T: chat, RECEIVER: r.z(clean, RECEIVER)[-1]}),
        ("receiver_all", {T: chat, RECEIVER: r.z(clean, RECEIVER)}),
    ]
    for i, t in enumerate(rank):
        cases.append((f"single{i}", {T: chat, t: r.z(clean, t)}))
    for name, sites in [("rank", rank), ("control", controls)]:
        for n in SIZES:
            cases.append(
                (name + str(n), {T: chat, **{t: r.z(clean, t) for t in sites[:n]}})
            )
    for kind in ("h", "m"):
        cases.append(
            (kind, {T: chat, **{t: r.z(clean, t) for t in rank if t[1] == kind}})
        )
    return cases


def concepts(clean, diff, axes, pos, seed):
    base = r.z(clean, T)
    d = diff[T][pos]
    g = axes[T[:2]][:, T[2]]
    cases = []
    for i, k in enumerate(data.FIELDS):
        pair = g[2 * i : 2 * i + 2]
        change = m.project(d, pair)
        for label, v in [(k, change), (k + "_remove", d - change)]:
            z = base.clone()
            z[pos] += v
            cases.append((label, {T: z}))
    for label, v in [
        ("joint", m.project(d, g)),
        ("random", m.noise(d.flatten(), seed).reshape_as(d) * d.norm()),
    ]:
        z = base.clone()
        z[pos] += v
        cases.append((label, {T: z}))
    return cases


def experiment(model, s, rows, j, bank, words, root, selected, logs):
    a, b, x, y, clean, diff, axes = packet(model, s, rows, j, bank, words)
    pos = a["chat"]
    chat = suffix(clean, diff, pos)
    full = r.z(clean, T) + diff[T]
    cases = [
        ("full", {T: full}),
        ("chat", {T: chat}),
        ("boundary", {T: suffix(clean, diff, [-1])}),
    ]
    for t in [RECEIVER, *CONTROL]:
        cases.append((str(t), {t: suffix(clean, diff, pos, t)}))
    measure(model, s, x, a, b, j, cases, axes, logs["replication"])
    if j["deep"] or a["kind"] != "D":
        measure(
            model,
            s,
            x,
            a,
            b,
            j,
            concepts(clean, diff, axes, pos, j["pair"]),
            axes,
            logs["concepts"],
        )
    if not j["deep"]:
        return
    name = str(j["source"])
    g = axes[T[:2]][:, T[2]].T
    tensors, changes = qk.capture(model, s, x, y, pos, g)
    tensors["scan"] = scan(model, s, x, a, clean, diff, axes)
    torch.save(tensors, root / f"trace_{name}.pt")
    base = r.z(clean, T)
    cases = []
    for key, v in changes.items():
        edit = base.clone()
        edit[pos] += v
        cases.append((key, {T: edit}))
    for i, p in enumerate(pos):
        remove = chat.clone()
        remove[p] = base[p]
        cases.extend(
            [(f"only{i}", {T: suffix(clean, diff, [p])}), (f"omit{i}", {T: remove})]
        )
    measure(model, s, x, a, b, j, cases, axes, logs["attention"])
    if selected:
        measure(
            model,
            s,
            x,
            a,
            b,
            j,
            restore(clean, chat, *selected),
            axes,
            logs["mediation"],
        )


def matched_groups(reference):
    from .frozen_channels import TOP128

    # Match individual absolute clean activations without replacement per set.
    values = reference.detach().abs().cpu()
    available = torch.ones(len(values), dtype=torch.bool)
    available[list(TOP128)] = False
    groups = {"native": None, "all": slice(None)}
    for n in (32, 64, 128):
        groups[f"top{n}"] = list(TOP128[:n])
    for seed in range(3):
        gen = torch.Generator().manual_seed(2612 + seed)
        pool = available.nonzero().flatten()
        groups[f"random{seed}"] = pool[
            torch.randperm(len(pool), generator=gen)[:128]
        ].tolist()
        valid = available.clone()
        idx = []
        for channel in TOP128:
            distance = (
                (values - values[channel]).abs().masked_fill(~valid, float("inf"))
            )
            nearest = distance.topk(5, largest=False).indices
            pick = int(nearest[torch.randint(5, (1,), generator=gen).item()])
            valid[pick] = False
            idx.append(pick)
        groups[f"matched{seed}"] = idx
    return groups


def suppression(model, s, rows, j, bank, words, write):
    from . import dose

    a, b = rows[j["source"]], rows[j["donor"]]
    x = m.sequence(a)
    keys = [r.B[:2]]
    _, _, ca = m.forward(model, s, x, [[]], keys)
    _, _, cb = m.forward(model, s, m.sequence(b), [[]], keys)
    base = r.z(ca, r.B)
    change = r.z(cb, r.B)[align(a, b)] - base
    g = bank[r.H[:2]][0, [words.index(v["country"]) for v in (a, b)], r.H[2]]
    axis = g[1] - g[0]
    ref, _ = dose.derivative(model, s, x, base, change, axis, [0.0, 0.125], True)
    answers = [s.tok.encode(v["answer"], add_special_tokens=False) for v in (a, b)]
    for mode, indices in matched_groups(ref).items():
        with dose.clamp(model, x.size(1) - 1, indices, ref):
            alphas = [0.0, 0.125, 0.5, 1.0]
            slopes, values = dose.derivative(model, s, x, base, change, axis, alphas)
            _, alt = dose.derivative(
                model, s, x, base, change, axis, [*alphas, *alphas]
            )
            cases = [(str(v), {r.B: base + v * change}, None) for v in alphas]
            result = []
            r.evaluate(model, s, x, answers, cases, j, result.append)
            write(
                dict(
                    **j,
                    mode=mode,
                    channels="all" if isinstance(indices, slice) else indices,
                    mean_abs=float(ref[indices].abs().mean())
                    if indices is not None
                    else None,
                    alphas=alphas,
                    slope=slopes.tolist(),
                    scores=values.tolist(),
                    alt=alt.tolist(),
                    delta=[v["delta"] for v in result],
                    sham=[v["sham"] for v in result],
                )
            )


def run(model, s, prompts, widths, args, root, status):
    status("behavior")
    rows, eligible = chain_data.prepare(s, root, data.panel())
    for row in rows:
        data.annotate(s, row)
    plan = data.schedule(rows, eligible)
    words = sorted({v[k] for v in rows for k in (*data.FIELDS, "country") if k in v})
    m.atomic_json(
        root / "plan.json",
        dict(
            **plan,
            words=words,
            sites=SITES,
            read=READ,
            fields=data.FIELDS,
            chat=[v["chat"] for v in rows],
            sender=T,
        ),
    )
    if not plan["test"] and not plan["geo"]:
        raise ValueError("No family qualified")
    status("omega")
    bank = transfer_map.fit(model, s, prompts, widths, words)
    counts = {k: len(v) for k, v in plan.items()}
    log.info("Planned pairs and directions %s", counts)
    with ExitStack() as stack, torch.no_grad():
        logs = {
            name: stack.enter_context(m.journal(root, name))
            for name in (
                "development",
                "replication",
                "concepts",
                "attention",
                "mediation",
                "suppression",
            )
        }
        status("development", counts=counts)
        selected = None
        if plan["dev"]:
            selected = develop(
                model, s, rows, plan, bank, words, root, logs["development"]
            )
        for stage in ("test", "geo"):
            total = counts[stage]
            for i, j in enumerate(plan[stage]):
                if i % 5 == 0:
                    status(stage, done=i, total=total)
                if stage == "geo":
                    suppression(model, s, rows, j, bank, words, logs["suppression"])
                else:
                    experiment(model, s, rows, j, bank, words, root, selected, logs)
                log.info(
                    "%s %d/%d %s pair=%d source=%d deep=%s",
                    stage,
                    i + 1,
                    total,
                    j["rel"],
                    j["pair"],
                    j["source"],
                    j.get("deep"),
                )
    log.info("Peak allocated %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
