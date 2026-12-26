"""Source binding, QK mediation and orthographic controls on a single checkpoint."""

import logging
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from . import (
    binding_data as data,
)
from . import (
    binding_fit,
    trace_scan,
)
from . import (
    binding_path as path,
)
from . import (
    crossed_patch as cp,
)
from . import (
    query_grad as g,
)
from .identification_lens import HEADS
from .routes import chain_data, m
from .universal import capture

log = logging.getLogger(__name__)


def meta(a):
    return {"pair": a["pair"], "world": a["world"], "side": a["side"], "rel": a["rel"]}


def run_edits(model, s, a, b, pos, base, cases, write, query=None):
    idx = list(range(len(pos)))
    entries = list(cases.items())
    for start in range(0, len(entries), 10):
        chunk = entries[start : start + 10]
        jobs = [
            [((23, "h", h), pos, (base + d)[idx, j]) for j, h in enumerate(HEADS)]
            for _, d in chunk
        ]
        with g.tap(model, a["pos"], [None] * len(jobs) + [query, None]):
            logits, raw, _ = cp.forward(
                model, s, cp.sequence(a), jobs + [[], []], generate=True
            )
        margin = trace_scan.margin(s, logits, a, b)
        for j, (name, d) in enumerate(chunk):
            write(
                dict(
                    **meta(a),
                    mode=name,
                    norm=float(d.norm()),
                    raw=raw[j],
                    clean=raw[-1],
                    query=raw[-2],
                    eligible=chain_data.hit(raw[-1], a),
                    hit=chain_data.hit(raw[j], b),
                    correct=chain_data.hit(raw[j], a),
                    shift=float(margin[j] - margin[-1]),
                    query_shift=float(margin[-2] - margin[-1]),
                    query_hit=chain_data.hit(raw[-2], b),
                )
            )


def choose(rows):
    result = {}
    for kind in ("source", "D:neutral"):
        group = [r for r in rows if r["rel"] == kind]
        if not group:
            continue
        j = torch.tensor([r["j"] for r in group], dtype=torch.float32).mean(0)
        q = torch.tensor([r["qk"] for r in group], dtype=torch.float32).mean(0)
        names = group[0]["names"]
        result[kind] = {}
        for key, scores in [("j", j), ("qk", q)]:
            top = scores.topk(4).indices.tolist()
            controls = []
            matched = []
            for i in top:
                candidates = [
                    n
                    for n in range(len(names))
                    if n not in top + controls
                    and names[n].split("H")[0] == names[i].split("H")[0]
                ]
                if not candidates:
                    candidates = [
                        n
                        for n in range(len(names))
                        if n not in top + controls and names[n].startswith("MLP")
                    ]
                if not candidates:
                    continue
                matched.append(i)
                controls.append(min(candidates, key=lambda n: abs(float(scores[n]))))
            result[kind][key] = [names[i] for i in top]
            if controls:
                result[kind][key + "_low"] = [names[i] for i in controls]
                if len(matched) < len(top):
                    result[kind][key + "_matched"] = [names[i] for i in matched]
    return result


def investigate(model, s, a, b, words, maps, logs, selection):
    source = a["rel"] == "source"
    rec, q, rope = path.record(model, a, b, source)
    direction = 1 if not a["side"] else -1
    r = path.Path(model, rec, rope, {**a, "sources": a["sources"][::direction]}, source)
    axes, old, new = path.contrast(words, maps, a, b, source)
    names, v, j, layers = path.writers(model, rec, r.pos, axes, source)
    qk = r.scan(v)
    scores = (j[:, 0] - j[:, 1]) * direction / 2 if source else j[:, 0]
    summary = dict(
        **meta(a),
        names=names,
        j=scores.tolist(),
        qk=qk[:, 0].tolist(),
        split=a["split"],
    )
    logs["writers"](
        dict(
            **summary,
            all_heads=qk.tolist(),
            layers=layers,
            error=r.error,
            delta_norm=float(r.delta.norm()),
            decomposition_error=float(
                (r.delta - v.sum(0)).norm() / r.delta.norm().clamp_min(1e-8)
            ),
        )
    )
    if selection is None:
        return summary
    delta = r.delta
    obj = path.projection(delta, axes["B", 22])
    resid = maps["B", 22]

    def project(x, y):
        return path.projection(delta, resid[words.index(y)] - resid[words.index(x)])

    partial = {
        "full": delta,
        "sham": delta * 0,
        "object": obj,
        "remainder": delta - obj,
        "rescaled": F.normalize(obj, dim=-1) * delta.norm(dim=-1, keepdim=True),
        "initial": project(old[0].upper(), new[0].upper()),
        "color": project(a["answer"], b["answer"]),
    }
    gen = torch.Generator(device=delta.device).manual_seed(a["world"])
    partial["random"] = F.normalize(
        torch.randn(delta.shape, device=delta.device, generator=gen), dim=-1
    ) * obj.norm(dim=-1, keepdim=True)
    if not source:
        direct = v[names.index("L19H11")]
        partial.update(direct=direct, indirect=delta - direct)
        for l in [19, 20, 21, 22]:
            partial[f"layer{l}"] = v[
                [
                    i
                    for i, n in enumerate(names)
                    if n.startswith(f"L{l}H") or n == f"MLP{l}"
                ]
            ].sum(0)
    for k, sites in selection.get(a["rel"], {}).items():
        part = v[[names.index(t) for t in sites]].sum(0)
        partial[k] = part
        if not k.endswith("low"):
            partial[k + "_removed"] = delta - part
            for t in sites:
                partial[t] = v[names.index(t)]
    cases = {}

    def add(label, mode, deltas):
        z, sc = r.route(torch.stack(list(deltas.values())), mode)
        for i, (name, d) in enumerate(deltas.items()):
            key = label + "_" + name
            cases[key] = z[i]
            logs["routes"](
                dict(
                    **meta(a),
                    mode=key,
                    qk_delta=sc[i].tolist(),
                    clean_qk=r.score[0].tolist(),
                    norm=float(d.norm()),
                )
            )

    add("key" if source else "query", "k" if source else "q", partial)
    if source:
        add("value", "v", {"full": delta, "object": obj, "remainder": delta - obj})
        add("kv", "kv", {"full": delta})
    else:
        cases["native"] = r.native[1, r.dest] - r.native[0, r.dest]
    main = cases["key_full" if source else "query_full"]
    for i, h in enumerate(HEADS):
        only = torch.zeros_like(main)
        only[:, i] = main[:, i]
        cases[f"H{h}"] = only
    writer_tests(model, s, a, b, r, rec, selection.get(a["rel"], {}), logs["patch"], q)
    run_edits(model, s, a, b, r.dest, r.native[0, r.dest], cases, logs["effects"], q)


def writer_tests(model, s, a, b, r, rec, selection, write, q):
    """Patch selected native outputs, allowing the intervening layers to recompute."""

    def edits(sites, row):
        values = []
        for name in sites:
            if name.startswith("MLP"):
                k = int(name[3:])
                site = (k, "m", 0)
                tensor = rec["mlp", k][row, r.pos]
            else:
                k, h = map(int, name[1:].split("H"))
                site = (k, "h", h)
                tensor = rec["z", k][row, r.pos].reshape(
                    len(r.pos), 16 if k % 4 == 3 else 32, -1
                )[:, h]
            values.append((site, r.pos, tensor))
        return values

    if not selection:
        return
    conditions = dict(selection)
    if q is not None:
        conditions["direct"] = ["L19H11"]
    for reverse in (False, True):
        jobs = [edits(sites, int(not reverse)) for sites in conditions.values()]
        background = b if reverse and q is None else a
        intervention = q if reverse else None
        with g.tap(model, a["pos"], [intervention] * (len(jobs) + 1)):
            logits, raw, z = cp.forward(
                model,
                s,
                cp.sequence(background),
                jobs + [[]],
                [(23, "h")],
                generate=True,
            )
        margin = trace_scan.margin(s, logits, a, b)
        change = z[23, "h"][:, r.dest].float()[:, :, HEADS]
        ref = r.native[1, r.dest] - r.native[0, r.dest]
        for i, k in enumerate(conditions):
            gain = (
                (change[i] - change[-1]) * ref
            ).sum() / ref.square().sum().clamp_min(1e-9)
            write(
                dict(
                    **meta(a),
                    mode=k,
                    restore=reverse,
                    raw=raw[i],
                    baseline=raw[-1],
                    shift=float(margin[i] - margin[-1]),
                    alignment=float(gain),
                    hit=chain_data.hit(raw[i], b),
                    correct=chain_data.hit(raw[i], a),
                    baseline_hit=chain_data.hit(raw[-1], b),
                    baseline_correct=chain_data.hit(raw[-1], a),
                )
            )


def lexical(model, s, a, b, words, head, direct, logs, edit):
    def z(r):
        return (
            capture(model, cp.sequence(r))["z", 23][0, r["pos"] :]
            .float()
            .reshape(-1, 16, head.size(-1))[:, HEADS]
        )

    x, y = z(a), z(b)
    d = y - x
    i, j = [words.index(t["object"]) for t in (a, b)]
    u, v = [words.index(t["object"][0].upper()) for t in (a, b)]
    for method, w in (("pooled", head), ("direct", direct)):
        val = torch.einsum("hd,chd->hc", d[-1], w)
        for k, row in enumerate([*val, val.mean(0)]):
            logs["lexical"](
                dict(
                    **meta(a),
                    method=method,
                    site=[*HEADS, "mean"][k],
                    old=words[i],
                    new=words[j],
                    length=len(a["ids"]),
                    low=words[int(row.argmin())],
                    high=words[int(row.argmax())],
                    old_rank=int((row <= row[i]).sum()),
                    new_rank=int((row >= row[j]).sum()),
                    object_score=float(row[j] - row[i]),
                    initial_score=float(row[v] - row[u]),
                    scores=row[[i, j, u, v]].tolist(),
                )
            )
    if not edit:
        return
    obj = path.projection(d, head[j] - head[i])
    ini = path.projection(d, head[v] - head[u])
    other = path.projection(d, head[words.index("X")] - head[words.index("Z")])
    cases = {
        "full": d,
        "sham": d * 0,
        "object": obj,
        "initial": ini,
        "minus_initial": d - ini,
        "minus_object": d - obj,
        "other": F.normalize(other, dim=-1) * ini.norm(dim=-1, keepdim=True),
    }
    if u != v:
        cases["initial_matched"] = F.normalize(ini, dim=-1) * obj.norm(
            dim=-1, keepdim=True
        )
    run_edits(
        model, s, a, b, list(range(a["pos"], len(a["ids"]))), x, cases, logs["spelling"]
    )


def run(model, s, prompts, corpus, args, root, status):
    status("behavior")
    rows, _ = chain_data.prepare(s, root, data.panel())
    stats, _ = chain_data.qualify(rows)
    jobs = data.schedule(rows, stats)
    for r in rows:
        if not r["rel"].startswith("F:"):
            data.annotate(s, r)
        else:
            data.locker_data.annotate(s, r)
            r["pos"] = r["chat"][4]
    m.atomic_json(root / "design.json", {"stats": stats, "jobs": jobs, "heads": HEADS})
    if not any(jobs.values()):
        raise ValueError("No qualified family")
    status("lens")
    words, maps, head, direct = binding_fit.fit(
        model, s, prompts, corpus, args.dim_batch, root
    )
    m.atomic_json(root / "words.json", words)
    with torch.no_grad(), ExitStack() as st:
        logs = {
            k: st.enter_context(m.journal(root, k))
            for k in ("writers", "routes", "effects", "patch", "lexical", "spelling")
        }
        dev = []
        selection = None
        for stage, ids in jobs.items():
            status(stage, total=len(ids))
            for n, i in enumerate(ids, 1):
                a, b = rows[i : i + 2]
                if stage in ("lex", "edits"):
                    lexical(model, s, a, b, words, head, direct, logs, stage == "edits")
                else:
                    for x, y in [(a, b), (b, a)]:
                        row = investigate(model, s, x, y, words, maps, logs, selection)
                        if stage == "dev":
                            dev.append(row)
                log.info("Binding %s %d/%d %s", stage, n, len(ids), a["rel"])
            if stage == "dev":
                selection = choose(dev)
                m.atomic_json(root / "selection.json", selection)
        log.info("Peak %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
