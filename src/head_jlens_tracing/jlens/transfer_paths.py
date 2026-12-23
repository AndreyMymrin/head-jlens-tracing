"""Direct residual-edge replay, matched controls and discovery on development examples."""

import random
from contextlib import ExitStack

import torch

from . import routes as r
from .dose import response
from .routes import A, B, H, J, chain_data, m, va

M26 = (26, "m", 0)
M27 = (27, "m", 0)
TARGETS = (B, H, M26, M27)
SCHEDULE = (-0.25, 0.25, 0.5, 0.75, 1.0)


def direct(model, s, x, t, write):
    """Add the upstream residual difference only to this receiver's norm input."""
    block = model.layers[t[0]]
    norm = block.input_layernorm if t[1] == "h" else block.post_attention_layernorm

    def add(_, args):
        v = args[0].clone()
        v[0] = (v[0].float() + write).to(v)
        return (v, *args[1:])

    with ExitStack() as stack:
        stack.callback(norm.register_forward_pre_hook(add).remove)
        _, _, rec = m.forward(model, s, x, [[], []], [t[:2]])
    v = rec[t[:2]][:, :, t[2]].float()
    return v[0] - v[1]


def measure(model, s, x, a, b, answers, j, cases, write):
    for start in range(0, len(cases), 8):
        batch = cases[start : start + 8]
        jobs = [
            [
                (t, list(range(len(v))) if v.ndim == 2 else [-1], v)
                for t, v in edits.items()
            ]
            for _, edits, _ in batch
        ] + [[]]
        _, raw, _ = m.forward(model, s, x, jobs, generate=True)
        results = []
        r.evaluate(model, s, x, answers, batch, j, results.append)
        for i, row in enumerate(results):
            write(
                dict(
                    **row,
                    raw=raw[i],
                    correct=chain_data.hit(raw[i], a),
                    donor_hit=chain_data.hit(raw[i], b),
                    baseline=raw[-1],
                    clean_ok=chain_data.hit(raw[-1], a),
                )
            )


def serial(model, s, x, a, b, j, clean, delta, answers, axes, write):
    cases = []

    def clean_last(t):
        return r.z(clean, t)[-1]

    full = {A: r.z(clean, A) + delta[A]}
    cases.append(("full", full, None))
    for label, targets in [
        ("B", [B]),
        ("H", [H]),
        ("M26", [M26]),
        ("M27", [M27]),
        ("BH", [B, H]),
        ("MLPs", [M26, M27]),
        ("joint", TARGETS),
        ("alternative", [r.chain.L, J, (25, "m", 0), (28, "m", 0)]),
    ]:
        cases.append(
            ("restore_" + label, {**full, **{t: clean_last(t) for t in targets}}, None)
        )
    rng = random.Random(938)
    branches = [("candidate", B, H), ("alternative", r.chain.L, J)]
    for i in range(3):
        branches.append(
            (
                f"random{i}",
                (23, "h", rng.choice([h for h in range(16) if h not in [0, 8]])),
                (24, "h", rng.choice([h for h in range(32) if h not in [23, 30]])),
            )
        )
    traces = {}
    for name, p, q in branches:
        if name.startswith("random"):
            cases.append(
                (name + "_reset", {**full, p: clean_last(p), q: clean_last(q)}, None)
            )
        prev = A
        diff = delta[A]
        for t in (p, q, M26, M27):
            step = direct(model, s, x, t, va.residual_write(model, prev, diff))
            key = f"{name}_{t[0]}"
            traces[key] = {
                "site": t,
                "norm": float(step.norm()),
                "scores": (step[-1] @ axes[t[:2]][t[2]]).tolist(),
            }
            cases.append(("direct_" + key, {t: clean_last(t) + step[-1]}, None))
            if t == p:
                diff = torch.zeros_like(step)
                diff[-1] = step[-1]
                prev = t
            elif t == q:
                diff, prev = step, t
    # Compare serial transfer with all indirect paths allowed between successive sites.
    carry = full
    for t in (B, H):
        jobs = [
            [
                (u, [-1] if v.ndim == 1 else list(range(len(v))), v)
                for u, v in carry.items()
            ],
            [],
        ]
        _, _, data = m.forward(model, s, x, jobs, [t[:2]])
        y = m.last(data, t)
        carry = {t: clean_last(t) + y[0] - y[1]}
        cases.append((f"serial_{t[0]}", carry, None))
    _, _, data = m.forward(
        model, s, x, [m.replace(H, carry[H]), []], [M26[:2], M27[:2]]
    )
    for t in (M26, M27):
        y = m.last(data, t)
        cases.append((f"serial_{t[0]}", {t: clean_last(t) + y[0] - y[1]}, None))
    measure(
        model,
        s,
        x,
        a,
        b,
        answers,
        j,
        cases,
        lambda row: write(dict(**row, edges=traces if row["mode"] == "full" else {})),
    )


def candidate_senders(scores):
    # No named sender or depth window. Require one later nonterminal layer.
    out = []
    for metric in ("pooled", "attribution"):
        for i in scores[metric].argsort(descending=True).tolist():
            l, h = r.HEADS[i]
            if l < 30 and (l, "h", h) not in out:
                out.append((l, "h", h))
                break
    return out


def scan(model, s, x, clean, delta, axes, senders):
    jobs = [
        [(t, list(range(x.size(1))), r.z(clean, t) + delta[t])] for t in senders
    ] + [[]]
    _, _, data = m.forward(model, s, x, jobs, r.KEYS)
    scores = response(data, axes)
    return scores[:-1] - scores[-1]


def receivers(senders, dev):
    mean = torch.stack(dev).mean(0)
    out = {}
    for i, src in enumerate(senders):
        pool = [k for k, t in enumerate(r.SITES) if src[0] < t[0] < 31 and t[1] == "h"]
        pos = max(pool, key=lambda k: float(mean[i, k, 0]))
        neg = min(pool, key=lambda k: float(mean[i, k, 0]))
        ctrl = next(
            t
            for t in r.SITES
            if t[:2] == r.SITES[pos][:2] and t not in [r.SITES[pos], r.SITES[neg]]
        )
        out[src] = [r.SITES[pos], r.SITES[neg], ctrl]
    return out


def discover(model, s, x, a, b, j, clean, delta, axes, answers, selection, write):
    for src, targets in selection.items():
        v = r.z(clean, src)
        cases = []
        for alpha in SCHEDULE:
            edit = {src: v + alpha * delta[src]}
            cases.append((str(alpha), edit, None))
            for label, t in zip(("positive", "negative", "control"), targets):
                cases.append((f"{alpha}_{label}", {**edit, t: r.z(clean, t)[-1]}, None))
        for g, ids in a["groups"].items():
            val = v.clone()
            val[ids] += delta[src][ids]
            cases.append((g, {src: val}, None))
        jobs = [
            [(src, list(range(len(v))), e[src])] for _, e, _ in cases if len(e) == 1
        ] + [[]]
        _, _, data = m.forward(model, s, x, jobs, {t[:2] for t in targets})
        scores = torch.stack(
            [data[t[:2]][:, :, t[2]].float() @ axes[t[:2]][t[2]] for t in targets], 2
        )
        effects = {
            name: d.tolist()
            for name, d in zip(
                [n for n, e, _ in cases if len(e) == 1], scores[:-1] - scores[-1]
            )
        }
        measure(
            model,
            s,
            x,
            a,
            b,
            answers,
            dict(**j, sender=src, targets=targets),
            cases,
            lambda row, effects=effects: write(
                dict(**row, by_token=effects.get(row["mode"]))
            ),
        )
