"""One-load query replication, QK-J ranking and six-receiver factorial study."""

import logging
import math
from contextlib import ExitStack

import torch

from . import locker_study as prev
from . import query_data as d
from . import query_grad as g
from .crossed_patch import project
from .locker_qk import T
from .query_grad import CONTROLS, DOWN
from .routes import chain_data, m

log = logging.getLogger(__name__)
READ = [T, *DOWN]


def inputs(rows, j, words):
    a, b = rows[j["source"]], rows[j["donor"]]
    if len(a["ids"]) != len(b["ids"]) or a["pos"] != b["pos"]:
        raise ValueError("Unaligned token positions")
    idx = [words.index(v[k]) for k in d.FIELDS for v in (a, b)]
    return a, b, torch.cat([m.sequence(a), m.sequence(b)]), idx


def get_pair(model, s, ids, a, up):
    keys = {t[:2] for t in [*READ, *CONTROLS, *up]}
    with g.tap(model, a["pos"]) as data:
        rec = {}

        def save(key):
            def hook(_, args):
                val = args[0]
                rec[key] = val.reshape(
                    2, ids.size(1), 16 if key[0] % 4 == 3 else 32, -1
                )

            return hook

        with ExitStack() as stack:
            for k in keys:
                stack.callback(
                    g.mixer(model.layers[k[0]])[0]
                    .register_forward_pre_hook(save(k))
                    .remove
                )
            s.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                logits_to_keep=1,
            )
        q = data["q"][:, :, 11].clone()
    return {t: rec[t[:2]][:, :, t[2]] for t in [*READ, *CONTROLS, *up]}, q


def evaluate(model, s, x, a, b, j, bank, idx, cases, write):
    """Case = mode, list of head edits, optional pre-RoPE query replacement."""
    summaries = {}
    pos = a["pos"]
    target = b["answer"] if b["answer"] != a["answer"] else a["foil"]
    for start in range(0, len(cases), 12):
        batch = cases[start : start + 12]
        jobs = [v for _, v, _ in batch] + [[] for _ in range(14 - len(batch))]
        queries = [q for _, _, q in batch]
        with g.tap(model, pos, queries) as dat:
            logits, raw, rec = m.forward(
                model, s, x, jobs, {t[:2] for t in READ}, generate=True
            )
            qk = g.scores(model, dat, a)
            q = dat["q"][:, pos, 11].float()
        margin = prev.color_score(s.tok, logits, target) - prev.color_score(
            s.tok, logits, a["answer"]
        )
        out = []
        for t in READ:
            z = rec[t[:2]][:, :, t[2]].float()
            z = torch.stack([z[:, pos], z[:, a["chat"]].mean(1), z[:, -1]], 1)
            out.append(z @ g.axes(bank, idx, t).T)
        semantic = torch.stack(out, 1)
        for i, (label, _, _) in enumerate(batch):
            row = dict(
                **j,
                mode=label,
                raw=raw[i],
                clean=raw[-1],
                clean_ok=chain_data.hit(raw[-1], a),
                correct=chain_data.hit(raw[i], a),
                donor_hit=chain_data.hit(raw[i], b),
                target=target,
                margin=float(margin[i]),
                base=float(margin[-1]),
                shift=float(margin[i] - margin[-1]),
                sham=float(margin[-2] - margin[-1]),
                qk=qk[i].tolist(),
                base_qk=qk[-1].tolist(),
                q_change=float((q[i] - q[-1]).norm()),
                semantic=(semantic[i] - semantic[-1]).tolist(),
            )
            summaries[label] = row
            write(row)
    return summaries


def restore(sites, z, mask):
    return [
        (t, list(range(len(z[t][0]))), z[t][0])
        for i, t in enumerate(sites)
        if mask & (1 << i)
    ]


def replicate(a, z, q):
    p = a["pos"]

    def patch(pos):
        return [(T, pos, z[T][1, pos])]

    return [
        ("query", [], q[1, p]),
        ("query_sham", [], q[0, p]),
        ("output", patch([p]), None),
        ("chat", patch(a["chat"]), None),
        ("omit", patch([i for i in a["chat"] if i != p]), None),
        ("full", patch(list(range(len(a["ids"])))), None),
        ("six", restore(DOWN, z, 63), q[1, p]),
        ("six_control", restore(CONTROLS, z, 63), q[1, p]),
        ("six_sham", restore(DOWN, z, 63), None),
    ]


def concept_cases(a, z, q, bank, idx):
    pos = a["pos"]
    src, dst = z[T][:, pos].float()
    v = dst - src
    axes = g.axes(bank, idx, T)
    cases = []
    for i, k in enumerate(d.FIELDS):
        part = project(v[None], axes[2 * i : 2 * i + 2])[0]
        cases.extend(
            [
                (k, [(T, [pos], (src + part)[None])], None),
                (k + "_remove", [(T, [pos], (dst - part)[None])], None),
            ]
        )
    cases.extend(
        [
            ("joint", [(T, [pos], src[None] + project(v[None], axes))], None),
            ("query", [], q[1, pos]),
        ]
    )
    return cases


def game(rows):
    n = 6
    # Value is attenuation of donor margin relative to the empty restoration.
    values = [rows[str(0)]["shift"] - rows[str(i)]["shift"] for i in range(64)]
    shapley = []
    interactions = {}
    for i in range(n):
        shapley.append(
            sum(
                (values[k | (1 << i)] - values[k])
                / (n * math.comb(n - 1, k.bit_count()))
                for k in range(64)
                if not k & (1 << i)
            )
        )
        for j in range(i + 1, n):
            a, b = 1 << i, 1 << j
            interactions[f"{i}_{j}"] = sum(
                (values[k | a | b] - values[k | a] - values[k | b] + values[k])
                / ((n - 1) * math.comb(n - 2, k.bit_count()))
                for k in range(64)
                if not k & (a | b)
            )
    if not math.isclose(sum(shapley), values[-1], abs_tol=1e-5):
        raise ValueError("Shapley efficiency check failed")
    valid = [
        i for i in range(64) if rows[str(i)]["correct"] and rows[str(i)]["clean_ok"]
    ]
    minimal = [i for i in valid if not any(j != i and (j & i) == j for j in valid)]
    return {
        "shapley": shapley,
        "interactions": interactions,
        "minimal": minimal,
        "switched": rows["0"]["donor_hit"] and rows["0"]["clean_ok"],
    }


def upstream(a, z, q, top, controls, bank, idx):
    p = a["pos"]
    positions = list(range(len(a["ids"])))

    def edit(t):
        return (t, positions, z[t][1])

    edits = [edit(t) for t in top]
    cases = [
        ("joint", edits, None),
        ("joint_block_q", edits, q[0, p]),
        ("joint_block_z", edits + [(T, [p], z[T][0, [p]])], None),
        ("joint_six", edits + restore(DOWN, z, 63), None),
        ("joint_ctrl6", edits + restore(CONTROLS, z, 63), None),
        ("controls", [edit(t) for t in controls], None),
    ]
    for i, t in enumerate(top):
        base, donor = z[t].float()
        cases.extend(
            [
                (f"head{i}", [edit(t)], None),
                (f"block{i}", [edit(t)], q[0, p]),
                (f"control{i}", [edit(controls[i])], None),
            ]
        )
        for h, key in enumerate(d.FIELDS[:3]):
            axes = g.axes(bank, idx, t)[2 * h : 2 * h + 2]
            v = project(donor - base, axes)
            cases.append((f"{key}{i}", [(t, positions, base + v)], None))
    return cases


def chain_cases(model, s, x, a, z, top):
    # Isolate the query elicited by upstream edits. Reinject it in a clean run.
    positions = list(range(x.size(1)))
    edits = [(t, positions, z[t][1]) for t in top]
    pos = a["pos"]
    with g.tap(model, pos) as data:
        m.forward(model, s, x, [edits, []])
        q = data["q"][0, pos, 11].clone()
    return [
        ("query_replay", [], q),
        ("replay_six", restore(DOWN, z, 63), q),
        ("replay_controls", restore(CONTROLS, z, 63), q),
    ]


def screen(model, s, rows, plan, words, bank, root, write):
    stats = []
    for i, j in enumerate(plan["dev"]):
        a, _, ids, idx = inputs(rows, j, words)
        values = g.jacobian(model, s, ids, a, bank, idx)
        stats.append(values)
        if i % 8 == 0:
            log.info("QK gradients %d/%d", i + 1, len(plan["dev"]))
    if not stats:
        return [], []
    top, controls, votes = g.selection(stats)
    m.atomic_json(
        root / "selection.json",
        {"top": top, "controls": controls, "votes": votes.tolist()},
    )
    for j, v in zip(plan["dev"], stats):
        write(dict(**j, cosine_at_peak=peak(v)))
    torch.save(stats, root / "dev_gradients.pt")
    return top, controls


def peak(v):
    q = v[1]
    pos = q[:, :, 0].abs().argmax(0)
    return q[pos, torch.arange(len(g.UP)), 2:].tolist()


def run(model, s, prompts, widths, args, root, status):
    status("behavior")
    rows, eligible = chain_data.prepare(s, root, d.panel())
    locations = [d.annotate(s, v) for v in rows]
    plan = d.schedule(rows, eligible)
    words = sorted({a[k] for a in rows for k in d.FIELDS})
    m.atomic_json(
        root / "plan.json",
        dict(
            **plan,
            words=words,
            fields=d.FIELDS,
            up=g.UP,
            sites=READ,
            controls=CONTROLS,
            locations=locations,
        ),
    )
    if not plan["test"]:
        raise ValueError("All behavioral gates failed")
    status("omega")
    bank = prev.transfer_map.fit(model, s, prompts, widths, words)
    with torch.no_grad(), ExitStack() as stack:
        logs = {
            k: stack.enter_context(m.journal(root, k))
            for k in (
                "dev",
                "replication",
                "concepts",
                "game",
                "summary",
                "upstream",
                "chain",
            )
        }
        status("screen")
        top, controls = screen(model, s, rows, plan, words, bank, root, logs["dev"])
        total = len(plan["test"])
        log.info(
            "Selected %s with controls %s, testing %d directions", top, controls, total
        )
        for i, j in enumerate(plan["test"]):
            if i % 5 == 0:
                status("testing", done=i, total=total)
            a, b, ids, idx = inputs(rows, j, words)
            z, q = get_pair(model, s, ids, a, top + controls)

            def test(name, cases, *, meta=j, x=ids[:1], a=a, b=b, idx=idx):
                return evaluate(model, s, x, a, b, meta, bank, idx, cases, logs[name])

            test("replication", replicate(a, z, q))
            if a["world"] < 37201 + 48 and a["rel"] != "shuffle":
                test("concepts", concept_cases(a, z, q, bank, idx))
            if j["deep"]:
                for name, sites in [("rank", DOWN), ("control", CONTROLS)]:
                    cases = [
                        (str(mask), restore(sites, z, mask), q[1, a["pos"]])
                        for mask in range(64)
                    ]
                    result = test("game", cases, meta=dict(**j, group=name))
                    logs["summary"](dict(**j, group=name, **game(result)))
                if top:
                    gradients = g.jacobian(model, s, ids, a, bank, idx)
                    torch.save(gradients, root / f"grad_{j['source']}.pt")
                    test("upstream", upstream(a, z, q, top, controls, bank, idx))
                    test("chain", chain_cases(model, s, ids[:1], a, z, top))
            log.info(
                "Test %d/%d %s pair=%d source=%d deep=%s",
                i + 1,
                total,
                j["rel"],
                j["pair"],
                j["source"],
                j["deep"],
            )
    log.info("Peak allocated %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
