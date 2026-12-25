"""Single checkpoint, five linked tests of semantic receiver discovery."""

import logging
import time
from contextlib import ExitStack

import torch

from . import crossed_patch as cp
from . import query_grad as g
from . import query_study as q
from . import trace_data as data
from . import trace_edits as edits
from . import trace_scan as scan
from .routes import chain_data, m

log = logging.getLogger(__name__)
KEYS = [k for k in g.r.KEYS if k[0] >= 15]
LOGS = (
    "development",
    "transfer",
    "benchmark",
    "subspace",
    "remap",
    "upstream",
    "circuit",
)


def capture_pair(model, s, ids, a):
    # The batch consists of two different prompts, unlike the intervention minibatches.
    rec = {}
    with ExitStack() as stack, g.tap(model, a.get("pos", 0)) as tapped:

        def bind(key):
            l, k = key
            n = 1 if k == "m" else (16 if l % 4 == 3 else 32)

            def save(y):
                rec[key] = y.reshape(2, ids.size(1), n, -1).clone()

            if k == "h":
                h = g.mixer(model.layers[l])[0].register_forward_pre_hook(
                    lambda _, args: save(args[0])
                )
            else:
                h = model.layers[l].mlp.register_forward_hook(
                    lambda _, args, y: save(y)
                )
            stack.callback(h.remove)

        for k in KEYS:
            bind(k)
        s.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=1,
        )
        qu = tapped["q"][:, a.get("pos", 0), 11].clone()
    return rec, qu


def setup(model, s, rows, j, words, bank):
    a, b, ids, idx = q.inputs(rows, j, words)
    natural, qu = capture_pair(model, s, ids, a)
    axes = scan.contrasts(bank, idx)
    return a, b, ids[:1], natural, qu, axes


def collect(model, s, x, a, natural, qu, dev=False):
    joint = scan.edits(data.UP, natural, 1)
    with ExitStack() as st, g.tap(model, a["pos"], [qu[1], qu[0], None, None]) as tap:
        pat = st.enter_context(scan.patterns(model)) if dev else {}
        _, _, rec = cp.forward(model, s, x, [[], joint, [], joint], KEYS)
        induced = tap["q"][3, a["pos"], 11].clone()
    return rec, induced, pat


def screen(model, s, rows, plan, words, bank, root, write, status):
    feats = []
    bypass = []
    patch = []
    twins = {(j["world"], j["side"], j["rel"]): j for j in plan["dev"]}
    jobs = [j for j in plan["dev"] if j["rel"] == "D"]
    for i, j in enumerate(jobs):
        start = time.monotonic()
        a, b, x, natural, qu, axes = setup(model, s, rows, j, words, bank)
        rec, _, pat = collect(model, s, x, a, natural, qu, True)
        grad = scan.gradients(model, s, x, a, b, qu[1])
        feats.append(scan.features(model, s, rec, axes, grad, pat, a, b))
        bp = scan.maps_for_bypass(rec, axes)
        bypass.append(bp[:, 0, 2, 1].abs())
        feature_time = time.monotonic() - start
        ids = [
            twins.get((j["world"], j["side"], k)) for k in ("lookup", "explicit", "D")
        ]
        direct = []
        if all(ids):
            for meta in ids:
                v, w = rows[meta["source"]], rows[meta["donor"]]
                inp = torch.cat([cp.sequence(v), cp.sequence(w)])
                pair, _ = capture_pair(model, s, inp, v)
                direct.append(scan.single(model, s, inp[:1], v, w, pair, 1))
            patch.append(torch.stack(direct))
        write(
            dict(
                **j,
                feature_seconds=feature_time,
                total_seconds=time.monotonic() - start,
                features=feats[-1].tolist(),
                bypass=bypass[-1].tolist(),
                patch=patch[-1].tolist() if direct else None,
            )
        )
        status("development", done=i + 1, total=len(jobs))
        log.info("Dev %d/%d BRS pairs %d", i + 1, len(jobs), len(patch))
    result = scan.freeze(feats, patch, bypass)
    m.atomic_json(root / "selection.json", result)
    return result


def evaluate(model, s, x, a, b, j, axes, cases, write):
    cases = list(cases)
    if not cases:
        return
    size = min(12, len(cases))
    for start in range(0, len(cases), size):
        batch = cases[start : start + size]
        jobs = [e for _, e, _ in batch] + [[] for _ in range(size + 2 - len(batch))]
        with g.tap(model, a["pos"], [v for _, _, v in batch]) as dat:
            logits, raw, rec = cp.forward(
                model, s, x, jobs, {t[:2] for t in q.READ}, generate=True
            )
            qk = g.scores(model, dat, a)
            # Recompute QK with original keys to separate query from key changes.
            fixed = g.scores(model, {**dat, "k": dat["k"][-1:].expand_as(dat["k"])}, a)
        margin = scan.margin(s, logits, a, b)
        out = []
        for t in q.READ:
            z = rec[t[:2]][:, :, t[2]].float()
            dz = z[:, [a["pos"], -1]] - z[-1, [a["pos"], -1]]
            out.append(dz @ axes[t[:2]][0, :, t[2]].T)
        sem = torch.stack(out, 1)
        for i, (mode, _, _) in enumerate(batch):
            write(
                dict(
                    **j,
                    mode=mode,
                    raw=raw[i],
                    clean=raw[-1],
                    clean_ok=chain_data.hit(raw[-1], a),
                    correct=chain_data.hit(raw[i], a),
                    donor_hit=chain_data.hit(raw[i], b),
                    base=float(margin[-1]),
                    shift=float(margin[i] - margin[-1]),
                    sham=float(margin[-2] - margin[-1]),
                    qk=qk[i].tolist(),
                    qk_shift=float(qk[i, 0] - qk[-1, 0]),
                    fixed_shift=float(fixed[i, 0] - fixed[-1, 0]),
                    semantic=sem[i].tolist(),
                )
            )


def run(model, s, prompts, widths, args, root, status):
    status("behavior")
    rows, _ = chain_data.prepare(s, root, data.panel())
    plan = data.schedule(rows)
    for r in rows:
        if r["rel"] in data.KINDS:
            data.annotate(s, r)
    words = sorted({r[k] for r in rows for k in data.FIELDS})
    m.atomic_json(
        root / "plan.json",
        dict(
            **plan,
            words=words,
            sites=scan.SITES,
            intervention_triple=edits.TRIPLE,
            matched_triple=edits.MATCH,
            up=data.UP,
            bypass=scan.BYPASS,
            read=q.READ,
            fields=data.FIELDS,
            metrics=scan.METRICS,
            locations=[
                {
                    "pos": r.get("pos"),
                    "groups": r.get("groups"),
                    "facts": r.get("facts"),
                }
                for r in rows
            ],
        ),
    )
    if not plan["test"]:
        raise ValueError("No task passed")
    status("lens")
    bank = q.prev.transfer_map.fit(model, s, prompts, widths, words)
    with torch.no_grad(), ExitStack() as st:
        logs = {k: st.enter_context(m.journal(root, k)) for k in LOGS}
        selection = screen(
            model, s, rows, plan, words, bank, root, logs["development"], status
        )
        if any(j["rel"] == "D" for j in plan["test"]) and not selection["ranks"]:
            raise ValueError("No qualified D development worlds")
        twins = {(v["rel"], v["world"], v["side"]): v for v in plan["test"]}
        total = len(plan["test"])
        maps = {}
        for i, j in enumerate(plan["test"]):
            a, b, x, natural, qu, axes = setup(model, s, rows, j, words, bank)
            rec, induced, _ = collect(model, s, x, a, natural, qu)

            def test(key, cases, other=(a, b, x, axes, j)):
                v, w, y, ax, meta = other
                evaluate(model, s, y, v, w, meta, ax, cases, logs[key])

            test("transfer", [("query", [], qu[1]), ("sham", [], qu[0])])
            baseline = scan.map_response(natural, natural, axes, 1, 0, scan.KEYS)
            response = scan.map_response(rec, rec, axes, 0, 2, scan.KEYS)
            # Retain every signed peak, position and final contrast in compact arrays.
            maps[j["source"]] = torch.stack([baseline, response]).half().cpu()
            if j["deep"] and j["rel"] != "R":
                cases = edits.upstream(a, natural, axes)
                if j["rel"] != "D":
                    cases = [c for c in cases if c[0].endswith(("_all", "_control"))]
                test("upstream", cases)
            if j["deep"] and j["rel"] in ("C", "D"):
                start = time.monotonic()
                effect, semantic = scan.single(
                    model, s, x, a, b, rec, 2, qu[1], axes[30, "h"][0, 2, 21]
                )
                bp = scan.maps_for_bypass(rec, axes)
                logs["benchmark"](
                    dict(
                        **j,
                        attenuation=(-effect).tolist(),
                        object_attenuation=semantic.tolist(),
                        bypass=bp[:, 0, 2, :].tolist(),
                        seconds=time.monotonic() - start,
                    )
                )
            if j["deep"] and j["rel"] == "D":
                test("subspace", edits.subspaces(j, rec, natural, axes, qu[1]))
                test(
                    "circuit",
                    edits.circuit(natural, rec, qu[1], qu[0], induced, selection),
                )
                twin = twins.get(("R", j["world"], j["side"]))
                if twin:
                    v, w, y, n2, q2, ax2 = setup(model, s, rows, twin, words, bank)
                    r2, _, _ = collect(model, s, y, v, n2, q2)
                    test("remap", edits.remap(rec, r2, axes), (v, w, y, ax2, twin))
            if (i + 1) % 8 == 0 or i + 1 == total:
                status("testing", done=i + 1, total=total, rel=j["rel"])
            log.info(
                "Test %d/%d %s source=%s deep=%s",
                i + 1,
                total,
                j["rel"],
                j["source"],
                j["deep"],
            )
            if len(maps) >= 64 or i + 1 == total:
                if not torch.stack(list(maps.values())).isfinite().all():
                    raise ValueError("Invalid maps")
                torch.save(maps, root / f"maps_{i + 1}.pt")
                maps = {}
    log.info("Peak allocation %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
