"""Frozen L20H4 -> L23H8 -> L26 MLP serial intervention study."""
import json
import logging

import torch
import torch.nn.functional as F

from .crossed import journal
from .crossed_data import correct, gate, prompts, select, tokenize
from .crossed_patch import axes_for, endpoints, forward, labels, margin, plans, project, sequence
from .fit_9b import atomic_json, digest

A, B, C = (20, "h", 4), (23, "h", 8), (26, "m", 0)
CONTROL = (23, "h", 0)
KEYS = {t[:2] for t in (A, B, C)}
SERIAL = ("block_B", "block_country", "block_answer", "block_noise", "block_control",
          "block_C", "block_country_C", "block_B_C", "block_C_answer")
REPLAY = ("add_country", "add_answer", "add_noise", "replay_remainder",
          "inject_country", "inject_noise", "inject_country_C", "add_country_C")


def fresh_rows():
    rows = []
    for r in prompts():
        if r["explicit"] or r["split"] != "test":
            continue
        city, rel = r["city"], r["rel"]
        entity = f"the country where {city} is located"
        question = (f"Name the {rel} of {entity}." if r["order"] == "relation_first"
                    else f"Think of {entity}. Name its {rel}.")
        rows.append(dict(r, question=question+" Give only the name.", id=len(rows)))
    return rows


def panel(rows, stats):
    # Prefer the same city pair across relations. Keep other eligible countries too.
    jobs = select(rows, stats)
    lookup = {(r["city"], r["order"], r["rel"]): r for r in rows if r["ok"]}
    used = set()
    def priority(j):
        a,b = rows[j["source"]],rows[j["donor"]]
        return not (j["tag"] == "changed" and all(
            (a["city"],a["order"],r) in lookup and (b["city"],a["order"],r) in lookup
            and a["answers"][r] != b["answers"][r] for r in ("capital","currency","continent")))
    for j in sorted(jobs, key=priority):
        key = (j["country"], j["order"], j["tag"], j["rel"])
        if key in used or j["tag"] not in ("changed", "same", "within", "cross"):
            continue
        a, b = rows[j["source"]], rows[j["donor"]]
        if j["tag"] == "changed":
            for rel in ("capital", "currency", "continent"):
                src = lookup.get((a["city"], a["order"], rel))
                dst = lookup.get((b["city"], b["order"], rel))
                if not src or not dst or src["answer"] == dst["answer"]:
                    break
                if not stats["test", rel, a["order"], False]["changed"]["eligible"]:
                    break
            else:
                matched = (a["city"], b["city"], a["order"])
                if matched not in used and all((a["country"], a["order"], "changed", r)
                                               not in used for r in a["answers"]):
                    used.add(matched)
                    for rel in ("capital", "currency", "continent"):
                        used.add((a["country"], a["order"], "changed", rel))
                        yield dict(j, source=lookup[a["city"], a["order"], rel]["id"],
                                   donor=lookup[b["city"], b["order"], rel]["id"],
                                   rel=rel, target=b["answers"][rel], paired=True)
                    continue
        used.add(key)
        yield dict(j, paired=False)


def last(record, site):
    return record[site[:2]][:, -1, site[2]].float()


def variants(clean, sent, axes, c_answer, seed):
    b = last(clean, B)
    diff = last(sent, B)-b
    _, country, answer = axes
    dc, da = project(diff, country), project(diff, answer)
    noise = torch.randn(diff.shape, generator=torch.Generator().manual_seed(seed)).to(b)
    noise = F.normalize(noise, dim=-1)*dc.norm()
    def edit(site, z):
        return [(site, [-1], z)]
    stop = edit(C, last(clean, C))
    c = last(sent, C)
    return {
        "block_B": edit(B, b),
        "block_country": edit(B, b+diff-dc),
        "block_answer": edit(B, b+diff-da),
        "block_noise": edit(B, b+diff-noise),
        "block_control": edit(CONTROL, last(clean, CONTROL)),
        "block_C": stop,
        "block_country_C": edit(B, b+diff-dc)+stop,
        "block_B_C": edit(B, b)+stop,
        "block_C_answer": edit(C, c-project(c-last(clean, C), c_answer)),
        "add_country": edit(B, b+dc),
        "add_answer": edit(B, b+da),
        "add_noise": edit(B, b+noise),
        "replay_remainder": edit(B, b+diff-dc),
        "inject_country": edit(B, b+dc),
        "inject_noise": edit(B, b+noise),
        "inject_country_C": edit(B, b+dc)+stop,
        "add_country_C": edit(B, b+dc)+stop,
    }


def assess(model, s, bank, words, rows, job, modes, batch, write):
    a, d = rows[job["source"]], rows[job["donor"]]
    idx = [words.index(w) for w in labels(a, d, job["target"])]
    axes = {site: axes_for(bank, idx, site) for site in (A, B, C)}
    ids, rival = endpoints(s.tok, a, job["target"], rows)
    x = sequence(a)
    _, _, clean = forward(model, s, x, [[]], KEYS)
    _, _, donor = forward(model, s, sequence(d), [[]], {A[:2]})
    edits, _ = plans(clean[A[:2]][0, :, A[2]], donor[A[:2]][0, :, A[2]],
                     axes[A], a, d, A, ["all"], ["full"])
    sender = edits[0][1]
    _, _, sent = forward(model, s, x, [sender], KEYS)
    options = variants(clean, sent, axes[B], axes[C][2], 2212+a["id"])
    for start in range(0, len(modes), batch):
        names = modes[start:start+batch]
        pack = [([] if k.startswith("inject_") else sender)+options[k] for k in names]
        logits, raw, rec = forward(model, s, x, pack+[[], sender], KEYS, generate=True)
        m = margin(logits, ids)
        probs = logits.log_softmax(-1)
        kl = (probs[-2].exp()*(probs[-2]-probs)).sum(-1)
        read = {}
        for site, key in [(B, "B"), (C, "C")]:
            z = last(rec, site)
            g = F.normalize(axes[site], dim=-1)
            for i, label in [(1, "country"), (2, "answer")]:
                val = (z-z[-2]) @ g[i].T
                read[key+"_"+label] = (val[:, 1]-val[:, 0]).tolist()
                read[key+"_"+label+"_source"] = val[:, 0].tolist()
            read[key+"_norm"] = (z-z[-2]).norm(dim=-1).tolist()
        def outcome(i):
            return dict(raw=raw[i], source_hit=correct(raw[i], a["answer"]),
                        target_hit=correct(raw[i], job["target"]), donor_hit=correct(raw[i], d["answer"]),
                        margin=float(m[i]), kl=float(kl[i]), **{k: v[i] for k,v in read.items()})
        for i, mode in enumerate(names):
            write(dict(**job, mode=mode, rival=rival, first_ids=ids, donor_rel=d["rel"],
                       donor_country=d["country"], source_answer=a["answer"], donor_answer=d["answer"],
                       clean=outcome(-2), sender=outcome(-1), result=outcome(i),
                       removed=float(m[-1]-m[i]), delta=float(m[i]-m[-2])))


def run(model, s, args, root, status):
    base = args.panel_run
    def read(path, name):
        return json.loads((path/(name+".json")).read_bytes())
    if read(base, "status")["status"] != "crossed_complete":
        raise ValueError("Expected complete crossed run")
    old, new = read(base, "protocol"), read(root, "protocol")
    if any(old[k] != new[k] for k in ("revision", "corpus_sha256", "widths")):
        raise ValueError("Mismatched lens checkpoint")
    words = read(base, "words")["words"]
    path = base/"crossed_maps.pt"
    bank = torch.load(path, weights_only=True, map_location="cpu")
    bank = {k: bank[k].cuda() for k in KEYS}
    prior = read(base, "gate")["rows"]
    fixed = [j for j in read(base, "design")["primary"] if j["split"] == "test"]
    if len({j["country"] for j in fixed}) != 40 or len(fixed) != 40:
        raise ValueError("Expected the frozen 40-country panel")
    for j in fixed:
        for i in [j["source"], j["donor"]]:
            r = prior[i]
            if not r["ok"] or tokenize(s.tok, s.style, r.copy())[0].tolist() != r["ids"]:
                raise ValueError("Original prompt no longer valid")
    atomic_json(root/"reference.json", dict(base=str(base), maps_sha256=digest(path),
                words=words, sites=[A,B,C,CONTROL], jobs=fixed, rows=prior, batch=args.edit_batch))
    def stage(name, rows, jobs, modes):
        status(name)
        with journal(root, name) as write:
            for n, job in enumerate(jobs, 1):
                assess(model, s, bank, words, rows, job, modes, args.edit_batch, write)
                logging.info("%s %d/%d", name, n, len(jobs))
        return len(jobs)*len(modes)
    counts = dict(serial=stage("serial", prior, fixed, SERIAL),
                  reinject=stage("reinject", prior, fixed, REPLAY+("block_B", "block_B_C")))
    status("behavior")
    rows = fresh_rows()
    for i, r in enumerate(rows, 1):
        r["raw"] = s.answer(tokenize(s.tok, s.style, r).cuda())
        r["ok"] = correct(r["raw"], r["answer"])
        if i%20 == 0 or i == len(rows):
            logging.info("Behavior %d/%d", i, len(rows))
    stats = gate(rows)
    jobs = list(panel(rows, stats))
    atomic_json(root/"gate.json", dict(rows=rows, jobs=jobs, stats=[dict(key=k, **v) for k,v in stats.items()]))
    if not jobs:
        raise ValueError("All fresh cells failed the gate")
    counts["relations"] = stage("relations", rows, jobs, SERIAL+tuple(k for k in REPLAY if k != "replay_remainder"))
    atomic_json(root/"counts.json", counts)
    logging.info("Peak allocated %.2f GiB", torch.cuda.max_memory_allocated()/2**30)
