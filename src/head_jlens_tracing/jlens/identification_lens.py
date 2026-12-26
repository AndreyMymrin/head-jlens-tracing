"""Restricted L23 VJP. Reuse a single graph per fitting text."""

import json
import logging
import re
from collections import Counter

import torch
import torch.nn.functional as F

from .identification_data import TASK
from .omega import VOCAB, probes
from .universal import capture

HEADS = [0, 9, 6]
METHODS = ["pooled", "same", "future", "direct", "residual"]


def lexicon(tok, corpus):
    original = [x["label"] for x in json.loads(VOCAB.read_bytes())["rows"]]
    union = list(dict.fromkeys(TASK + original))
    words = union.copy()
    counts = Counter(re.findall(r"\b[a-z]{3,12}\b", " ".join(corpus[:1000]).lower()))
    for w, _ in counts.most_common():
        if w not in words and len(tok.encode(" " + w, add_special_tokens=False)) == 1:
            words.append(w)
        if len(words) == 1024:
            break
    if len(words) != 1024:
        raise ValueError("Insufficient distractors")
    return words, {
        k: [words.index(w) for w in v]
        for k, v in {
            "task": TASK,
            "original256": original,
            "union": union,
            "expanded": words,
        }.items()
    }


def project(maps, weight):
    return (maps @ weight).reshape(*maps.shape[:-1], 16, -1)[..., HEADS, :]


def fit(model, s, prompts, words, batch):
    w = s.model.lm_head.weight.detach()
    u = torch.stack(
        [
            w[s.tok.encode(" " + word, add_special_tokens=False)].float().mean(0)
            for word in words
        ]
    ) * (1 + s.model.model.norm.weight.detach().float())
    acc = u.new_zeros(2, *u.shape)
    for i, x in enumerate(prompts):
        if x.size(1) < 49:
            raise ValueError("Short fitting text")
        signs = probes(32, 1612 + i, torch.float32)["orthogonal"][:16].to(u)
        data = capture(model, x[:, :49].expand(batch, -1))
        target = data["B", 31][:, 16:48].float()
        source = data["A", 23]
        for j, v in enumerate(torch.cat([u.new_ones(1, 32), signs])):
            for k in range(0, len(words), batch):
                cut = u[k : k + batch]
                seed = torch.zeros_like(target)
                seed[: len(cut)] = v[:, None] * cut[:, None]
                (grad,) = torch.autograd.grad(
                    target, source, seed, retain_graph=j < 16 or k + batch < len(words)
                )
                acc[int(j > 0), k : k + batch] += (
                    grad[: len(cut), 16:48].float() * v[:, None]
                ).mean(1)
            logging.getLogger(__name__).info(
                "L23 VJP text %d/4 probe %d/17", i + 1, j + 1
            )
        del source, target, data
    acc[0] /= len(prompts)
    acc[1] /= 16 * len(prompts)
    weight = model.layers[23].self_attn.o_proj.weight.detach().float()
    maps = torch.stack([acc[0], acc[1], acc[0] - acc[1], u])
    if not maps.isfinite().all():
        raise ValueError("Invalid VJP")
    return F.normalize(project(maps, weight), dim=-1), F.normalize(acc[0], dim=-1)


@torch.no_grad()
def observe(model, a, b, bank, res):
    # Run separately so a tokenization length change cannot shift the readout.
    def get(r):
        data = capture(model, torch.tensor([r["ids"]], device=bank.device))
        return data["z", 23][0, -1].float().reshape(16, -1)[HEADS], data["A", 23][
            0, -1
        ].float()

    x, y = get(a)
    z, r = get(b)
    vals = torch.einsum("hd,mchd->mhc", z - x, bank)
    return torch.cat([vals, ((r - y) @ res.T).expand(1, 3, -1)]).cpu()


def rank(score, ids, target):
    values = score[ids]
    prediction = ids[int(values.argmax())]
    if target not in ids:
        return prediction, None
    # Conservative tie handling
    return prediction, int((values >= score[target]).sum())


def evaluate(records, words, panels, write):
    dev = torch.stack([v for a, v in records if a["split"] == "dev"])
    sd = dev.std(0).clamp_min(1e-6)
    contrasts = lambda a, v: torch.stack(
        [v[..., words.index(y)] - v[..., words.index(x)] for x, y in a["refs"]], -1
    )
    scale = (
        torch.stack([contrasts(a, v) for a, v in records if a["split"] == "dev"])
        .std(0)
        .clamp_min(1e-6)
    )
    for a, v in records:
        if a["split"] != "test":
            continue
        j = "GFE".index(a["label"])
        old, new = [words.index(w) for w in a["refs"][j]]
        c = contrasts(a, v)
        for normalized in (False, True):
            scores = (v / sd if normalized else v).mean(1)
            roles = (c / scale if normalized else c).mean(1)
            for m, method in enumerate(METHODS):
                meta = {
                    "world": a["world"],
                    "style": a["style"],
                    "label": a["label"],
                    "control": a["control"],
                    "method": method,
                    "normalized": normalized,
                    "pair": a["pair"],
                }
                write["structure"](
                    dict(
                        **meta,
                        response=roles[m].tolist(),
                        pred="GFE"[int(roles[m].argmax())],
                        per_head=c[m].tolist(),
                        changed=a["changed"],
                    )
                )
                if a["control"]:
                    continue
                for panel, ids in panels.items():
                    pos, r1 = rank(scores[m], ids, new)
                    neg, r0 = rank(-scores[m], ids, old)
                    write["identity"](
                        dict(
                            **meta,
                            panel=panel,
                            old=words[old],
                            new=words[new],
                            low=words[neg],
                            high=words[pos],
                            old_rank=r0,
                            new_rank=r1,
                        )
                    )
    return sd, scale
