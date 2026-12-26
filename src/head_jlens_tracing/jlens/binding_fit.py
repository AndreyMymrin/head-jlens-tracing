"""Pooled concept VJPs for the residual stream, writer heads and L23."""

import logging

import torch
import torch.nn.functional as F

from .binding_data import ITEMS
from .identification_lens import lexicon, project
from .universal import capture, mixer


def fit(model, s, prompts, corpus, batch, root):
    narrow = list(
        dict.fromkeys(
            ITEMS
            + [w[0].upper() for w in ITEMS]
            + list("LMNQXZ")
            + ["red", "green", "blue", "black", "yellow", "white"]
        )
    )
    words = list(dict.fromkeys(narrow + lexicon(s.tok, corpus)[0]))[:1024]
    tokens = [s.tok.encode(" " + w, add_special_tokens=False) for w in words]

    def rows(w):
        return torch.stack([w.detach()[i].float().mean(0) for i in tokens])

    out = rows(s.model.lm_head.weight)
    inp = rows(s.model.get_input_embeddings().weight)
    u = out * (1 + s.model.model.norm.weight.detach().float())
    keys = [(k, i) for i in range(23) for k in ("A", "B")] + [("A", 23)]
    acc = {
        k: u.new_zeros(len(narrow) if k != keys[-1] else len(words), u.size(1))
        for k in keys
    }
    for j, x in enumerate(prompts):
        if x.size(1) < 49:
            raise ValueError("Too few tokens")
        data = capture(model, x[:, :49].expand(batch, -1))
        target = data["B", 31][:, 16:48].float()
        for i in range(0, len(words), batch):
            chosen = keys if i < len(narrow) else keys[-1:]
            seed = torch.zeros_like(target)
            part = u[i : i + batch]
            seed[: len(part)] = part[:, None]
            grads = torch.autograd.grad(
                target,
                [data[k] for k in chosen],
                seed,
                retain_graph=i + batch < len(words),
            )
            for k, g in zip(chosen, grads):
                dst = acc[k][i : i + batch]
                dst += g[: len(dst), 16:48].float().mean(1) / len(prompts)
        del data, target, grads
        logging.getLogger(__name__).info("Pooled VJP %d/%d", j + 1, len(prompts))
    if not all(torch.isfinite(t).all() for t in acc.values()):
        raise ValueError("Invalid pooled maps")
    weight = mixer(model.layers[23])[0].weight.detach().float()
    head = F.normalize(project(acc["A", 23], weight), dim=-1)
    direct = F.normalize(project(u, weight), dim=-1)
    maps = {k: F.normalize(v, dim=-1) for k, v in acc.items()}
    import json

    geometry = {}
    for w in ITEMS:
        i, j = words.index(w), words.index(w[0].upper())
        geometry[w] = {
            k: F.cosine_similarity(v[i], v[j], dim=-1).tolist()
            for k, v in {
                "embedding": inp,
                "unembedding": out,
                "residual": maps["B", 22],
                "head": head,
                "direct": direct,
            }.items()
        }
    (root / "geometry.json").write_text(json.dumps(geometry, allow_nan=False))
    return words, maps, head, direct
