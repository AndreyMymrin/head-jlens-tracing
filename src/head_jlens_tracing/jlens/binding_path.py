"""Reconstruct the isolated residual-to-Q/K/V path into three L23 heads."""

import torch
import torch.nn.functional as F

from . import crossed_patch as cp
from . import query_grad as g
from .identification_lens import HEADS
from .universal import capture, mixer


def contrast(words, maps, a, b, source):
    old, new = (
        (a["subjects"][0], b["subjects"][0]) if source else (a["object"], b["object"])
    )

    def axis(v, x, y):
        return F.normalize(v[words.index(y)] - v[words.index(x)], dim=-1)

    return {k: axis(v, old, new) for k, v in maps.items()}, old, new


def projection(delta, axis):
    u = F.normalize(axis, dim=-1)
    return (delta * u).sum(-1, keepdim=True) * u


def record(model, a, b, source):
    if (
        len(a["ids"]) != len(b["ids"])
        or a["pos"] != b["pos"]
        or a["sources"] != b["sources"]
    ):
        raise ValueError("Mismatched positions")
    x = cp.sequence(a)
    y = cp.sequence(b)
    q = None
    if not source:
        with g.tap(model, a["pos"]) as t:
            capture(model, y)
        q = t["q"][0, a["pos"], 11].clone()
        y = x
    buf = {}

    def pre(_, args, kw):
        buf["rope"] = (
            kw["position_embeddings"] if "position_embeddings" in kw else args[1]
        )

    handle = model.layers[23].self_attn.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        with g.tap(model, a["pos"], [None, q]):
            data = capture(model, torch.cat([x, y]), True)
    finally:
        handle.remove()
    return data, q, tuple(t[:1] for t in buf["rope"])


def writers(model, data, positions, axes, source):
    values = []
    names = []
    semantic = []
    layers = []
    for i in range(0 if source else 19, 23):

        def change(key, i=i):
            z = data[key, i][:, positions].float()
            return z[1] - z[0]

        proj, kind = mixer(model.layers[i])
        n = 16 if kind == "attention" else 32
        delta = change("z").reshape(len(positions), n, -1)
        w = proj.weight.detach().float().reshape(-1, n, delta.size(-1))
        v = torch.einsum("pnd,rnd->npr", delta, w)
        h = F.normalize(torch.einsum("r,rnd->nd", axes["A", i], w), dim=-1)
        values.extend([v, change("mlp")[None]])
        semantic.extend(
            [torch.einsum("pnd,nd->np", delta, h), (change("mlp") @ axes["B", i])[None]]
        )
        names.extend([f"L{i}H{j}" for j in range(n)] + [f"MLP{i}"])
        layers.append(
            [
                i,
                (change("A") @ axes["A", i]).tolist(),
                (change("B") @ axes["B", i]).tolist(),
            ]
        )
    return names, torch.cat(values), torch.cat(semantic), layers


class Path:
    def __init__(self, model, data, rope, a, source):
        self.block = model.layers[23]
        self.att = self.block.self_attn
        self.rope = rope
        self.x = data["input", 23]
        self.native = (
            data["z", 23].reshape(2, self.x.size(1), 16, -1)[:, :, HEADS].float()
        )
        self.src = a["sources"]
        self.dest = list(range(a["pos"], self.x.size(1)))
        self.pos = self.src if source else self.dest
        self.source = source
        self.base = self.qkv(self.x[:1], list(range(self.x.size(1))))
        self.delta = self.x[1, self.pos].float() - self.x[0, self.pos].float()
        self.z, self.score = self.out(self.base)
        self.error = float(
            (self.z - self.native[:1, self.dest]).norm()
            / self.native[:1, self.dest].norm().clamp_min(1e-8)
        )
        if not self.error < 0.04:
            raise ValueError(f"Invalid native attention reconstruction {self.error}")

    def qkv(self, x, pos):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        h = self.block.input_layernorm(x)
        q, gate = self.att.q_proj(h).reshape(*h.shape[:2], 16, 2, -1).unbind(3)
        k = self.att.k_proj(h).reshape(*h.shape[:2], -1, q.size(-1))
        v = self.att.v_proj(h).reshape_as(k)
        kv = [i * k.size(2) // 16 for i in HEADS]
        q, k = apply_rotary_pos_emb(
            self.att.q_norm(q).transpose(1, 2),
            self.att.k_norm(k).transpose(1, 2),
            *(r[:, pos] for r in self.rope),
        )
        return [
            q[:, HEADS].float(),
            k[:, kv].float(),
            v[:, :, kv].transpose(1, 2).float(),
            gate[:, :, HEADS].transpose(1, 2).float().sigmoid(),
        ]

    def out(self, tensors):
        q, k, v, gate = tensors
        logits = (q[:, :, self.dest] @ k.transpose(-1, -2)) * self.att.scaling
        mask = (
            torch.arange(k.size(2), device=k.device)
            > torch.tensor(self.dest, device=k.device)[:, None]
        )
        p = logits.masked_fill(mask, -torch.inf).softmax(-1)
        z = (p @ v) * gate[:, :, self.dest]
        return z.transpose(1, 2), logits[..., self.src[1]] - logits[..., self.src[0]]

    def route(self, delta, mode):
        parts = self.qkv((self.x[0, self.pos].float() + delta).to(self.x), self.pos)
        batch = []
        for i, t in enumerate(self.base):
            y = t.expand(len(delta), -1, -1, -1)
            if "qkvg"[i] in mode:
                y = y.clone()
                y[:, :, self.pos] = parts[i]
            batch.append(y)
        z, score = self.out(batch)
        return z - self.z, score - self.score

    def scan(self, v):
        # Evaluate only the two source keys or the assistant-boundary query.
        result = []
        for part in v.split(32):
            _, score = self.route(part, "k" if self.source else "q")
            result.append(score[:, :, 0])
        return torch.cat(result)
