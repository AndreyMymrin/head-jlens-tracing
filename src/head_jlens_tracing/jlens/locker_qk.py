"""Post-RoPE L19H11 attention decomposition on aligned, equal-length prompts."""

from contextlib import ExitStack

import torch

T = (19, "h", 11)


def components(q, k, v, gate, scale, positions):
    mask = (
        torch.arange(k.size(1), device=k.device)[None, :]
        > torch.tensor(positions, device=k.device)[:, None]
    )

    def score(i, j):
        return (q[i] @ k[j].T) * scale

    def pattern(i, j):
        return score(i, j).masked_fill(mask, -torch.inf).softmax(-1)

    base = pattern(0, 0)
    donor = pattern(1, 1)

    def parts(w, i, j):
        return w[:, :, None] * v[i, None] * gate[j, :, None].sigmoid()

    a = parts(base, 0, 0)
    b = parts(donor, 1, 1)
    cases = {
        "query": parts(pattern(1, 0), 0, 0),
        "key": parts(pattern(0, 1), 0, 0),
        "pattern": parts(donor, 0, 0),
        "value": parts(base, 1, 0),
        "gate": parts(base, 0, 1),
        "qkv": parts(donor, 1, 0),
        "reconstructed": b,
    }
    return {
        "qk": torch.stack([score(0, 0), score(1, 1)]),
        "attention": torch.stack([base, donor]),
        "parts": torch.stack([a, b]),
        "value_delta": cases["value"] - a,
    }, {key: (val - a).sum(1) for key, val in cases.items()}


def capture(model, s, x, y, pos, axes):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    att = model.layers[19].self_attn
    data = {}

    def rope(_, args, kwargs):
        data["rope"] = (
            kwargs["position_embeddings"]
            if "position_embeddings" in kwargs
            else args[1]
        )

    def save(key):
        def hook(_, args, out):
            data[key] = out.clone()

        return hook

    def out(_, args):
        data["z"] = args[0].clone()

    with ExitStack() as stack:
        stack.callback(att.register_forward_pre_hook(rope, with_kwargs=True).remove)
        for key in ("q_norm", "k_norm", "v_proj", "q_proj"):
            stack.callback(getattr(att, key).register_forward_hook(save(key)).remove)
        stack.callback(att.o_proj.register_forward_pre_hook(out).remove)
        ids = torch.cat([x, y])
        s.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=1,
        )
    q, k = apply_rotary_pos_emb(
        data["q_norm"].transpose(1, 2), data["k_norm"].transpose(1, 2), *data["rope"]
    )
    kv = 11 * k.size(1) // q.size(1)
    v = data["v_proj"].reshape(2, x.size(1), k.size(1), -1)[:, :, kv].float()
    gate = data["q_proj"].reshape(2, x.size(1), q.size(1), 2, -1)[:, pos, 11, 1].float()
    tensors, changes = components(
        q[:, 11][:, pos].float(), k[:, kv].float(), v, gate, att.scaling, pos
    )
    native = data["z"].reshape(2, x.size(1), 16, -1)[:, pos, 11].float()
    tensors["native"] = native
    tensors["semantic_parts"] = tensors["parts"] @ axes
    tensors["gate"] = gate.sigmoid()
    tensors["positions"] = torch.tensor(pos)
    tensors["error"] = (tensors["parts"].sum(2) - native).norm(dim=-1)
    tensors["delta_error"] = (changes["reconstructed"] - (native[1] - native[0])).norm(
        dim=-1
    )
    # Rank individual source tokens by the norm of the isolated value change.
    parts = tensors["value_delta"]
    top = parts.norm(dim=-1).sum(0).topk(4).indices
    tensors["top_sources"] = top
    for i, t in enumerate(top):
        changes[f"value_source{i}"] = parts[:, t]
    if not all(torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Nonfinite attention decomposition")
    return {k: v.cpu() for k, v in tensors.items()}, changes
