"""Directional derivatives and prefill-only normalized query interventions."""

from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F

from . import routes as r
from .universal import mixer

UP = [(l, "h", h) for l, h in r.HEADS if l < 19]
DOWN = [
    (23, "h", 0),
    (23, "h", 9),
    (23, "h", 6),
    (27, "h", 1),
    (29, "h", 3),
    (30, "h", 21),
]
CONTROLS = [
    (23, "h", 2),
    (23, "h", 3),
    (23, "h", 7),
    (27, "h", 4),
    (29, "h", 7),
    (30, "h", 8),
]


@contextmanager
def tap(model, pos, queries=None):
    """Patch only head 11 after Q normalization and before rotary embedding."""
    att = model.layers[19].self_attn
    data = {}

    def rope(_, args, kwargs):
        if "rope" not in data:
            data["rope"] = (
                kwargs["position_embeddings"]
                if "position_embeddings" in kwargs
                else args[1]
            )

    def qhook(_, args, y):
        if "q" in data:
            return
        if queries:
            y = y.clone()
            for i, v in enumerate(queries):
                if v is not None:
                    y[i, pos, 11] = v.to(y)
        data["q"] = y
        return y

    def khook(_, args, y):
        if "k" not in data:
            data["k"] = y

    with ExitStack() as stack:
        stack.callback(att.register_forward_pre_hook(rope, with_kwargs=True).remove)
        stack.callback(att.q_norm.register_forward_hook(qhook).remove)
        stack.callback(att.k_norm.register_forward_hook(khook).remove)
        yield data


def preference(q, k, a, scale):
    """Preference for the other locker's object token. Span masses are auxiliary."""
    pos = a["pos"]
    src, dst = a["facts"][:: 1 if a["side"] == 0 else -1]
    logits = torch.einsum("bd,btd->bt", q.float(), k[:, : pos + 1].float()) * scale
    weights = logits.softmax(-1)
    return torch.stack(
        [
            logits[:, dst["object"]] - logits[:, src["object"]],
            weights[:, src["span"]].sum(-1),
            weights[:, dst["span"]].sum(-1),
        ],
        1,
    )


def scores(model, data, a, detach_keys=False):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    q, k = apply_rotary_pos_emb(
        data["q"].transpose(1, 2), data["k"].transpose(1, 2), *data["rope"]
    )
    kv = 11 * k.size(1) // q.size(1)
    return preference(
        q[:, 11, a["pos"]],
        (k.detach() if detach_keys else k)[:, kv],
        a,
        model.layers[19].self_attn.scaling,
    )


def axes(bank, idx, t):
    return bank[t[:2]][0, idx, t[2]]


def analyze(grads, diffs, bank, idx):
    rows = []
    for l, g in enumerate(grads):
        directions = bank[l, "h"][0, idx]
        contrast = F.normalize(directions[1::2] - directions[::2], dim=-1)
        change = diffs[l]
        grad = g[0].reshape_as(change).float()
        dot = (grad * change).sum(-1)
        cosine = torch.einsum("phd,chd->phc", F.normalize(grad, dim=-1), contrast)
        rows.append(
            torch.cat([dot[..., None], grad.norm(dim=-1, keepdim=True), cosine], -1)
        )
    return torch.cat(rows, 1).detach().cpu()


@torch.enable_grad()
def jacobian(model, s, ids, a, bank, idx):
    """Backpropagate through clean keys and again holding keys fixed."""
    hidden = []

    def store(_, args):
        z = args[0]
        if not hidden:
            z.requires_grad_(True)
        hidden.append(z)

    with ExitStack() as stack, tap(model, a["pos"]) as data:
        for l in range(19):
            stack.callback(
                mixer(model.layers[l])[0].register_forward_pre_hook(store).remove
            )
        s.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=1,
        )
        if len(hidden) != 19:
            raise ValueError("Expected one prefill per mixer")
        diffs = []
        for l, z in enumerate(hidden):
            h = bank[l, "h"].size(2)
            v = z.detach().reshape(2, ids.size(1), h, -1).float()
            diffs.append(v[1] - v[0])
        values = []
        for frozen in [False, True]:
            score = scores(model, data, a, frozen)[0, 0]
            grads = torch.autograd.grad(score, hidden, retain_graph=not frozen)
            values.append(analyze(grads, diffs, bank, idx))
    result = torch.stack(values)
    if not torch.isfinite(result).all():
        raise ValueError("Invalid upstream gradients")
    return result


def selection(derivatives):
    # Compare total directional change with the part predicted by name/letter readouts.
    votes = torch.stack([v[1, :, :, 0].sum(0) for v in derivatives])
    rank = votes.mean(0).argsort(descending=True).tolist()
    top = [UP[i] for i in rank[:4]]
    controls = []
    for t in top:
        controls.append(next(v for v in UP if v[0] == t[0] and v not in top + controls))
    return top, controls, votes
