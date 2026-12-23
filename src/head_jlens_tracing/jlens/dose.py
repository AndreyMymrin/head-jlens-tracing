"""Directional dose curves and channel interventions in the frozen 9B model."""

import itertools
from contextlib import ExitStack, contextmanager

import torch

from . import routes as r
from .frozen_channels import TOP128
from .routes import B, H, chain_data, m, mixer

ALPHAS = (
    -0.5,
    -0.25,
    0.0,
    0.05,
    0.1,
    0.125,
    *[i / 20 for i in range(3, 21)],
    1.25,
    1.5,
)
DOWN = [k for k in r.KEYS if k[0] > 23 or k == (23, "m")]
SITES = [t for t in r.SITES if t[:2] in DOWN]


def contrasts(bank, idx, keys):
    out = {}
    for k in keys:
        v = bank[k][0, idx]
        out[k] = torch.stack((v[1] - v[0], v[3] - v[2]), -1)
    return out


def response(rec, axes):
    return torch.cat(
        [torch.einsum("bhd,hdc->bhc", rec[k][:, -1].float(), axes[k]) for k in axes], 1
    )


@contextmanager
def clamp(model, pos, channels, reference):
    """Clamp only the prompt boundary, including in teacher-forced batches."""
    with ExitStack() as stack:
        if channels is not None:

            def hook(_, args):
                v = args[0]
                if v.size(1) <= pos:
                    return
                out = v.clone()
                out[:, pos, channels] = reference[channels].to(v)
                return (out, *args[1:])

            stack.callback(
                model.layers[23].mlp.down_proj.register_forward_pre_hook(hook).remove
            )
        yield


@torch.enable_grad()
def derivative(model, s, x, base, change, axis, alphas, rank=False):
    """Each batch member has its own scalar. Hold the clean reference fixed."""
    a = base.new_tensor(alphas, requires_grad=True)
    data = {}

    def inject(_, args):
        v = args[0]
        z = v.clone().reshape(len(a), x.size(1), 16, -1)
        z[:, :, B[2]] = (base + a[:, None, None] * change).to(z)
        return (z.reshape_as(v), *args[1:])

    def read(_, args):
        data["head"] = args[0][:, -1].reshape(len(a), 32, -1)[:, H[2]].float()

    def neurons(_, args):
        data["n"] = args[0]

    with ExitStack() as stack:
        for module, hook in [
            (mixer(model.layers[23])[0], inject),
            (model.layers[23].mlp.down_proj, neurons),
            (mixer(model.layers[24])[0], read),
        ]:
            stack.callback(module.register_forward_pre_hook(hook).remove)
        ids = x.expand(len(a), -1)
        s.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=1,
        )
        out = data["head"] @ axis
        if rank:
            g = torch.autograd.grad(out.sum(), data["n"])[0][:, -1].float()
            v = data["n"].detach()[:, -1].float()
            return v[0], (v[1] - v[0]) * g[1]
        return torch.autograd.grad(out.sum(), a)[0].detach(), out.detach()


def controls(scores):
    """Select additional opposing channels on development only."""
    pool = torch.ones(len(scores), dtype=torch.bool)
    pool[list(TOP128)] = False
    other = scores.cpu().masked_fill(~pool, float("inf")).argsort()[:128]
    pool[other] = False
    candidates = pool.nonzero().flatten()
    rand = candidates[
        torch.randperm(len(candidates), generator=torch.Generator().manual_seed(938))[
            :128
        ]
    ]
    return {
        "native": None,
        "top128": list(TOP128),
        "all_mlp": slice(None),
        "random128": rand.tolist(),
        "other128": other.tolist(),
    }


def crossings(y):
    # Report observed brackets. Never interpolate a unique causal threshold.
    nonzero = [(a, v) for a, v in zip(ALPHAS, y) if a > 0 and v != 0]
    return [[a, b] for (a, u), (b, v) in itertools.pairwise(nonzero) if u * v < 0]


def curve(model, s, x, a, b, j, clean, delta, axes, answers, groups, write):
    base = r.z(clean, B)
    change = delta[B]
    direction = axes[H[:2]][H[2], :, 0]
    reference, _ = derivative(model, s, x, base, change, direction, [0.0, 0.25], True)
    scans = []
    for mode, channels in groups.items():
        local = []
        with clamp(model, x.size(1) - 1, channels, reference):
            for start in range(0, len(ALPHAS), 6):
                aa = ALPHAS[start : start + 6]
                cases = [(str(t), {B: base + t * change}, None) for t in aa]
                jobs = [
                    [(B, list(range(x.size(1))), edits[B])] for _, edits, _ in cases
                ] + [[]]
                _, raw, rec = m.forward(model, s, x, jobs, DOWN, generate=True)
                scores = response(rec, axes)
                diff = scores[:-1] - scores[-1]
                if mode == "native":
                    scans.append(diff.cpu())
                slopes, values = derivative(model, s, x, base, change, direction, aa)
                results = []
                r.evaluate(model, s, x, answers, cases, j, results.append)
                for i, row in enumerate(results):
                    c, d = diff[i, SITES.index(H)].tolist()
                    row.update(
                        mode=mode,
                        alpha=aa[i],
                        country=c,
                        answer=d,
                        slope=float(slopes[i]),
                        vjp_score=float(values[i]),
                        prefill_score=float(scores[i, SITES.index(H), 0]),
                        raw=raw[i],
                        correct=chain_data.hit(raw[i], a),
                        donor_hit=chain_data.hit(raw[i], b),
                        baseline=raw[-1],
                        clean_ok=chain_data.hit(raw[-1], a),
                    )
                    local.append(row)
        brackets = crossings([v["country"] for v in local])
        for row in local:
            write(dict(**row, crossings=brackets))
    return torch.cat(scans)
