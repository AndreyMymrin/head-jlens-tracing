from types import SimpleNamespace as NS

import torch
from torch import nn

from head_jlens_tracing.jlens import dose
from head_jlens_tracing.jlens import routes as r
from head_jlens_tracing.jlens import transfer_map as t
from head_jlens_tracing.jlens import transfer_paths as p


def test_gate_and_frozen_samples():
    rows = t.panel()
    cities = {v.split("|")[0] for v in r.chain_data.GEO.splitlines()}
    assert all(
        v.split()[0].replace("_", " ") not in cities for v in t.FRESH.splitlines()
    )
    for v in rows:
        v["ok"] = True
    plan = t.plans(rows, r.chain_data.qualify(rows)[1])
    assert len(plan) == 8
    for v in plan.values():
        assert len(v["test"]) == 12
        assert not {j["pair"] for j in v["dev"]} & {j["pair"] for j in v["test"]}
    for v in rows[-6:]:
        v["ok"] = False
    assert "fresh" not in t.plans(rows, r.chain_data.qualify(rows)[1])


def test_balanced_and_disjoint():
    scores = t.ranking([torch.rand(5, 896)])
    masks = list(t.masks(scores))
    assert len(masks) == 108
    for name, f, mask in masks:
        for l in range(32):
            n = 16 if l % 4 == 3 else 32
            assert sum(
                mask[i].item() for i, (layer, _) in enumerate(r.HEADS) if layer == l
            ) == (n if name.endswith("4") and l < 4 else round(f * n))
    groups = dose.controls(torch.rand(12288))
    assert len(set(groups["top128"] + groups["random128"] + groups["other128"])) == 384
    assert dose.crossings([a - 0.51 for a in dose.ALPHAS]) == [[0.5, 0.55]]
    senders = p.candidate_senders(scores)
    sel = p.receivers(senders, [torch.randn(2, len(r.SITES), 2)])
    assert all(t[0] < v[0] < 31 for t, targets in sel.items() for v in targets)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        self.lm_head = nn.Linear(32, 32)
        self.model = NS(norm=nn.Identity())
        for i in range(32):
            layer = nn.Module()
            layer.linear_attn = nn.Module()
            layer.linear_attn.out_proj = nn.Linear(32, 32)
            layer.input_layernorm = nn.Identity()
            layer.post_attention_layernorm = nn.Identity()
            layer.mlp = nn.Sequential()
            layer.mlp.add_module("up", nn.Linear(32, 32))
            layer.mlp.add_module("down_proj", nn.Linear(32, 32))
            self.layers.append(layer)
        self.requires_grad_(False)

    def forward(self, input_ids, logits_to_keep=1, **kw):
        h = nn.functional.one_hot(input_ids, 32).float()
        for layer in self.layers:
            h = h + layer.linear_attn.out_proj(layer.input_layernorm(h)) * 0.25
            h = h + layer.mlp(layer.post_attention_layernorm(h)) * 0.25
        return NS(logits=self.lm_head(h[:, -logits_to_keep:]))

    def generate(self, ids, **kw):
        out = self(ids).logits[:, -1]
        return NS(
            logits=[out], sequences=torch.cat([ids, out.argmax(-1, keepdim=True)], 1)
        )


@torch.no_grad()
def test_hook_integration(monkeypatch):
    model = Tiny()
    tok = NS(eos_token_id=0, batch_decode=lambda y, **kw: ["a"] * len(y))
    s = NS(model=model, tok=tok)
    x = torch.tensor([[0, 1, 2]])
    a = {"answer": "a", "aliases": ["a"], "groups": {g: [1] for g in r.GROUPS}}
    b = {"answer": "b", "aliases": ["b"]}
    answers = [[1], [2, 3]]
    _, _, clean = r.m.forward(model, s, x, [[]], r.KEYS)
    delta = {t: torch.ones_like(r.z(clean, t)) for t in (r.A, r.B)}
    axes = {k: torch.rand(*v.shape[2:], 2) for k, v in clean.items()}
    monkeypatch.setattr(dose, "ALPHAS", (-0.25, 0.0, 0.25, 1.0))
    out = []
    y = dose.curve(
        model,
        s,
        x,
        a,
        b,
        {},
        clean,
        delta,
        {k: axes[k] for k in dose.DOWN},
        answers,
        {"native": None, "other": [1, 2], "all_mlp": slice(None)},
        out.append,
    )
    assert len(out) == 12 and y.shape == (4, len(dose.SITES), 2)
    for i in (0, 4, 8):
        assert (
            abs(out[i + 1]["slope"] - (out[i + 2]["country"] - out[i]["country"]) * 2)
            < 1e-5
        )
        assert abs(out[i + 1]["country"]) < 1e-5
    out = []
    p.serial(model, s, x, a, b, {}, clean, delta, answers, axes, out.append)
    assert len(out) == 36
    out = []
    p.discover(
        model,
        s,
        x,
        a,
        b,
        {},
        clean,
        delta,
        axes,
        answers,
        {r.B: [r.H, r.J, (24, "h", 1)]},
        out.append,
    )
    assert len(out) == 25
    assert not any(
        mod._forward_pre_hooks or mod._forward_hooks for mod in model.modules()
    )


def test_locker_letter():
    for row in t.panel():
        if row["rel"] == "locker":
            assert (
                f"Locker {t.letter(row)} contains a {row['country']}."
                in row["question"]
            )


def test_single_load_pipeline(tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    model = Tiny()
    tok = NS(
        eos_token_id=0,
        batch_decode=lambda y, **kw: ["a"] * len(y),
        encode=lambda v, **kw: [1 if v == "a" else 2],
    )
    s = NS(model=model, tok=tok)
    rows = t.panel()
    for a in rows:
        a.update(ok=True, ids=[0, 1, 2])
    stats, jobs = r.chain_data.qualify(rows)
    plans = t.plans(rows, jobs)
    plans = {
        k: {"dev": v["dev"][:2], "test": v["test"][:1]}
        for k, v in plans.items()
        if k in ["capital", "locker", "fresh"]
    }

    def prepare(s, root, rows):
        r.m.atomic_json(root / "behavior.json", {"stats": stats})
        return rows, jobs

    def fit(model, s, prompts, widths, words):
        def fake(l, k):
            heads = 1 if k == "m" else 16 if l % 4 == 3 else 32
            return torch.randn(3, len(words), heads, 32 // heads)

        return {key: fake(*key) for key in r.KEYS}

    monkeypatch.setattr(t, "plans", lambda *_: plans)
    monkeypatch.setattr(t, "panel", lambda: rows)
    monkeypatch.setattr(t, "fit", fit)
    monkeypatch.setattr(r.chain_data, "prepare", prepare)
    monkeypatch.setattr(r, "positions", lambda *_: {k: [1] for k in r.GROUPS})
    monkeypatch.setattr(r.m, "sequence", lambda _: torch.tensor([[0, 1, 2]]))
    monkeypatch.setattr(r, "dev_scores", lambda *_: torch.rand(2, 896))
    monkeypatch.setattr(
        dose,
        "controls",
        lambda _: {
            "native": None,
            "top128": [0],
            "random128": [1],
            "other128": [2],
            "all_mlp": slice(None),
        },
    )
    monkeypatch.setattr(dose, "ALPHAS", (-0.25, 0.0, 0.25, 1.0))
    t.run(model, s, None, None, None, tmp_path, lambda *a, **kw: None)
    r.m.atomic_json(tmp_path / "status.json", {"status": "transfer_map_complete"})
    (tmp_path / "commit.txt").write_text("cpu")
    report = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/runpod/report_transfer_map.py")
    )["report"]
    report(tmp_path)
    assert tmp_path.with_name(tmp_path.name + "-results.zip").exists()
