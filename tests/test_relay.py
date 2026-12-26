import sys
from types import SimpleNamespace as NS

import torch
from torch import nn

from head_jlens_tracing.jlens import relay as t


def test_design():
    rows = t.c.panel()
    for r in rows:
        r["ok"] = True
    for i in range(0, len(rows), 4):
        a, b, c, d = rows[i : i + 4]
        assert a["query"] == c["query"] and b["query"] == d["query"]
        assert a["answer"] == d["answer"] != b["answer"] == c["answer"]
        assert a["subjects"] == b["subjects"] and c["subjects"] == d["subjects"]
    assert [len(v) for v in t.c.schedule(rows)[1].values()] == [16, 24]
    assert [len(t.c.sites(j, 23)) for j in (0, 19)] == [679, 116]


class Att(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(32, 64)
        self.k_proj = nn.Linear(32, 8)
        self.v_proj = nn.Linear(32, 8)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.scaling = 0.5
        self.o_proj = nn.Linear(32, 32)

    def forward(self, x, position_embeddings):
        q, g = self.q_proj(x).reshape(*x.shape[:2], 16, 2, 2).unbind(3)
        q = self.q_norm(q).transpose(1, 2)
        k = (
            self.k_norm(self.k_proj(x).reshape(*x.shape[:2], 4, 2))
            .transpose(1, 2)
            .repeat_interleave(4, 1)
        )
        v = (
            self.v_proj(x)
            .reshape(*x.shape[:2], 4, 2)
            .transpose(1, 2)
            .repeat_interleave(4, 1)
        )
        z = (
            nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=0.5
            ).transpose(1, 2)
            * g.sigmoid()
        )
        return self.o_proj(z.reshape_as(x))


class Block(nn.Module):
    def __init__(self, l):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(32)
        self.post_attention_layernorm = nn.LayerNorm(32)
        if l % 4 == 3:
            self.self_attn = Att()
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.out_proj = nn.Linear(32, 32)
        self.mlp = nn.Sequential()
        self.mlp.add_module("up", nn.Linear(32, 160))
        self.mlp.add_module("down_proj", nn.Linear(160, 32))

    def forward(self, x):
        h = self.input_layernorm(x)
        z = (
            self.self_attn(h, position_embeddings=(h, h))
            if hasattr(self, "self_attn")
            else self.linear_attn.out_proj(h)
        )
        x = x + z
        return x + self.mlp(self.post_attention_layernorm(x))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(i) for i in range(32)])
        self.requires_grad_(False)

    def forward(self, input_ids, **kw):
        x = nn.functional.one_hot(input_ids, 32).float()
        for block in self.layers:
            x = block(x)
        return NS(logits=x[:, -1:])

    def generate(self, x, **kw):
        return NS(logits=[self(x).logits[:, 0]], sequences=x)


@torch.no_grad()
def test_all(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3_5.modeling_qwen3_5",
        NS(apply_rotary_pos_emb=lambda q, k, *a: (q, k)),
    )
    monkeypatch.setattr(t.bd, "annotate", lambda *a: None)
    monkeypatch.setattr(t.c.cp, "sequence", lambda r: torch.tensor([r["ids"]]))
    torch.manual_seed(36)
    rows = t.c.panel(1, 1)
    for j, r in enumerate(rows):
        r.update(ids=[1, 2 + j, 3, 4, 5, 6 + j, 7, 8, 9, 10], pos=5, sources=[2, 4])
    words = t.bd.ITEMS + t.bd.TASK[14:]
    tok = NS(
        encode=lambda w, **kw: [words.index(w.lower())],
        batch_decode=lambda x, **kw: ["blue"] * len(x),
        eos_token_id=0,
    )
    m = Toy()
    bank = {}
    for l, k, h in t.c.sites(0, 32):
        n = 1 if k == "m" else 16 if l % 4 == 3 else 32
        bank.setdefault((l, k), torch.randn(3, len(words), n, 32 // n))
    out = {k: [] for k in t.LOGS}
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        ctx = t.context(
            m,
            NS(tok=tok, model=m),
            rows,
            0,
            words,
            bank,
            torch.randn(len(words), 32),
            {k: v.append for k, v in out.items()},
        )
        pool = {}
        t.rank.dev_vectors(ctx, pool)
        t.rank.directions(ctx, {k: v[0] for k, v in pool.items()})
        for arm in ["k", "q"]:
            t.rank.rank(ctx, arm, True)
        t.rank.global_cases(ctx)
        t.factor.factorial(ctx)
        t.med.neural(ctx, t.med.freeze([t.med.neural(ctx, None)]))
        t.med.mediation(ctx)
        t.grouped(ctx, t.omega_sites([t.omega_scores(ctx)]))
        t.med.opposition(ctx)
        assert all(out.values())
        import json
        import runpy
        from pathlib import Path

        root = tmp_path / "relay"
        root.mkdir()
        for key, v in out.items():
            if key == "screen":
                v.extend([dict(x, world=rows[4]["world"], split="test") for x in v])
            (root / (key + ".jsonl")).write_text(
                "".join(json.dumps(row, allow_nan=False) + "\n" for row in v)
            )
        t.m.atomic_json(root / "status.json", {"status": "relay_complete"})
        t.m.atomic_json(root / "behavior.json", {"rows": rows})
        t.m.atomic_json(
            root / "design.json",
            {
                "jobs": {"dev": [4], "test": [0]},
                "arms": {
                    arm: [t.c.name(x) for x in t.c.sites(0 if arm == "k" else 19, 23)]
                    for arm in ["k", "q"]
                },
                "features": [
                    "j",
                    "direct",
                    "write_norm",
                    "grad",
                    "native_norm",
                    "h0",
                    "h9",
                    "h6",
                ],
            },
        )
        runpy.run_path(
            str(Path(__file__).parents[1] / "scripts/runpod/report_relay.py")
        )["report"](root)
        assert (tmp_path / "relay-results.zip").exists()
        assert len(out["importance"]) == 1590
        assert len(out["global"][0]["scan"]) == len(t.c.sites(0, 32))
    finally:
        torch.set_num_threads(old)
