import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from test_transfer_map import Tiny
from torch import nn

from head_jlens_tracing.jlens import query_data as d
from head_jlens_tracing.jlens import query_study as s


def test_worlds():
    rows = d.panel()
    assert len(rows) == 832
    for a, b in zip(rows[::2], rows[1::2]):
        assert [i for i, k in enumerate(d.FIELDS) if a[k] != b[k]] == {
            "A": [0],
            "B": [0, 1],
            "C": [0, 1, 2],
            "D": [0, 1, 2, 3],
            "E": [3],
        }[a["kind"]]
        assert a["world"] == b["world"]
        if a["kind"] != "E":
            assert a["question"].split(". ")[:9] == b["question"].split(". ")[:9]
        for v in (a, b):
            assert f"Locker {v['letter']} contains a {v['object']}." in v["question"]
            v["ok"] = True
    plan = d.schedule(rows, d.ld.chain_data.qualify(rows)[1])
    assert len(plan["test"]) == 768 and sum(j["deep"] for j in plan["test"]) == 48
    assert not {v["world"] for v in plan["dev"]} & {v["world"] for v in plan["test"]}


def test_coalitions():
    rows = {
        str(i): {
            "shift": 9 - 2 * (i & 1) - 3 * ((i & 2) > 0) - 4 * ((i & 3) == 3),
            "correct": i & 3 == 3,
            "clean_ok": True,
            "donor_hit": True,
        }
        for i in range(64)
    }
    out = s.game(rows)
    assert out["minimal"] == [3]
    assert abs(out["interactions"]["0_1"] - 4) < 1e-6
    assert torch.allclose(
        torch.tensor(out["shapley"]), torch.tensor([4.0, 5.0, 0.0, 0.0, 0.0, 0.0])
    )


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.scaling = 0.5
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.o_proj = nn.Linear(32, 32)

    def forward(self, x, position_embeddings=()):
        y = x.reshape(*x.shape[:2], 16, 2)
        return self.o_proj((self.q_norm(y) + self.k_norm(y)).reshape_as(x))


class Net(Tiny):
    def __init__(self):
        super().__init__()
        self.layers[19].linear_attn = None
        self.layers[19].self_attn = Attention()
        self.requires_grad_(False)

    def forward(self, input_ids, logits_to_keep=1, **kwargs):
        x = nn.functional.one_hot(input_ids, 32).float()
        for i, l in enumerate(self.layers):
            if i == 19:
                x = x + l.self_attn(x, position_embeddings=()) * 0.25
            else:
                x = x + l.linear_attn.out_proj(x) * 0.25
        return NS(logits=self.lm_head(x[:, -logits_to_keep:]))


def test_pipeline(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3_5.modeling_qwen3_5",
        NS(apply_rotary_pos_emb=lambda q, k: (q, k)),
    )
    model = Net()
    session = NS(
        model=model,
        tok=NS(
            encode=lambda word, **kw: [ord(word[0]) % 32],
            batch_decode=lambda y, **kw: ["a"] * len(y),
            eos_token_id=0,
        ),
    )
    rows = d.panel()
    for v in rows:
        v.update(
            ok=True,
            ids=[0, 1, 2, 3, 4 + v["side"]],
            pos=4,
            chat=[3, 4],
            facts=[{"object": i, "span": [i]} for i in (0, 1)],
        )
    stats, eligible = s.chain_data.qualify(rows)
    plan = d.schedule(rows, eligible)
    test = next(v for v in plan["test"] if v["deep"] and v["world"] < 37249)

    def fit(model, s, prompts, widths, words):
        out = {}
        for l in range(32):
            n = 16 if l % 4 == 3 else 32
            out[l, "h"] = torch.randn(3, len(words), n, 32 // n)
        return out

    monkeypatch.setattr(s.prev.transfer_map, "fit", fit)
    monkeypatch.setattr(s.m, "sequence", lambda v: torch.tensor([v["ids"]]))
    monkeypatch.setattr(s.chain_data, "prepare", lambda *args: (rows, eligible))
    monkeypatch.setattr(d, "annotate", lambda *args: None)
    monkeypatch.setattr(
        d, "schedule", lambda *args: {"test": [test], "dev": plan["dev"][:1]}
    )
    s.m.atomic_json(tmp_path / "behavior.json", {"stats": stats})
    s.run(model, session, None, None, None, tmp_path, lambda *args, **kw: None)
    s.m.atomic_json(tmp_path / "status.json", {"status": "query_study_complete"})
    report = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/runpod/report_query_study.py")
    )["report"]
    report(tmp_path)
    vals = list(
        map(json.loads, (tmp_path / "replication.jsonl").read_text().splitlines())
    )
    assert vals[0]["q_change"] > 0 and vals[1]["q_change"] == 0
    assert not any(
        mod._forward_pre_hooks or mod._forward_hooks for mod in model.modules()
    )
