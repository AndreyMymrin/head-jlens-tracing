import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from test_query_study import Attention, Net

from head_jlens_tracing.jlens import trace_study as t


def test_data():
    rows = t.data.panel()
    assert len(rows) == 3008
    expected = {
        "A": "0",
        "B": "01",
        "C": "012",
        "D": "0123",
        "E": "3",
        "F": "2",
        "G": "1",
        "H": "12",
        "R": "0123",
    }
    for a, b in zip(rows[::2], rows[1::2]):
        if a["rel"] in expected:
            assert (
                "".join(str(i) for i, k in enumerate(t.data.FIELDS) if a[k] != b[k])
                == expected[a["rel"]]
            )
            for r in (a, b):
                assert f"{r['name']} has locker {r['letter']}." in r["question"]
                assert (
                    f"Locker {r['letter']} contains a {r['object']}." in r["question"]
                )
                assert f"The {r['object']} is {r['answer']}." in r["question"]
        a["ok"] = b["ok"] = a["rel"] != "H"
    plan = t.data.schedule(rows)
    assert not {j["world"] for j in plan["test"]} & {j["world"] for j in plan["dev"]}
    assert all(j["rel"] != "H" for j in plan["test"])
    assert sum(j["deep"] for j in plan["test"]) == 8 * 64


def test_projection():
    d = torch.randn(7, 16)
    v = t.edits.parts(d, torch.randn(4, 16), 887, d)
    assert torch.allclose(d, v["complement"] + v["object"], atol=1e-6)
    assert torch.allclose(d, v["activation"], atol=1e-6)
    assert torch.allclose(v["object"].norm(dim=-1), v["random"].norm(dim=-1))


class Toy(Net):
    def __init__(self):
        super().__init__()
        self.model.norm.weight = torch.zeros(32)
        for l in (23, 27, 31):
            self.layers[l].linear_attn = None
            self.layers[l].self_attn = Attention()
        self.requires_grad_(False)

    def forward(self, input_ids, logits_to_keep=1, **kwargs):
        x = torch.nn.functional.one_hot(input_ids, 32).float()
        for l in self.layers:
            x = x + 0.25 * (
                l.linear_attn.out_proj(x)
                if l.linear_attn is not None
                else l.self_attn(x, position_embeddings=())
            )
            x = x + 0.25 * l.mlp(x)
        return NS(logits=self.lm_head(x[:, -logits_to_keep:]))


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3_5.modeling_qwen3_5",
        NS(apply_rotary_pos_emb=lambda q, k: (q, k)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rows = t.data.panel()
    for r in rows:
        r.update(
            ok=True,
            ids=[1, 2, 3 + r["side"], 4, 5],
            pos=4,
            chat=[3, 4],
            groups={
                k: [4]
                for k in (
                    "names",
                    "letters",
                    "objects",
                    "other",
                    "chat",
                    "asked",
                    "query",
                    "all",
                    "early",
                )
            },
            facts=[{"object": i, "span": [i]} for i in (1, 2)],
        )
    for r in rows:
        r["groups"]["all"] = list(range(5))
    plan = t.data.schedule(rows)
    plan["dev"] = [v for v in plan["dev"] if v["world"] == 62688 and v["side"] == 0]
    job = next(j for j in plan["test"] if j["rel"] == "D" and j["deep"])
    plan["test"] = [
        j
        for j in plan["test"]
        if j["world"] == job["world"]
        and j["side"] == job["side"]
        and j["rel"] in ("D", "R")
    ]

    def fit(model, s, prompts, widths, words):
        return {
            k: torch.randn(3, len(words), n, 32 // n)
            for k in t.g.r.KEYS
            for n in [1 if k[1] == "m" else 16 if k[0] % 4 == 3 else 32]
        }

    monkeypatch.setattr(t.data, "schedule", lambda r: plan)
    monkeypatch.setattr(t.data, "annotate", lambda *args: None)
    monkeypatch.setattr(t.chain_data, "prepare", lambda *args: (rows, None))
    monkeypatch.setattr(t.q.prev.transfer_map, "fit", fit)
    model = Toy()
    s = NS(
        model=model,
        tok=NS(
            encode=lambda w, **kw: [ord(w[0]) % 32],
            batch_decode=lambda y, **kw: ["Red"] * len(y),
            eos_token_id=0,
        ),
    )
    t.m.atomic_json(
        tmp_path / "behavior.json", {"stats": t.chain_data.qualify(rows)[0]}
    )
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        t.run(model, s, None, None, None, tmp_path, lambda *a, **kw: None)
        t.m.atomic_json(tmp_path / "status.json", {"status": "trace_study_complete"})
        runpy.run_path(
            str(Path(__file__).parents[1] / "scripts/runpod/report_trace_study.py")
        )["report"](tmp_path)
        assert not any(
            m._forward_hooks or m._forward_pre_hooks for m in model.modules()
        )
    finally:
        torch.set_num_threads(n)


def test_analysis_uses_planned_sites_and_splits_by_world():
    import numpy as np
    import pytest

    pytest.importorskip("scipy")
    report = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/runpod/analyze_trace_study.py")
    )
    assert report["auc"]([False, True], [1, 1]) == 0.5
    rows = [{"world": i, "donor_hit": side} for i in range(12) for side in [0, 1]]
    x = np.array([[v["donor_hit"], 0, 1, 2, 3] for v in rows], dtype=float)
    assert all(r["auc"] == 1 for r in report["incremental"](rows, x, 10))
    assert report["cluster"](rows, lambda r: r["donor_hit"]).tolist() == [0.5] * 12
