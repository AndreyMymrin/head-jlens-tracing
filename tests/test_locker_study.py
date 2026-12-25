import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from test_transfer_map import Tiny

from head_jlens_tracing.jlens import locker_data as data
from head_jlens_tracing.jlens import locker_qk as qk
from head_jlens_tracing.jlens import locker_study as l


def test_panel():
    rows = data.panel()
    assert len(rows) == 904
    for a, b in zip(rows[::2], rows[1::2]):
        if a["rel"] in data.GEO:
            assert a["answer"] != b["answer"]
        else:
            changed = [
                x != y
                for x, y in zip(
                    [a[k] for k in data.FIELDS], [b[k] for k in data.FIELDS]
                )
            ]
            assert (
                changed
                == {
                    "A": [1, 0, 0, 0],
                    "B": [1, 1, 0, 0],
                    "C": [1, 1, 1, 0],
                    "D": [1, 1, 1, 1],
                    "E": [0, 0, 0, 1],
                }[a["kind"]]
            )
            for v in (a, b):
                assert f"{v['name']} has locker {v['letter']}." in v["question"]
                assert (
                    f"Locker {v['letter']} contains a {v['object']}." in v["question"]
                )
                assert f"The {v['object']} is {v['answer']}." in v["question"]
        for v in (a, b):
            v.update(ok=True, ids=[1, 2, 3], chat=[1])
    plan = data.schedule(rows, data.chain_data.qualify(rows)[1])
    assert [len(plan[k]) for k in ["dev", "test", "geo"]] == [36, 736, 48]
    assert sum(j["deep"] for j in plan["test"]) == 48
    assert len({j["source"] for j in plan["test"]}) == 736
    assert l.align(
        {"ids": [1, 4, 5, 7, 3], "chat": [3]}, {"ids": [1, 2, 7, 3], "chat": [2]}
    ) == [0, 1, 1, 2, 3]


def test_decompose():
    q = torch.randn(2, 3, 4)
    k = torch.randn(2, 8, 4)
    v = torch.randn_like(k)
    gate = torch.randn_like(q)
    t, c = qk.components(q, k, v, gate, 0.5, [4, 5, 6])
    assert t["attention"][:, 0, 5:].abs().sum() == 0
    assert torch.allclose(t["value_delta"].sum(1), c["value"], atol=1e-6)
    assert torch.allclose((t["parts"][1] - t["parts"][0]).sum(1), c["reconstructed"])
    groups = l.matched_groups(torch.randn(12288))
    for i in range(3):
        assert len(set(groups[f"matched{i}"] + groups["top128"])) == 256


def test_study(tmp_path, monkeypatch):
    model = Tiny()
    s = NS(
        model=model,
        tok=NS(
            encode=lambda word, **kw: [ord(word[0]) % 32],
            batch_decode=lambda y, **kw: ["a"] * len(y),
            eos_token_id=0,
        ),
    )
    rows = data.panel()
    for row in rows:
        row.update(ok=True, ids=[1, 2, 3], chat=[1])
    stats, eligible = data.chain_data.qualify(rows)
    plan = data.schedule(rows, eligible)
    plan["dev"] = plan["dev"][:1]
    plan["test"] = [next(j for j in plan["test"] if j["deep"]), plan["test"][-1]]
    plan["geo"] = plan["geo"][:1]

    def fit(model, s, prompts, widths, words):
        out = {}
        for k in l.r.KEYS:
            n = 1 if k[1] == "m" else 16 if k[0] % 4 == 3 else 32
            out[k] = torch.randn(3, len(words), n, 32 // n)
        return out

    monkeypatch.setattr(l.transfer_map, "fit", fit)
    monkeypatch.setattr(l.m, "sequence", lambda v: torch.tensor([v["ids"]]))
    monkeypatch.setattr(data.chain_data, "prepare", lambda *args: (rows, eligible))
    monkeypatch.setattr(data, "annotate", lambda *args: None)
    monkeypatch.setattr(data, "schedule", lambda *args: plan)
    monkeypatch.setattr(
        l, "matched_groups", lambda ref: {str(i): [i] for i in range(11)}
    )
    monkeypatch.setattr(
        qk, "capture", lambda *args: ({}, {str(i): torch.rand(1, 2) for i in range(11)})
    )
    l.m.atomic_json(tmp_path / "behavior.json", {"stats": stats})
    l.run(model, s, None, None, None, tmp_path, lambda *args, **kw: None)
    l.m.atomic_json(tmp_path / "status.json", {"status": "locker_study_complete"})
    report = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/runpod/report_locker_study.py")
    )["report"]
    report(tmp_path)
    assert not any(
        mod._forward_pre_hooks or mod._forward_hooks for mod in model.modules()
    )
