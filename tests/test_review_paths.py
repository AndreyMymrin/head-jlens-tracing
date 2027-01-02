from types import SimpleNamespace

import torch

from head_jlens_tracing.jlens import review_paths as r


def test_facts():
    rows = r.panel()
    assert len(rows) == 960
    for a, b, p, q, u, v in zip(*[rows[i::6] for i in range(6)], strict=True):
        assert a["answer"] == p["answer"] == u["answer"]
        assert b["answer"] != q["answer"] == v["answer"]
        assert b["object"] == q["object"] != v["object"]
        for row in (a, b, p, q, u, v):
            assert (
                f"Locker {row['letter']} contains a {row['object']}." in row["question"]
            )
            assert f"The {row['object']} is {row['answer']}." in row["question"]


def test_live_hook():
    raw = torch.randn(3, 7, 8)
    idx = [2, 3]
    v = torch.tensor([1.0, 0.0, 0.0, 0.0])
    y = r.sr.c.cp.intervene(
        raw, [(0, 0, idx, r.Remove(v)), (1, 0, idx, r.Remove(v, True))], 2
    )
    assert torch.allclose(y[0, idx, 0], raw[-1, idx, 0], atol=1e-6)
    assert torch.equal(y[0, idx, 1:], raw[0, idx, 1:])
    assert torch.allclose(y[1, idx, 1:4], raw[-1, idx, 1:4])
    assert torch.equal(y[-1], raw[-1])


def test_selection():
    assert len(r.EARLY) == 679
    p = {r.name(t) + "_full": (0, 0, 0, 0) for t in r.EARLY}
    c = p.copy()
    p["L1H1_full"] = p["L2H2_full"] = (4, 1, 0, 0)
    c["L1H1_full"] = (4, 1, 0, 0)
    c["L2H2_full"] = (1, 4, 0, 0)
    g = r.select([{"paint": p, "contents": c}])
    assert g["object1"] == [(2, "h", 2)]
    assert g["locker1"] == [(1, "h", 1)]
    for j in range(3):
        control = r.core_groups()[f"control{j}"]
        assert len(set(control)) == 10
        assert not set(control) & set(r.CORE)


def test_align():
    x = SimpleNamespace(
        a={"ids": [1, 5, 2, 3, 4]}, b={"ids": [1, 7, 9, 2, 3, 4]}, dest=[3, 4]
    )
    assert r.aligned(x) == ([1, 2, 3, 4], [2, 3, 4, 5])


def test_sender_real_panel(monkeypatch):
    rows = r.panel()
    words = r.sr.c.bd.ITEMS + r.ax.COLORS + r.ax.LETTERS
    z = torch.randn(2, 3, 5, 12)
    monkeypatch.setattr(r.ax, "captures", lambda _: z)
    monkeypatch.setattr(r.sr.sel, "direct", lambda x, t: torch.randn(len(words), 12))
    for a, b in zip(rows[:6:2], rows[1:6:2], strict=True):
        assert a["color"] == a["answer"] and b["color"] == b["answer"]
        x = SimpleNamespace(
            a=a,
            b=b,
            words=words,
            u=z,
            dest=list(range(5)),
            bank={(23, "h"): torch.randn(1, len(words), 16, 12)},
        )
        x.color = [words.index(row["answer"]) for row in (a, b)]
        x.obj = [words.index(row["object"]) for row in (a, b)]
        expected = r.ax.parts(x, {}, z)["j"]
        for i, (_, _, apply) in enumerate(r.sender(x)):
            assert torch.allclose(apply(z[0, i]), z[0, i] + expected[i])
