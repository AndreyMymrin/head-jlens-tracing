import torch

from head_jlens_tracing.jlens import review_links as m


def test_panel():
    rows = m.panel()
    assert len(rows) == 1216
    for k, words in m.LABELS.items():
        assert set(words) == {r[k] for r in rows[:192]}
    for i in range(192, len(rows), 8):
        a, b, c, d, e, f, g, h = rows[i : i + 8]
        assert b["answer"] != d["answer"] == f["answer"] == h["answer"]
        assert b["locker"] == f["locker"] == h["locker"] != d["locker"]
        assert b["object"] == h["object"] != d["object"] == f["object"]
        assert a["answer"] == c["answer"] == e["answer"] == g["answer"]
        for r in rows[i : i + 8]:
            assert f"{r['name']} has locker {r['letter']}." in r["question"]
            assert f"Locker {r['letter']} contains a {r['object']}." in r["question"]
            assert f"The {r['object']} is {r['answer']}." in r["question"]


def test_lengths():
    d = torch.randn(9, 32)
    v = torch.randn(32)
    length = torch.rand(9, 1)
    clean = torch.randn_like(d)
    y = m.FixedLength(v, length).live(clean, clean + d)
    assert torch.allclose((clean + d - y).norm(dim=1), length[:, 0], atol=1e-6)
    assert torch.allclose(m.scaled(d, v), m.ax.project(d, v))


def test_training():
    for n in (6, 8, 13):
        for w in m.train(torch.randn(4 * n, 23), list(range(n)) * 4, n):
            assert w.shape == (n, 23) and w.isfinite().all()


def test_jobs(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    words = m.sr.c.bd.ITEMS + m.ax.COLORS + m.ax.LETTERS + m.NAMES
    a, b = m.panel()[192:194]
    a["pos"] = b["pos"] = 4
    a["ids"] = [0, 1, 3, 4, 5, 6, 7, 8]
    b["ids"] = [0, 2, 3, 4, 5, 6, 7, 8]
    bank = {
        t[:2]: torch.randn(3, len(words), 32, 12)
        for t in m.EARLY + m.rp.CORE + m.ax.HEADS
    }
    x = SimpleNamespace(
        a=a,
        b=b,
        words=words,
        u=torch.randn(len(words), 12),
        dest=[4, 5, 6, 7],
        bank=bank,
        obj=[words.index(row["object"]) for row in (a, b)],
        color=[words.index(row["color"]) for row in (a, b)],
        rec=[torch.randn(8, 12), torch.randn(8, 12)],
    )
    trained = {
        (t, k): [torch.randn(len(v), 12) for _ in range(2)]
        for t in m.EARLY + m.rp.CORE
        for k, v in m.LABELS.items()
    }
    monkeypatch.setattr(m.sr.c, "get", lambda z, t, row, idx: z[idx])
    monkeypatch.setattr(m.sr.sel, "direct", lambda x, t: x.u)
    monkeypatch.setattr(
        m.sr,
        "forward",
        lambda x, jobs, keys, gen: (
            None,
            None,
            {k: torch.randn(25, 8, 32, 12) for k in keys},
        ),
    )
    jobs = m.source_cases(x, trained)
    jobs = jobs + m.bridge(x, jobs, x) + m.restoration(x, trained)
    assert Counter(j[0] for j in jobs) == {
        "identity": 7,
        "position": 18,
        "directions": 168,
        "bridge": 36,
        "restoration": 50,
    }
    assert len({j[:2] for j in jobs}) == len(jobs)
    for _, _, edits, _ in jobs:
        for t, pos, value in edits:
            v = torch.randn(len(pos), 12)
            out = value(v) if callable(value) else value.live(v, torch.randn_like(v))
            assert out.shape == v.shape and out.isfinite().all()
