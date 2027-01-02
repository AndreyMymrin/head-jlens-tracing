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
