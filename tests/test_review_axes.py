import torch

from head_jlens_tracing.jlens import review_axes as a


def test_split():
    rows = a.panel()
    assert len(rows) == 1392
    for r in rows:
        assert a.heldout(r) == (r["split"] == "test",) * 2
        assert "The " + r["object"] + " is " + r["color"] + "." in r["question"]
    for i in range(192, len(rows), 10):
        block = rows[i : i + 10]
        assert block[0]["color"] == block[8]["color"]
        assert block[1]["color"] != block[9]["color"]
        assert block[1]["object"] == block[9]["object"]
        assert block[1]["letter"] == block[9]["letter"]


def test_masks():
    masks = list(a.masks(6))
    assert len(masks) == 49
    assert masks[-1] == (7, 7, [0, 1, 2], list(range(6)))
    assert len({(tuple(h), tuple(p)) for _, _, h, p in masks}) == 49


def test_fit():
    z = torch.randn(24, 3, 5, 32)
    fit = a.fit_baselines(z, torch.arange(6).repeat(4))
    for w in fit.values():
        assert w.shape == (3, 5, 6, 32)
        v = w[:, :, 0] - w[:, :, 1]
        p = a.project(z[0], v)
        assert torch.allclose(a.project(p, v), p, atol=1e-5)


def test_controls():
    assert len(a.CANDIDATES) == 215
    g = a.select([list(range(215))])
    for n in [1, 4, 8]:
        for j in range(3):
            c = g[f"ctrl{n}_{j}"]
            assert not set(c) & set(g[f"top{n}"])
            assert [t[0] for t in c] == [t[0] for t in g[f"top{n}"]]
