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


def test_jobs(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    rows = a.panel()[192:194]
    words = a.sr.c.bd.ITEMS + a.COLORS + a.LETTERS
    x = SimpleNamespace(
        a=rows[0],
        b=rows[1],
        words=words,
        u=torch.zeros(1),
        dest=[1, 2, 3, 4, 5],
        bank={(23, "h"): torch.randn(1, len(words), 16, 12)},
    )
    x.obj = [words.index(r["object"]) for r in rows]
    x.color = [words.index(r["color"]) for r in rows]
    z = torch.randn(2, 3, 5, 12)
    monkeypatch.setattr(a, "captures", lambda _: z)
    monkeypatch.setattr(a.sr.sel, "direct", lambda x, t: torch.randn(len(words), 12))
    base = a.fit_baselines(torch.randn(24, 3, 5, 12), torch.arange(6).repeat(4))
    groups = a.select([list(range(215))])
    frozen = a.parts(x, base)
    frozen["delta"] = z[1] - z[0]
    counts = Counter()
    for form in a.FORMS:
        for meta, edits in a.tests(x, base, groups, form, frozen):
            counts[meta["stage"]] += 1
            for _, pos, fn in edits:
                assert fn(torch.zeros(len(pos), 12)).shape == (len(pos), 12)
    assert counts == {
        "benchmark": 14,
        "positions": 49,
        "trace": 20,
        "intermediate": 14,
        "generalization": 32,
    }
