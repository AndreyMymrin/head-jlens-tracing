from head_jlens_tracing.jlens import review_transfer as rt


def test_paired():
    rows = rt.panel()
    assert len(rows) == 800
    for a, b, x, y in zip(*[rows[i::4] for i in range(4)]):
        for real, fake in [(a, x), (b, y)]:
            assert real["answer"] == fake["answer"]
            assert real["query"] == fake["query"]
            assert fake["question"].count(fake["object"]) == 2
            assert fake["object"] in rt.FICTION
        assert x["answer"] != y["answer"]


def test_selection():
    assert len(rt.SITES) == 99
    groups = rt.select([{rt.sr.c.name(t): i for i, t in enumerate(rt.SITES)}])
    for n in [1, 4, 8, 16]:
        for j in range(3):
            top, control = groups[f"top{n}"], groups[f"control{n}_{j}"]
            assert not set(top) & set(control)
            assert len(set(control)) == n
            assert [t[0] for t in top] == [t[0] for t in control]


def test_bidirectional_components(monkeypatch):
    from types import SimpleNamespace

    import torch

    z = torch.zeros(2, 3)
    y = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    x = SimpleNamespace(
        dest=[0, 1],
        a={"world": 1},
        b={"pos": 0, "ids": [1, 2]},
        rec=[z, y],
        obj=[1, 2],
        color=[0, 1],
        u=z,
        bank=None,
    )
    monkeypatch.setattr(rt.sr.c, "get", lambda r, t, i, p: r[p])
    monkeypatch.setattr(rt.sr.c, "axis", lambda bank, t, pair: torch.eye(3)[pair[0]])
    cases = {
        meta["mode"]: edits
        for meta, edits in rt.interchange(x)
        if meta["region"] == "suffix"
    }
    for j in range(3):

        def value(k, j=j):
            return cases[k][j][2]

        assert torch.equal(value("full")(z + 42), y)
        assert torch.equal(value("color") + value("remainder"), y)
        assert torch.equal(value("color"), -value("reverse"))
        assert torch.allclose(value("color").norm(dim=-1), value("random").norm(dim=-1))
        assert torch.equal(value("sham"), z)
