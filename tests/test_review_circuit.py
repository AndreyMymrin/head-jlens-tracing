from types import SimpleNamespace
import torch
from head_jlens_tracing.jlens import review_circuit as r


def test_scene_pairs():
    rows = r.panel()
    assert len(rows) == 704
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["world"] == b["world"] and a["answer"] != b["answer"]
        assert a["items"][:2] == [a["object"], b["object"]]
        assert a["colors"][:2] == [a["answer"], b["answer"]]


def test_factorial(monkeypatch):
    x = SimpleNamespace(dest=[2, 3], a={"world": 1})
    monkeypatch.setattr(r.sr, "vectors", lambda *args: [])
    monkeypatch.setattr(r.sr, "write", lambda x, t, p: (t, p))
    m = list(r.mediation(x))
    assert len(m) == 27
    assert m[3][1] == [(r.B, [2, 3]), (r.C, [3])]
    assert len(list(r.dense(x))) == 66
    assert r.GRID[10] == 1.5


def test_equal_lengths(monkeypatch):
    x = SimpleNamespace(
        words=["a", "b", "c"],
        obj=[0, 1],
        color=[1, 2],
        bank={},
        dest=[2],
        a={"world": 5, "pos": 2, "items": ["a", "b", "c"]},
    )
    monkeypatch.setattr(
        r.sr.sel, "values", lambda *args: (torch.zeros(1, 8), torch.ones(1, 8))
    )
    monkeypatch.setattr(r.sr.sel, "direct", lambda *args: torch.eye(8))
    monkeypatch.setattr(r.sr.c, "axis", lambda *args: torch.ones(8))
    cases = list(r.specificity(x, 4))
    assert len(cases) == 18
    for meta, ed in cases:
        torch.testing.assert_close(
            ed[0][2].norm(), torch.tensor(4.0 * abs(meta["alpha"]))
        )


def test_matching():
    raw = torch.randn(4, 5, 12)
    changed = r.sr.c.cp.intervene(
        raw,
        [(0, 1, [2, 3], lambda clean: clean), (1, 1, [2, 3], lambda clean: clean + 1)],
        3,
    )
    torch.testing.assert_close(changed[0, 2:4, 4:8], raw[-1, 2:4, 4:8])
    torch.testing.assert_close(changed[1, 2:4, 4:8], raw[-1, 2:4, 4:8] + 1)
    torch.testing.assert_close(changed[-1], raw[-1])
