import torch

from head_jlens_tracing.jlens import review_query as m


def test_query_pullback():
    torch.manual_seed(280000)
    q = torch.randn(5, 9, dtype=torch.float64, requires_grad=True)
    k, v = [torch.randn(11, 9, dtype=q.dtype) for _ in range(2)]
    gate = torch.randn_like(q).sigmoid()
    axis = torch.randn(9, dtype=q.dtype)
    mask = torch.arange(11) > torch.arange(6, 11)[:, None]
    scale = 1 / 3
    f = (
        ((q @ k.T * scale).masked_fill(mask, -torch.inf).softmax(-1) @ v) * gate * axis
    ).sum()
    expected = torch.autograd.grad(f, q)[0]
    torch.testing.assert_close(
        m.query_gradient(q, k, v, gate, mask, scale, axis),
        expected,
        rtol=1e-11,
        atol=1e-12,
    )


def test_panel():
    rows = m.panel()
    assert len(rows) == 1536
    assert {r["world"] for r in rows[:256]}.isdisjoint(r["world"] for r in rows[256:])
    for i, r in enumerate(rows):
        assert r["id"] == i and r["pair"] == i // 2
        assert f"The {r['object']} is {r['answer']}." in r["question"]
        assert f"Locker {r['locker']} contains a {r['object']}." in r["question"]
    for i in range(256, len(rows), 10):
        assert rows[i + 1]["answer"] != rows[i + 9]["answer"]
        assert rows[i + 1]["object"] == rows[i + 9]["object"]
        assert rows[i + 1]["object"] != rows[i + 7]["object"]
        assert rows[i + 4]["p1"] == rows[i + 6]["p1"]


def test_scan():
    assert len(m.SITES) == 928 and sum(t[1] == "m" for t in m.SITES) == 32
    scores = {
        (role, area, t): t[0]
        for role in ("send", "restore")
        for area in m.REGIONS
        for t in m.SITES
    }
    frozen = m.rank([scores])
    assert len(frozen) == 12
    for group in frozen.values():
        assert set(group).isdisjoint(m.control(group))
        assert group[0][0] == 31


def test_group_attention():
    x = torch.randn(2, 6, 8)
    mask = torch.arange(6) > torch.arange(6)[:, None]
    result = m.semantic([x, x, x, x], mask, 0.25, {"a": [0, 1], "b": [2, 3, 4, 5]})
    for v in result.values():
        assert abs(v["a"][1] + v["b"][1] - 1) < 1e-6
        assert v["a"][2] + v["b"][2] == 21
