import pytest
import torch

from head_jlens_tracing.jlens import (
    flow_binding as b,
)
from head_jlens_tracing.jlens import (
    flow_grad as g,
)
from head_jlens_tracing.jlens import (
    flow_sparse as sp,
)
from head_jlens_tracing.jlens import (
    relay_core as c,
)


@pytest.mark.parametrize("style", b.STYLES)
def test_permutations(style):
    rows = b.scene(99000, style)
    assert len({r["question"] for r in rows}) == 18
    for i, r in enumerate(rows):
        assert r["who"] == i % 3
        slot = r["colors"].index(r["answer"])
        assert b.PERMS[r["perm"]][slot] == r["who"]
        assert f"{r['subjects'][slot]} is {r['answer']}." in r["question"]
        assert f"Locker {r['letter']} contains a {r['object']}." in r["question"]
    for _, i, j in b.edges():
        assert rows[i]["answer"] != rows[j]["answer"]


def test_freeze():
    orders = {a: c.sites(0, 23) for a in ["q", "k"]}
    ranks = sp.choose([torch.zeros(len(sp.HEADS), 3)], orders)
    assert len(list(sp.masks(ranks))) == 84
    assert all(set(v) == set(sp.HEADS) for v in ranks.values())
    assert len(sp.HEADS) == 896
    assert set(c.TRIPLE) <= set(ranks["circuit"][:9])
    assert c.panel(1, 1, 98500)[0]["world"] == 98499


def test_projection():
    x = torch.randn(2, 8)
    basis = torch.eye(16)[:4]
    y = g.subspace(x, basis)
    assert torch.allclose(g.subspace(y, basis), y)
    assert (x - y).flatten() @ y.flatten() == 0
