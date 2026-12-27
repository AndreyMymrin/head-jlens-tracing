import torch

from head_jlens_tracing.jlens import circuit_audit as a


def test_maps():
    data = a.panel()
    for i in range(0, 480, 4):
        x, y, z, w = data[i : i + 4]
        assert [x["object"], y["object"]] == [z["object"], w["object"]]
        assert [x["answer"], y["answer"]] == [w["answer"], z["answer"]]
        for row in (x, y, z, w):
            assert f"The {row['object']} is {row['answer']}." in row["question"]
            assert (
                f"Locker {row['letter']} contains a {row['object']}." in row["question"]
            )
    assert all(r["id"] == i and r["pair"] == i // 2 for i, r in enumerate(data))


def test_budget():
    order = a.SITES[::-1]
    names, bits = a.masks(order)
    assert len(a.SITES) == 896
    for k in a.KS:
        for mode in ["j", "shuffle"]:
            selected = bits[names.index(f"{mode}_retain_{k}")]
            assert selected.sum() == k
            assert torch.equal(~selected, bits[names.index(f"{mode}_remove_{k}")])
        ix = torch.tensor([t[0] for t in a.SITES])
        assert torch.equal(
            torch.bincount(ix[selected], minlength=32),
            torch.bincount(ix[-k:], minlength=32),
        )


def test_order():
    winners, group, order = a.orders(torch.arange(1792).reshape(896, 2))
    assert [t[0] for t in winners] == list(range(32))
    assert group == order[:8] == a.SITES[::-1][:8]


def test_sparse_prefill(monkeypatch):
    from types import SimpleNamespace as NS

    monkeypatch.setattr(a.c.cp, "sequence", lambda row: torch.tensor([row["ids"]]))
    layers = [NS(self_attn=NS(o_proj=torch.nn.Identity())) for _ in range(32)]
    logs = []
    x = NS(
        a={"world": 1, "pos": 1, "rel": "test", "ids": [1, 2]},
        b={},
        u=torch.zeros(1),
        model=NS(layers=layers),
        s=None,
        logs={"sparse": logs.append},
        obj=[0, 1],
        answer=[0, 1],
        bank={},
    )
    checks = []

    def forward(model, s, ids, jobs, record, generate):
        n = len(jobs)
        out = []
        for l, block in enumerate(model.layers):
            raw = torch.ones(n, 2, 16 if l % 4 == 3 else 32)
            proj = block.self_attn.o_proj
            v = proj(raw)
            assert torch.equal(proj(raw), raw)
            assert torch.equal(v[-1], raw[-1])
            out.append(v)
        checks.extend(torch.cat(out, dim=2)[:-1])
        return (
            torch.ones(n, 1),
            ["answer"] * n,
            {k: torch.zeros(n, 2, 32, 1) for k in record},
        )

    monkeypatch.setattr(a.c.cp, "forward", forward)
    monkeypatch.setattr(a.c.trace_scan, "margin", lambda s, z, *args: z[:, 0])
    monkeypatch.setattr(a.c, "axis", lambda *args: torch.ones(1))
    monkeypatch.setattr(a.chain_data, "hit", lambda *args: True)
    a.sparse(
        x, a.SITES, {l: torch.full((16 if l % 4 == 3 else 32,), 2.0) for l in range(32)}
    )
    assert len(logs) == len(checks) == 128
    names, bits = a.masks(a.SITES)
    for row, y in zip(logs, checks):
        active = bits[names.index(row["mode"])]
        assert torch.all(y[1, active] == 1)
        assert torch.all(y[1, ~active] == (2 if row["fill"] == "mean" else 0))
        assert torch.equal(
            y[0], y[1] if row["scope"] == "all" else torch.ones_like(y[1])
        )
