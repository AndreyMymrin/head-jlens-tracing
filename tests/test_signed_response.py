import torch

from head_jlens_tracing.jlens import signed_response as r


def test_panel():
    rows = r.panel()
    assert len(rows) == 960
    for j in range(0, len(rows), 8):
        group = rows[j : j + 8]
        assert len({a["answer"] for a in group[:4]}) == 3
        assert len({a["object"] for a in group}) == 3
        assert group[0]["question"] == group[2]["question"]
        for i, a in enumerate(group):
            assert a["id"] == j + i and a["pair"] == (j + i) // 2
            assert f"{a['name']} has locker {a['letter']}." in a["question"]
            assert f"Locker {a['letter']} contains a {a['object']}." in a["question"]
            assert f"The {a['object']} is {a['answer']}." in a["question"]
            assert a["answer"] != group[(i + 4) % 8]["answer"]


def test_choose():
    assert r.choose([0, 1, 3, 1, 4, 5, 6, 7]) == 0.1875
    assert r.choose([0, 0.1, 0.4, 0.2, 0.1, -1, 0, 0]) == 0.25


def test_rank():
    t = (26, "h", 17)
    sites = [k for k in r.c.sites(26, 32) if k[:2] > t[:2]]
    v = torch.zeros(len(sites), 2, 2)
    v[0, 1, 0] = -3
    v[-1, 0, 1] = 2
    wins = r.rank(t, v)
    assert wins[:2] == [((26, "m", 0), 1), ((31, "m", 0), 0)]
    assert (r.H, 0) in wins and (r.LAST, 1) in wins


def test_all_stages(monkeypatch):
    from types import SimpleNamespace as NS

    att = torch.nn.Module()
    att.q_proj = torch.nn.Linear(4, 128)
    att.q_norm = torch.nn.Identity()
    att.forward = lambda x: x

    def count(l):
        return 16 if l % 4 == 3 else 32

    records = {("z", l): torch.randn(1, 4, count(l) * 4) for l in range(32)}
    bank = {
        (l, k): torch.randn(1, 6, count(l) if k == "h" else 1, 4)
        for l in range(32)
        for k in ("h", "m")
    }
    records.update({("mlp", l): torch.randn(1, 4, 4) for l in range(32)})
    logs = []
    x = NS(
        a={"world": 5, "pos": 1, "letter": "L", "rel": "original_1", "ids": [0] * 4},
        b={"letter": "M", "pos": 1, "ids": [0] * 4},
        bank=bank,
        u=torch.ones(1),
        rec=[records, records],
        dest=[1, 2, 3],
        obj=[0, 1],
        color=[2, 3],
        answer=[2, 3],
        words=["L", "M"],
        model=NS(layers=[NS(self_attn=att)] * 32),
        logs={k: logs.append for k in ("curves", "matched", "edges")},
    )

    def mock(x, jobs, record, gen=False):
        n = len(jobs)
        att(torch.randn(n, 4, 4))
        for job in jobs:
            for _, pos, v in job:
                assert v.shape == (len(pos), 4)
        return (
            torch.zeros(n),
            ["x"] * n,
            {
                (l, k): torch.randn(n, 4, count(l) if k == "h" else 1, 4)
                for l, k in record
            },
        )

    monkeypatch.setattr(r, "forward", mock)
    monkeypatch.setattr(r, "margin", lambda x, y: y)
    monkeypatch.setattr(r.chain_data, "hit", lambda *args: True)
    r.response(x, {k: r.choose(v) for k, v in r.calibrate(x).items()})
    assert len(logs) == 88 + 80
    logs.clear()
    frozen = {}
    for t, k in r.SRC:
        avg = r.discover(x, t, k, 1.0)
        frozen[r.c.name(t) + "_" + k] = {"scale": 1.0, "receivers": r.rank(t, avg)}
    r.validate(x, frozen)
    assert len(logs) == sum(len(z["receivers"]) * 6 for z in frozen.values())
    assert all(len(row["receiver_score"]) == 3 for row in logs)
