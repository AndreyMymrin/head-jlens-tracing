from types import SimpleNamespace

import torch

from head_jlens_tracing.jlens import steering as s


def test_new_worlds():
    rows = s.panel()
    assert len(rows) == 1536
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        assert a["world"] == b["world"] and a["answer"] != b["answer"]
        assert (
            a["question"].split("?")[0].rsplit(".", 1)[0]
            == b["question"].split("?")[0].rsplit(".", 1)[0]
        )
        for x in [a, b]:
            assert f"The {x['object']} is {x['color']}." in x["question"]
            if x["rel"].startswith("novel"):
                assert x["object"] in s.NEW and x["split"] == "test"


def test_axis_budget():
    maps = torch.eye(3)
    v = s.axis(maps, {"object": (1, 2)}, "object")
    assert v[0, 2] > 0 and v[0, 1] < 0
    for k in s.SIZES:
        assert abs(k * s.budget(k, "total") ** 2 - 1) < 1e-6


def test_h4_mask():
    a = SimpleNamespace(
        dest=[1, 2],
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(scaling=1.0))] * 28
        ),
    )
    x = torch.ones(2, 2, 3)
    z, p = s.compute(a, [x, torch.ones(2, 3, 3), torch.ones(2, 3, 3), x])
    assert torch.allclose(z, x) and not p[:, 0, 2].any()
