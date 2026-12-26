import torch

from head_jlens_tracing.jlens import (
    identification_data as data,
)
from head_jlens_tracing.jlens import (
    identification_lens as lens,
)
from head_jlens_tracing.jlens import (
    identification_qk as qk,
)


def test_structural_controls():
    for style in data.STYLES:
        for j, label in enumerate("GFE"):
            for seed in range(12):
                a, b, c, d = [
                    data.make(seed, style, label, control, side)
                    for control in [False, True]
                    for side in range(2)
                ]
                for i, k in enumerate(["letter", "object", "answer"]):
                    assert (a[k] != b[k]) == (i == j)
                    assert c[k] == d[k]
                    if i == j:
                        assert a["refs"][i] == [a[k], b[k]]
                assert (
                    a["question"].split(a["query"])[0]
                    == c["question"].split(c["query"])[0]
                )
                assert (
                    b["question"].split(b["query"])[0]
                    == d["question"].split(d["query"])[0]
                )
                assert a["changed"] == c["changed"]
    rows = data.panel(2)
    assert len(rows) == 192 + 148
    assert not data.select(
        [dict(r, ok=True) for r in rows],
        {r["rel"] + "_" + r["split"]: {"passed": False} for r in rows},
    )


def test_terms():
    p = torch.randn(2, 3, 8, 8).softmax(-1)
    v, g = torch.randn(2, 2, 3, 8, 5)
    z = (p @ v) * g
    parts = qk.split(p, v, g)
    torch.testing.assert_close(sum(parts.values()).sum(2), z[1] - z[0])
    cases = dict(qk.cases(z, parts, {"all": list(range(8))}))
    torch.testing.assert_close(cases["source_all"], cases["native"])
    torch.testing.assert_close(sum(cases[f"H{i}"] for i in lens.HEADS), cases["native"])


def test_blind():
    assert lens.rank(torch.tensor([1.0, 3.0, 2.0]), [1, 2], 0) == (1, None)
    records = []
    for i in range(3):
        a = data.make(20 + i, "standard", "G", False, 0)
        a.update(split="dev" if i < 2 else "test", pair=i)
        v = torch.zeros(5, 3, 20)
        v[:, :, data.TASK.index(a["letter"])] = -1
        v[:, :, data.TASK.index(a["refs"][0][1])] = 1
        records.append((a, v))
    out = []
    lens.evaluate(
        records,
        data.TASK,
        {"task": list(range(20))},
        {"identity": out.append, "structure": lambda r: None},
    )
    assert len(out) == 10 and all(r["old_rank"] == r["new_rank"] == 1 for r in out)
