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
