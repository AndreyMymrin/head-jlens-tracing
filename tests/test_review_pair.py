import torch
from head_jlens_tracing.jlens import review_pair as r


def test_paired_templates():
    rows = r.panel()
    assert len(rows) == 1280
    for a, b in zip(rows[:640], rows[640:]):
        assert a["question"] != b["question"]
        assert (a["world"], a["answer"]) == (b["world"], b["answer"])


def test_restore():
    x = torch.randn(7, 4, 16 * 2 * 4)
    z = r.restore(x, r.MODES, [2, 3]).reshape(7, 4, 16, 2, 4)
    assert torch.equal(z[3, 2:, 4, 0], z[-1, 2:, 4, 0])
    assert torch.equal(z[4, 2:, 4, 1], z[-1, 2:, 4, 1])
    assert torch.equal(z[5, 2:, 4], z[-1, 2:, 4])
    assert torch.equal(z[:3].flatten(2), x[:3])
    assert torch.equal(z[:, :2].flatten(2), x[:, :2])


def test_omega(monkeypatch):
    def capture(model, ids):
        v = torch.zeros(16, 49, 4, requires_grad=True)
        d = {}
        for i in range(32):
            v = v + 1
            d["A", i] = v
        d["B", 31] = v.cumsum(1)
        return d

    monkeypatch.setattr(r, "capture", capture)
    u = torch.randn(2, 4)
    result = r.sample(None, torch.zeros(1, 49), u, 0)
    torch.testing.assert_close(result[0, 0, 0], u)
    torch.testing.assert_close(result[0, 1, 0], 15.5 * u)
    torch.testing.assert_close(result[-1], result[0], atol=1e-5, rtol=1e-5)
