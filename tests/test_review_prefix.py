import torch

from head_jlens_tracing.jlens import review_prefix as p


def test_panel():
    rows = p.panel()
    assert len(rows) == 128 * 14
    for i in range(0, len(rows), 14):
        scene = rows[i : i + 14]
        for r in scene:
            assert f"{r['name']} has locker {r['letter']}." in r["question"]
            assert f"Locker {r['letter']} contains a {r['object']}." in r["question"]
            assert f"The {r['object']} is {r['answer']}." in r["question"]
            if r["p1"]:
                assert r["question"].startswith(r["p2"]) and r["p2"].startswith(r["p1"])
                assert "contains" not in r["p1"]
                assert not any(" is " + c + "." in r["p2"] for c in r["colors"])
        for j in (0, 1):
            assert len({r["p1"] for r in scene[4 + j :: 2]}) == 1
            assert len({r["p2"] for r in scene[4 + j : 12 : 2]}) == 1
            assert len({r["answer"] for r in scene[4 + j : 10 : 2]}) == 3
        assert scene[2]["answer"] == scene[3]["answer"]
        assert scene[10]["answer"] == scene[11]["answer"]
        assert scene[13]["object"] != scene[5]["object"]


def test_mix():
    q, k, v, g = [torch.randn(2, 4, 8) for _ in range(4)]
    mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
    for m in range(16):
        actual = p.mix([q, k, v, g], m, mask, 1.0)
        expected = (
            torch.nn.functional.scaled_dot_product_attention(
                q[m & 1], k[(m >> 1) & 1], v[(m >> 2) & 1], is_causal=True, scale=1.0
            )
            * g[m >> 3]
        )
        torch.testing.assert_close(actual, expected)


def test_random():
    z = torch.randn(5, 32)
    d = torch.randn_like(z)
    v = torch.randn(32)
    a = p.RandomRemoval(v, torch.Generator())
    torch.testing.assert_close(
        (z + d - a.live(z, z + d)).norm(dim=1), p.ax.project(d, v).norm(dim=1)
    )


def test_routing_uses_individual_residuals(monkeypatch):
    from types import SimpleNamespace

    class Attention(torch.nn.Module):
        def forward(self, hidden_states, position_embeddings):
            return hidden_states

    att = Attention()
    rope = (torch.ones(2, 3, 4), torch.zeros(2, 3, 4))
    layer = SimpleNamespace(self_attn=att, input_layernorm=lambda z: 2 * z)
    model = SimpleNamespace(
        layers={15: layer}, forward=lambda ids: att(torch.zeros(2, 3, 4), rope)
    )
    monkeypatch.setattr(p.sr.c.cp, "sequence", lambda row: torch.ones(1, 3))
    rec = [{("input", 15): torch.full((1, 3, 4), i)} for i in (1, 2)]
    x = SimpleNamespace(a={}, b={}, rec=rec, model=model)
    buf, _ = p.capture(x, [15])
    hidden, positions = buf[15]
    assert hidden[:, 0, 0].tolist() == [2, 4]
    torch.testing.assert_close(positions, rope)
