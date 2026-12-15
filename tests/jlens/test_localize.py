import torch
from head_jlens_tracing.jlens import localize as m
from head_jlens_tracing.jlens.parity import edit


def test_source_projection():
    z = torch.randn(7,12,1,16)
    g = torch.randn(7,1,2,16)
    torch.testing.assert_close(m.swap(z,g).squeeze(2),edit(z.squeeze(2),g.squeeze(1),"old"))


def test_plans():
    ranks = {l:list(range(16 if l%4==3 else 32)) for l in m.BAND}
    configs = m.plan(ranks)
    assert sum(m.development(i,j) for i in range(8) for j in range(8) if i!=j)==24
    for n in (1,4,16,40):
        d = configs[f"top{n}"]["heads"]
        assert sum(map(len,d.values()))==n
        for j in range(3):
            assert {k:len(v) for k,v in d.items()}=={
                k:len(v) for k,v in configs[f"random{n}_{j}"]["heads"].items()}


def test_rank():
    v = torch.eye(8)[:,None].expand(-1,4,-1)
    torch.testing.assert_close(m.rank(v),torch.full((4,),2.))
