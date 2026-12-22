import torch
from head_jlens_tracing.jlens.value_audit import decompose, chunks, conditions, N


def test_value_sum_and_gate():
    torch.manual_seed(7)
    q,k,v,g = torch.randn(2,8),torch.randn(2,12,8),torch.randn(2,12,8),torch.randn(2,8)
    scores,w,p,r = decompose(q,k,v,g,0.5)
    assert torch.allclose(p.sum(0),r["v"],atol=1e-6)
    assert torch.equal(r["sham"],torch.zeros(8))
    assert torch.allclose(w.sum(-1),torch.ones(2))
    assert torch.allclose(r["full"]-r["no_v"],(w[1]@(v[1]-v[0]))*g[1].sigmoid())
    assert all(len(pack)==N for _,pack in chunks(list(enumerate(range(N+1)))))


def test_country_conditions():
    z=torch.tensor([[1.,2.,3.]])
    edits=conditions(z,z+1,z-1,torch.eye(3)[:2],1)
    assert edits["swap"].tolist()==[[2.,1.,3.]]
    assert edits["remove"].tolist()==[[0.,0.,3.]]
    assert torch.allclose((edits["noise"]-z).norm(),(edits["country"]-z).norm())


def test_group_format():
    from head_jlens_tracing.jlens.value_audit import reset_group, OPP
    data={t[:2]:torch.randn(1,2,32,8) for t in OPP}
    assert [t for t,idx,v in reset_group(data,OPP)]==OPP
