import torch
from head_jlens_tracing.jlens.circuits import projection, plans, apply_edits, pair_ids


def test_projection_and_reversal():
    x = torch.tensor([[2.,3.],[-2.,-3.]])
    u = torch.tensor([1.,0.])
    assert torch.equal(projection(x,u),torch.tensor([[2.,0.],[-2.,0.]]))
    f = dict(lockers="AB",items="CD",colors="EF")
    assert pair_ids(f,1,"ABCDEF")==[[0,1],[3,2],[5,4]]


def test_plan_and_isolation():
    for _,senders,_,restored in plans("trace"):
        assert all(i<j for i,_ in senders for j,_ in restored)
    layer = torch.nn.Identity()
    x = torch.zeros(6,2,4)
    h = apply_edits(layer,[(2,1,slice(1,3),torch.ones(2,2))])
    y = layer(x)
    h.remove()
    assert y.sum()==4 and y[2:4,1,1:3].sum()==4 and not layer(x).any()
