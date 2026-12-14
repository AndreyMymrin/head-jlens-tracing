import torch
from head_jlens_tracing.jlens.semantic import sweep, contrasts


def test_future_and_same():
    x = torch.randn(1,34,2,requires_grad=True)
    y = x.cumsum(1)[0,1:33].sum(-1)
    results = list(sweep(y,[x],1,100))
    assert len(results)==10
    _,_,p,d,f = results[0]
    assert torch.all(d==1) and torch.all(f==15.5)
    for _,_,_,a,b in results:
        torch.testing.assert_close(a+b,p)


def test_control_orientation_and_ties():
    x = torch.zeros(1,2,1,1,6)
    targets = torch.tensor([[[0,1],[1,0]]])
    controls = {"neighbor":torch.tensor([[2,3],[4,5]])}
    assert contrasts(x,targets,controls)["rank"].item()==3.5
    x[0,0,0,0] = torch.tensor([-3,3,-1,-1,1,1])
    x[0,1] = -x[0,0]
    out = contrasts(x,targets,controls)
    assert [out[k].item() for k in ("contrast","rank","neighbor")]==[6,1,2]

