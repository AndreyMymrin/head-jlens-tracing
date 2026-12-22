import torch
from head_jlens_tracing.jlens import mechanism as m


def test_matched():
    z=torch.tensor([[1.,2.,3.,4.]])
    g=torch.eye(4)
    d=m.matched(z,g[:2],g[2],43)
    for k,v in d.items():
        if k!="sham":
            assert torch.allclose(v.norm(),d["remove"].norm(),atol=1e-5)
    assert torch.allclose((z+d["rotation"]).norm(),z.norm())
    assert m.hit("Washington, D.C.","Washington")


def test_local_state_axes():
    torch.manual_seed(4)
    x=torch.randn(2,5,7,dtype=torch.float64)
    parts=[torch.randn(*shape,dtype=x.dtype) for shape in
           [(2,5),(2,5),(2,7),(2,),(2,),(2,7)]]
    axes=m.unit(torch.randn(4,2,7,dtype=x.dtype))
    with torch.no_grad():
        grad,fd,exact=m.state_axes(x,parts,torch.ones(7),1e-6,axes)
    assert torch.allclose(fd,exact,rtol=1e-5)
    changes=m.state_moves(x.float(),grad.float(),5)
    assert torch.allclose(changes['remove']+changes['only'],x.float(),atol=1e-6)
    assert (grad[:,:2]*changes['remove'][:,None]).sum((-1,-2)).abs().max()<1e-5
    assert torch.allclose((changes['random0']-x.float()).norm(),changes['only'].norm())
