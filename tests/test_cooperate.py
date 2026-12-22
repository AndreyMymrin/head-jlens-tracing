from types import SimpleNamespace
import torch
from torch import nn
from test_crossed import Toy
from head_jlens_tracing.jlens.cooperate import (
    B,C,interaction,route,select_sites,union,receivers,components,GROUPS,replace,last,forward)


def test_cooperation():
    assert interaction(torch.tensor([2,5,4,3,1,3])).tolist()==[1,-3]
    sites = [(4,"h",i) for i in range(16)]
    chosen = select_sites({"test":dict(zip(sites,range(16)))},sites)
    assert len(chosen)==10 and len(union(chosen))>10


def test_isolated_routes(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    model = Toy().requires_grad_(False)
    b = model.layers[23]
    att = b.self_attn
    att.q_proj = nn.Linear(32,64)
    att.k_proj = nn.Linear(32,32)
    att.v_proj = nn.Linear(32,32)
    def layer(x):
        z = b.input_layernorm(x)
        q,g = att.q_proj(z).view(*z.shape[:-1],16,2,2).unbind(-2)
        return b.mlp(z)+x+att.o_proj((q+g).flatten(-2)+att.k_proj(z)+att.v_proj(z))
    b.forward = layer
    s = SimpleNamespace(model=model)
    x = torch.tensor([[2,3,4]])
    d = torch.randn(3,32)
    y = route(model,s,x,B,d)
    assert torch.allclose(y["full"]-y["sham"],sum(y[k]-y["sham"] for k in ("q","k","v","gate")),atol=1e-5)
    assert set(route(model,s,x,C,d))=={"full","sham"}
    bank = {}
    for i in range(32):
        h = 16 if i%4==3 else 32
        bank[i,"h"] = torch.randn(3,6,h,32//h)
        bank[i,"m"] = torch.randn(3,6,1,32)
    _,_,clean = forward(model,s,x,[[]],bank)
    out = []
    r = receivers(model,s,x,clean,replace(B,last(clean,B)+1),bank,list(range(6)),
                  components(bank),{k:[2] for k in GROUPS},[1,2],[C],2,out.append)
    assert r["response"].shape==(7,928,3,3) and len(out)==1


def test_cooperation_record(monkeypatch):
    from head_jlens_tracing.jlens import cooperate as study
    monkeypatch.setattr(study, "forward", lambda *args: (torch.tensor([[0.,m] for m in [2,5,1,3]]),None,None))
    record = []
    data = {B[:2]:torch.zeros(1,1,16,2)}
    study.cooperate(None,None,None,data,data,data,[0],[],[(23,"h",1)],1,[0,1],
                    lambda v:record.append(dict(country="France",**v)))
    assert record[0]["country_margin"]==3 and record[0]["interaction"]==1
