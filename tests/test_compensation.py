from types import SimpleNamespace
import torch
from torch import nn
from head_jlens_tracing.jlens.compensation import design, SITES, HEADS, GROUPS, intervention


def test_compensation_controls():
    cfg = design({p:(p[1]+1,p[1]+3) for p in SITES})
    for k in GROUPS:
        ref = sorted(l for l,h in cfg[k]["heads"])
        groups = [cfg[f"{k}_{i}"]["heads"] for i in range(5)]
        assert len(set(groups))==5
        for g in groups:
            assert sorted(l for l,h in g)==ref
            assert not set(g).intersection(HEADS.values())
            assert len(set(g))==len(g)


class Block(nn.Module):
    def __init__(self,l):
        super().__init__()
        self.mlp = nn.Linear(32,32,bias=False)
        if l%4==3:
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(32,32,bias=False)
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.out_proj = nn.Linear(32,32,bias=False)

    def forward(self,x):
        p = self.self_attn.o_proj if hasattr(self,"self_attn") else self.linear_attn.out_proj
        z = x+.2*p(x)
        return z+.1*self.mlp(z)


def test_compensation_nulls():
    torch.manual_seed(101)
    layers = nn.ModuleList(Block(l) for l in range(32))
    def generate(x,**kw):
        v = torch.ones(*x.shape,32)
        for block in layers:
            v = block(v)
        return SimpleNamespace(logits=[v[:,-1]],sequences=x)
    model = SimpleNamespace(layers=layers,generate=generate)
    session = SimpleNamespace(model=model,tok=SimpleNamespace(eos_token_id=1,batch_decode=lambda *a,**k:[]))
    cfg = design({p:(1.,1.) for p in SITES})
    for dose in (0.,1.):
        _,y,obs = intervention(model,session,{"delta":1,"attention":2},torch.ones(1,4,dtype=torch.long),dose,cfg)
        assert set(obs)==set(SITES)
        if dose==0:
            torch.testing.assert_close(y,y[:1].expand_as(y))
        else:
            torch.testing.assert_close(y[1],y[list(cfg).index("FG_earlier")])
            torch.testing.assert_close(y[list(cfg).index("FG_last")],y[list(cfg).index("FG")])
            assert not torch.equal(y[1],y[list(cfg).index("FG")])
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in layers.modules())
