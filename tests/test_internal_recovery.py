from types import SimpleNamespace
import torch
from torch import nn
from head_jlens_tracing.jlens.internal import axes, evaluate, select, plan, MODES


def test_axes_and_controls():
    g = torch.randn(4,12,16)
    a = axes(g,1,[2,3])
    assert (a[:,:,1]*a[:,:,2]).sum(-1).abs().max()<1e-5
    records = [{m:{(25,h):[h,0,0,h+1] for h in range(32)} for m in MODES}]
    for d in select(records).values():
        assert d["heads"]==[(25,31),(25,30),(25,29)]
        for group in d["controls"]:
            assert len(set(group))==3
            assert set(group).isdisjoint(d["heads"])


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(64,64,bias=False)
        self.mlp = nn.Linear(64,64,bias=False)

    def forward(self,x):
        z = x+.1*self.self_attn.o_proj(x)
        return z+.1*self.mlp(z)


def test_internal_hook_isolation():
    torch.manual_seed(7)
    layers = nn.ModuleList(Block() for _ in range(32))
    def generate(x,**kw):
        v = torch.ones(*x.shape,64)
        for block in layers:
            v = block(v)
        return SimpleNamespace(logits=[v[:,-1]],sequences=x)
    model = SimpleNamespace(layers=layers,generate=generate)
    session = SimpleNamespace(model=model,tok=SimpleNamespace(eos_token_id=1,batch_decode=lambda *a,**k:[]))
    maps = {l:(torch.randn(32,12,2),torch.randn(12,64)) for l in range(20,32)}
    args = model,session,maps,torch.ones(1,4,dtype=torch.long),0,[1,2]
    _,_,obs,_ = evaluate(*args,plan())
    assert all(25<=l<=30 for l,h in obs["swap"])
    cfg = plan(select([obs]))
    _,logits,_,path = evaluate(*args,cfg)
    assert len(logits)==len(cfg)
    for k in ("zero","swap"):
        torch.testing.assert_close(torch.tensor(path[list(cfg).index(k)]),
                                   torch.tensor(path[list(cfg).index(k+"_restore14")]),atol=1e-6,rtol=0)
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in layers.modules())
