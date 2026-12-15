from collections import Counter
from types import SimpleNamespace
import torch
from torch import nn

from head_jlens_tracing.jlens.expanded import (
    TOP, SITES, conditions, evaluate, hit, matched, panels, qualify,
)
from head_jlens_tracing.jlens.factual import EXTRA, FACTS


def test_factual_split():
    rows = panels()
    assert len(rows)==156
    for task in {r["task"] for r in rows}:
        dev,test = [{r["concept"] for r in rows if r["task"]==task and r["split"]==p}
                    for p in ("dev","test")]
        assert dev.isdisjoint(test)
        if task in ("country","city"):
            assert (len(dev),len(test))==(20,40)
            assert (dev|test).isdisjoint({r[0] for r in FACTS+EXTRA[:8]})
    assert hit("Bogota.","Bogota") and hit("eight","8")
    assert not hit("18","8")
    toy = {i:dict(ok=i<9,answer=i) for i in range(10)}
    assert qualify(toy)==dict(total=90,passed=72,eligible=True)
    toy[0]["ok"] = False
    assert not qualify(toy)["eligible"]


def test_layer_controls():
    for seed in range(27100,27110):
        group = matched(seed)
        assert set(group)<=set(SITES)-set(TOP)
        assert len(set(group))==16
        assert Counter(l for l,h in group)==Counter(l for l,h in TOP)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(32,32,bias=False)
        self.mlp = nn.Linear(32,32,bias=False)

    def forward(self,x):
        z = x + self.self_attn.o_proj(x)
        return z+self.mlp(z)*.01


def test_cut_path_and_hook_cleanup():
    torch.manual_seed(7)
    layers = nn.ModuleList(Block() for _ in range(32))
    maps = {l:(torch.randn(32,3,1),torch.randn(3,32)) for l in range(32)}
    maps[20][0][4,:,0] = torch.tensor([1.,-1.,-1.])
    def generate(x,**kw):
        v = torch.ones(*x.shape,32)
        for block in layers:
            v = block(v)
        return SimpleNamespace(logits=[v[:,-1]],sequences=x)
    model = SimpleNamespace(layers=layers,generate=generate)
    session = SimpleNamespace(model=model,tok=SimpleNamespace(eos_token_id=1,batch_decode=lambda *a,**k:[]))
    cfg = conditions()
    _,y,signals = evaluate(model,session,maps,torch.ones(1,3,dtype=torch.long),0,[1,2],cfg,True)
    assert torch.equal(y[0],y[list(cfg).index("pathnull")])
    assert not torch.equal(y[0],y[list(cfg).index("pathBC")])
    assert len(signals)==12*33
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in layers.modules())


def test_split_dependencies():
    from head_jlens_tracing.jlens.expanded import chunks
    cfg = conditions()
    for n in (1,2,5):
        used = []
        for keys,skip in chunks(cfg,n):
            assert keys[:2]==["clean","A"]
            assert len(keys)*n<=48
            used.extend(keys[skip:])
        assert Counter(used)==Counter(list(cfg))
