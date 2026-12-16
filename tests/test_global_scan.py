from types import SimpleNamespace
import torch
from torch import nn
from head_jlens_tracing.jlens.global_scan import scenes, donors, scan_batch, components, fit, mixer


def test_panels():
    rows = scenes()
    assert len(rows)==60 and len(set(r["labels"][1] for r in rows))==60
    for i,r in enumerate(rows):
        r.update(lengths=[10,20,30],initial=[i]*3,ok=[True]*3)
    rows[0]["ok"][0] = False
    rows[1]["lengths"][0] += 1
    pairs = donors(rows)
    assert len(pairs)==58 and not {0,1}.intersection(pairs.values())
    assert all(rows[i]["split"]==rows[j]["split"] for i,j in pairs.items())


class Block(nn.Module):
    def __init__(self,l):
        super().__init__()
        self.post_attention_layernorm = nn.Identity()
        self.mlp = nn.Linear(32,32,bias=False)
        if l%4==3:
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(32,32,bias=False)
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.out_proj = nn.Linear(32,32,bias=False)

    def forward(self,x):
        p,_ = mixer(self)
        z = x+.1*p(x)
        return z+.1*self.mlp(self.post_attention_layernorm(z))


def test_global_batch():
    layers = nn.ModuleList(Block(l) for l in range(32))
    def forward(input_ids,**kwargs):
        v = torch.ones(*input_ids.shape,32)
        for block in layers:
            v = block(v)
        return SimpleNamespace(logits=v)
    maps = {(l,k):torch.ones(3,4,1 if k=="m" else (16 if l%4==3 else 32),1)
            for l in range(32) for k in ("h","m")}
    assert len(components(maps))==928
    x = torch.ones(3,5,dtype=torch.long)
    edits = {(0,"h"):torch.zeros(4,5,32,1),(31,"m"):torch.zeros(4,5,1,32)}
    axes = {(0,"h"):([0],torch.ones(3,1,1)),(0,"b"):torch.ones(3,32)}
    v,top = scan_batch(SimpleNamespace(layers=layers),SimpleNamespace(model=forward),x,
                       [(0,"h",0,0),(31,"m",0,1)],edits,axes,[0,1])
    assert v.shape==(3,7) and v[0,1]==0 and v[1,1]==1
    torch.testing.assert_close(v[1,1:],v[2,1:])
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in layers.modules())
