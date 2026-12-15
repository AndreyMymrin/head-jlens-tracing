from types import SimpleNamespace
import torch
from torch import nn
from head_jlens_tracing.jlens import pathways as p


def test_plane_and_swap():
    torch.manual_seed(7)
    z = torch.randn(4,8)
    g = torch.randn(4,2,8)
    edits = p.directions(z,g,torch.randn_like(z))
    assert torch.allclose(edits["plane"]+edits["remainder"],edits["full"],atol=1e-5)
    for k in ("remainder","random"):
        assert (g@edits[k][...,None]).abs().max()<1e-4
    torch.testing.assert_close(edits["plane"].norm(dim=-1),edits["random"].norm(dim=-1))
    assert torch.equal(p.flip(p.flip(z)),z)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(36,36,bias=False)
        self.post_attention_layernorm = nn.Identity()
        self.mlp = nn.Linear(36,36,bias=False)

    def forward(self,x):
        a = self.post_attention_layernorm(x+self.self_attn.o_proj(x)*1.0)
        return a+self.mlp(a)


def test_patches_and_generation():
    torch.manual_seed(8)
    layers = [Block() for _ in range(32)]
    for block in layers:
        for param in block.parameters():
            param.data.mul_(0.1)
    def forward(ids):
        x = torch.nn.functional.one_hot(ids,36).float()
        for layer in layers:
            x = layer(x)
        return x
    def generate(ids,**kwargs):
        return SimpleNamespace(sequences=ids,logits=[forward(ids)[:,-1]])
    model = SimpleNamespace(layers=layers,forward=forward)
    s = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(norm=nn.Identity()),
        lm_head=nn.Identity(),generate=generate),tok=SimpleNamespace(eos_token_id=1,
        batch_decode=lambda x,**kwargs:["red"]*len(x)))
    mats = {(k,i):torch.randn(256,36) for k in "AB" for i in range(32)}
    maps,sites = p.prepare(model,dict(attention=2),mats,mats["B",31])
    pairs = torch.tensor([[[0,1],[2,3],[4,5]]]*4)
    case = (torch.arange(12).reshape(4,3),[1,2],pairs,[[1],[2]])
    for stage,plan in p.schedules().items():
        if stage=="positive":
            records = p.positive(model,s,case,maps,mats,plan,dict(colors=["red","blue"]),torch.Generator())
            assert len(records)==24
        else:
            r = p.run_patches(model,s,case,maps,{h:(h[0],3) for h in p.HEADS},
                plan[:6],stage,{h:torch.rand(4,2) for h in p.SWEEPS})
            assert r["change"].shape==(6,4)
            if stage=="bypass":
                assert r["roundoff"].max()<1e-4
            else:
                assert r["metrics"].shape==(6,4,2,len(sites),5)
