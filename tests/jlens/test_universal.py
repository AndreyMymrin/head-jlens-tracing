import torch
from torch import nn
from head_jlens_tracing.jlens.universal import structural, estimate


class Block(nn.Module):
    def __init__(self,delta):
        super().__init__()
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(8,4,bias=False)
        if delta:
            self.linear_attn = nn.Module()
            self.linear_attn.out_proj = nn.Linear(4,4,bias=False)
        else:
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(4,4,bias=False)

    def forward(self,x):
        z = self.input_layernorm(x).cumsum(1)/20
        proj = self.linear_attn.out_proj if hasattr(self,"linear_attn") else self.self_attn.o_proj
        mid = x+proj(z)
        v = self.post_attention_layernorm(mid)
        return mid+self.mlp.down_proj(torch.cat([v,v.square()],-1))


class Model:
    n_layers = 2
    d_model = 4

    def __init__(self):
        self.layers = nn.ModuleList([Block(True),Block(False)]).requires_grad_(False)

    def forward(self,ids):
        x = torch.nn.functional.one_hot(ids%4,4).float()
        for layer in self.layers:
            x = layer(x)
        return x


def test_mixed_anchors_and_independent_vjps():
    torch.manual_seed(3)
    model = Model()
    ids = torch.arange(20)[None]
    rows = structural(model,ids,dict(delta=1,attention=2))
    assert [r["heads"] for r in rows]==[4,2] and all(r["passed"] for r in rows)
    u = torch.randn(5,4)
    prompts = [ids,ids[:,:19]]
    full = estimate(model,prompts,None,3)
    projected = estimate(model,prompts,u,2)
    assert set(full)=={("A",0),("B",0),("A",1)}
    for k in full:
        torch.testing.assert_close(projected[k],u @ full[k])
    # Independent finite difference at the first mixer residual.
    direction = torch.randn(4)
    def shifted(eps):
        def patch(module,args):
            x = args[0].clone()
            x[:,16:-1] += eps*direction/3
            return (x,)
        # Perturb the actual residual by adding to the mixer write.
        handle = model.layers[0].linear_attn.out_proj.register_forward_hook(
            lambda module,args,out:patch(module,(out,))[0])
        try:
            return model.forward(ids)[0,16:-1].sum(0)
        finally:
            handle.remove()
    observed = (shifted(.01)-shifted(-.01))/.02
    torch.testing.assert_close(estimate(model,[ids],None,2)["A",0]@direction,
                               observed,atol=1e-4,rtol=1e-3)
