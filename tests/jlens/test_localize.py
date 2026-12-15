import torch
from head_jlens_tracing.jlens import localize as m
from head_jlens_tracing.jlens.parity import edit


def test_source_projection():
    z = torch.randn(7,12,1,16)
    g = torch.randn(7,1,2,16)
    torch.testing.assert_close(m.swap(z,g).squeeze(2),edit(z.squeeze(2),g.squeeze(1),"old"))


def test_plans():
    ranks = {l:list(range(16 if l%4==3 else 32)) for l in m.BAND}
    configs = m.plan(ranks)
    assert sum(m.development(i,j) for i in range(8) for j in range(8) if i!=j)==24
    for n in (1,4,16,40):
        d = configs[f"top{n}"]["heads"]
        assert sum(map(len,d.values()))==n
        for j in range(3):
            assert {k:len(v) for k,v in d.items()}=={
                k:len(v) for k,v in configs[f"random{n}_{j}"]["heads"].items()}


def test_rank():
    v = torch.eye(8)[:,None].expand(-1,4,-1)
    torch.testing.assert_close(m.rank(v),torch.full((4,),2.))


def test_norm_controls():
    from contextlib import ExitStack
    from types import SimpleNamespace
    ranks = {l:list(range(16 if l%4==3 else 32)) for l in m.BAND}
    configs = m.subsets(m.plan(ranks))
    assert len(configs)==29
    layers = [SimpleNamespace(self_attn=SimpleNamespace(o_proj=torch.nn.Linear(32,16,bias=False)),
              mlp=torch.nn.Identity()) for _ in range(25)]
    model = SimpleNamespace(layers=layers)
    maps = {l:dict(heads=torch.randn(len(ranks[l]),8,32//len(ranks[l]))) for l in m.BAND}
    batch = [configs[k] for k in ("top4","scaled4_0","noise4_0")]
    with ExitStack() as stack:
        norms = m.install(stack,model,maps,batch,0,[1,2],"cpu")
        for l in batch[0]["layers"]:
            x = torch.randn(2,5,32).repeat(3,1,1)
            layers[l].self_attn.o_proj(x)
            for i in [1,2]:
                torch.testing.assert_close(norms[0,l],norms[i,l])
