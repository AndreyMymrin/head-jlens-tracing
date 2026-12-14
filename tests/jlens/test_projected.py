import torch
from head_jlens_tracing.jlens import projected as p


def test_prefix_resume_and_disjoint_halves(tmp_path,monkeypatch):
    monkeypatch.setattr(p,"estimate",lambda model,x,u,b:{("A",0):torch.tensor([[float(x[0])]])})
    p.fit_prefixes(None,list(range(10)),None,1,tmp_path)
    p.fit_prefixes(None,list(range(16)),None,1,tmp_path)
    assert p.load(tmp_path/"n16.pt")["A",0].item()==7.5
    assert p.load(tmp_path/"half0.pt")["A",0].item()==7
    assert p.load(tmp_path/"half1.pt")["A",0].item()==8


def test_oriented_contrasts_and_identity():
    torch.manual_seed(12)
    w=torch.randn(3,2,2,6,4)
    m=torch.randn(3,2,2,4)
    pairs=torch.tensor([[[0,1],[2,3]],[[1,0],[3,2]],[[2,3],[0,1]]])
    cache=([("delta",w,m,None)],pairs)
    u=torch.eye(4)
    r=p.scores(cache,{("A",0):u},u)
    for k,data in (("heads",w),("mlp",m.unsqueeze(-2))):
        for i in range(2):
            expected=[]
            for j,(a,b) in enumerate(pairs[:,i]):
                diff=data[j,1]-data[j,0]
                expected.append(diff[...,b]-diff[...,a])
            torch.testing.assert_close(r[k][i],torch.stack(expected).mean(0))
    assert p.agreement(r["heads"][0,0],r["heads"][0,0])["top5"]==1


def test_site_constraints_and_hook_cleanup():
    sites=[(0,0),(1,0),(28,0)]
    assert p.select({"x":torch.tensor([[4,2,9],[3,1,7]])},sites,2)["x"]==[(0,0,0),(1,0,0)]
    proj=torch.nn.Identity()
    x=torch.zeros(1,3,4)
    with p.edit(proj,1,slice(1,3),torch.ones(2)):
        assert proj(x).sum()==2 and proj(x[:,:1]).sum()==0
    assert proj(x).sum()==0
