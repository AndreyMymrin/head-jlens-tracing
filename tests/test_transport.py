import torch
from head_jlens_tracing.jlens import transport as t, transport_data as td


def test_panels():
    rows=td.dataset()
    assert len(rows)==96
    for a,b in td.pairs(rows):
        assert a["split"]==b["split"] and a["rel"]==b["rel"]
        assert a["answer"][0]!=b["answer"][0] and a["country"]!=b["country"]
        a["ok"]=b["ok"]=True
    rows[0]["ok"]=False
    assert td.gate(rows)[0]["capital"]["passed"]
    rows[1]["ok"]=False
    stats,jobs=td.gate(rows)
    assert not stats["capital"]["passed"] and len(jobs)==80


def test_scale_and_split():
    v,f=t.scale(torch.tensor([0.,2.]),torch.tensor([4.,0.]))
    assert f==2 and v.tolist()==[0,4]
    assert t.scale(v,v*10)[0].norm()==32
    groups=dict(top=torch.arange(128),weight=torch.arange(128,256))
    z=t.subsets(groups,torch.arange(256)<29)
    assert len(z["weight_29"])==29 and len(z["other"])==99
    assert set(z["content"].tolist()).isdisjoint(z["other"].tolist())


def test_study(monkeypatch):
    from types import SimpleNamespace as NS
    m=t.m
    w=torch.randn(4,256)
    model=NS(layers={23:NS(mlp=NS(down_proj=NS(weight=w)))})
    s=NS(tok=NS(encode=lambda x,**kw:[ord(x)]))
    bank={k:torch.randn(3,4,32,4) for k in t.sg.KEYS}
    clean={k:torch.randn(1,1,32,4) for k in bank}
    monkeypatch.setattr(m,"forward",lambda *a:(None,None,clean))
    monkeypatch.setattr(m,"tap",lambda *a:(None,dict(input=torch.randn(18,4),neurons=torch.randn(18,256))))
    monkeypatch.setattr(m,"gate_value",lambda model,x:x)
    monkeypatch.setattr(m,"evaluate",lambda *a:a[8].extend(a[7]))
    groups={k:torch.arange(128,256) for k in ("activation","change","weight","gradient","random0","random1","random2")}
    groups["top"]=torch.arange(128)
    groups.update(t.subsets(groups,torch.arange(256)<29))
    p,d,a=[],[],[]
    t.study(model,s,{},dict(rel="toy",country="c",answer="a",ids=[1]),dict(rel="toy",country="d",answer="b"),bank,
            list("abcd"),groups,(p,d,a.append))
    assert (len(p),len(d),len(a))==(109,60,13)
    for mode in ["exclude","replay","alone"]:
        v={r["group"]:g for r,_,g in p if r["mode"]==mode}
        assert torch.allclose(v["top"]-v["zero"],v["content"]+v["other"]-2*v["zero"],atol=1e-4)
