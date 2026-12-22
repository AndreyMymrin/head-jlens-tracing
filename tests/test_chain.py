import torch
from head_jlens_tracing.jlens import chain as c, chain_data as data


def test_panels():
    rows=data.make_rows()
    assert len(rows)==672
    for a,b in zip(rows[::2],rows[1::2]):
        assert a["country"]!=b["country"] and a["answer"]!=b["answer"]
        assert a["pair"]==b["pair"] and a["rel"]==b["rel"]
        a["ok"]=b["ok"]=True
    stats,jobs=data.qualify(rows)
    assert len(jobs)==280 and len(stats)==14
    dev,test=[{a["country"] for a in rows if a["rel"]=="capital" and a["split"]==k}
              for k in ("dev","test")]
    assert len(dev)==16 and len(test)==80 and not dev&test
    for a in rows[16:32]:
        a["ok"]=False
    assert data.qualify(rows)[0]["capital_test"]["passed"]
    rows[32]["ok"]=False
    assert len(data.qualify(rows)[1])==240


def test_matched():
    g=torch.randn(4,16)
    z=torch.randn(16)
    assert torch.allclose((c.matched(z,g,1.)-z)@(g[1]-g[0]),torch.tensor(1.),atol=1e-5)
    groups=c.quadrants(torch.randn(1000),torch.randn(1000))
    assert len(torch.cat(list(groups.values())).unique())==256


def test_ll():
    logits=torch.randn(4,3,7)
    answers=[[1],[4,2,6]]
    ll=c.likelihood(logits,answers)
    for i in range(4):
        expected=sum(logits[i,j].log_softmax(-1)[v] for j,v in enumerate(answers[i%2]))
        assert torch.allclose(ll[i//2,i%2],expected)
