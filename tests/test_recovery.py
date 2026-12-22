import json
from types import SimpleNamespace
import torch
from test_crossed import Toy, Tokenizer
from head_jlens_tracing.jlens import recovery as r
from head_jlens_tracing.jlens.independent import fresh,gate


def test_independent_gate():
    rows=fresh([])
    assert len(rows)==46
    for row in rows:
        row["ok"]=row["rel"]=="capital"
    stats,jobs=gate(rows)
    assert len(jobs)==24 and not stats["continent"]["passed"]
    assert all(rows[j["source"]]["answer"]!=j["target"] for j in jobs)


def test_dose_and_serial(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    s=SimpleNamespace(model=Toy().requires_grad_(False),tok=Tokenizer())
    model=s.model
    axes={t:torch.randn(4,32 if t[1]=="m" else (2 if t[0]==23 else 1))
          for t in [r.B,*r.OPP,(22,"m",0)]}
    x=torch.tensor([[1,2,3]])
    idx=list(range(4))
    ids=[2,3]
    _,_,data=r.forward(model,s,x,[[]]*18,r.KEYS)
    z=r.last(data,r.B)[:1]
    opts=r.conditions(z,z+1,z-1,axes[r.B][:2],45)
    out=[]
    r.dose(model,s,x,dict(answer="Paris"),dict(answer="Berlin"),opts,z,axes,idx,ids,dict(source=1),out.append)
    assert len(out)==144
    edits=[r.replace(r.B,opts[k]) for k in ("remove","zero","country")]
    r.serial(model,s,x,edits,data,axes,idx,ids,dict(source=1),out.append)
    r.bypass(model,s,x,x,data,edits[0],axes,idx,ids,dict(source=1),out.append)
    assert len(out)==144+60+17
    json.dumps(out,allow_nan=False)
