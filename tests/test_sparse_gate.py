import json
import torch
from head_jlens_tracing.jlens import sparse_gate as sg


def test_pursuit():
    s=torch.tensor([[.6,.8],[-1.,0.]])
    assert torch.allclose(sg.pursuit(s,torch.eye(2)),torch.tensor([1.,0.]))


def test_groups():
    ids=torch.tensor([0,2])
    groups=sg.controls({"a":torch.arange(7.)},ids)
    for k,v in groups.items():
        assert len(set(v.tolist()))==2
        if k!="top":
            assert not set(v.tolist()).intersection(ids.tolist())


def test_signed_dose(tmp_path):
    z=torch.tensor([[2.,3.,1.]])
    y=torch.tensor([[3.,2.,0.]])
    d=sg.directions(z,y,torch.eye(3)[:2],4)
    assert torch.allclose(z+d["natural"],y)
    assert torch.allclose(z+d["source"],torch.tensor([[0.,3.,1.]]))
    assert d["orthogonal"][0,:2].abs().max()<1e-5
    with (tmp_path/"dose.jsonl").open("w") as f:
        for split in ("dev","test"):
            for a in sg.DOSES:
                r=dict(alpha=a,mode="source",split=split,rel="capital",scores=[[0,a]]*4,
                       gate=a,delta=2*a+abs(a))
                print(json.dumps(r),file=f)
    sg.fit_report(tmp_path)
    result=json.loads((tmp_path/"fits.json").read_text())["fits"]["source_test_capital"]
    assert result["piecewise_all"]["rmse"][-1]<1e-6
    assert result["linear_all"]["rmse"][-1]>.5
