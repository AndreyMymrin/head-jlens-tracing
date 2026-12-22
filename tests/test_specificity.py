import torch
from head_jlens_tracing.jlens import specificity as sp


def test_axes_and_controls():
    g=torch.eye(8)
    d=torch.arange(8).float()[None]
    v=sp.variants(d,g[:2],g[2:4],123)
    assert torch.allclose(v["country"]+v["remainder"],d)
    assert all(torch.allclose(v[k].norm(),v["country"].norm()) for k in sp.MODES[5:])
    out=sp.readout(d,g,list("abcdefgh"),{"same":["a","a"],"missing":["a",None]})
    assert out["pairs"]=={"same":[0.,0.,0.]}


def test_complete_pair(monkeypatch):
    from test_crossed import Toy, Tokenizer
    from types import SimpleNamespace
    import json
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    model=Toy().requires_grad_(False)
    s=SimpleNamespace(model=model,tok=Tokenizer())
    words=["Hamburg","Lyon","Germany","France","Berlin","Paris"]
    rows=[dict(id=i,city=q,entity=q,country=c,answer=a,answers={"capital":a},ok=True,
               split="dev",rel="capital",ids=[1,2+i,4+i],
               groups=dict(entity=[1],relation=[0],final=[2],chat_suffix=[2]))
          for i,(q,c,a) in enumerate(zip(words[:2],words[2:4],words[4:]))]
    axes={t:torch.randn(6,32 if t[1]=="m" else (2 if t[0]==23 else 1)) for t in sp.SITES}
    monkeypatch.setattr(sp,"capture",lambda *a:(None,None,torch.ones(3,2),
                        dict(full=torch.ones(2),v=torch.ones(2)),{},None))
    outputs=[[],[],[]]
    sp.process(model,s,axes,words,rows,dict(source=0,donor=1,split="dev",target="Paris",rel="capital"),
               *(v.append for v in outputs))
    assert list(map(len,outputs))==[23,15,420]
    json.dumps(outputs,allow_nan=False)
