from types import SimpleNamespace
import json
import torch

from head_jlens_tracing.jlens import serial
from test_crossed import Toy, Tokenizer


def test_serial_panel():
    rows = serial.fresh_rows()
    for r in rows:
        r.update(ok=True, groups={"entity":[1]})
    jobs = list(serial.panel(rows, serial.gate(rows)))
    assert {j["tag"] for j in jobs} == {"changed", "same", "within", "cross"}
    keys = {(j["country"], j["rel"], j["order"], j["tag"]) for j in jobs}
    assert len(keys) == len(jobs)
    paired = [j for j in jobs if j["paired"]]
    assert paired and len(paired) == 3*len({(rows[j["source"]]["city"],rows[j["donor"]]["city"],
                                           j["order"]) for j in paired})
    for j in jobs:
        assert j["target"] == rows[j["donor"]]["answers"][j["rel"]]
    for r in rows:
        if r["rel"] == "currency":
            r["ok"] = False
    assert all(j["rel"] != "currency" for j in serial.panel(rows, serial.gate(rows)))


def test_serial_forward(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda:False)
    torch.manual_seed(2212)
    model = Toy().requires_grad_(False)
    s = SimpleNamespace(model=model, tok=Tokenizer())
    words = ["Hamburg","Lyon","Germany","France","Berlin","Paris"]
    rows = [dict(id=i,entity=q,country=c,answer=a,rel="capital",ids=[1,2+i,4+i],
                 groups=dict(entity=[1],relation=[0],final=[2],chat_suffix=[2]))
            for i,(q,c,a) in enumerate(zip(words[:2],words[2:4],words[4:]))]
    bank = {k:torch.randn(3,6,h,32//h) for k,h in zip([(20,"h"),(23,"h"),(26,"m")],[32,16,1])}
    out = []
    serial.assess(model,s,bank,words,rows,dict(source=0,donor=1,target="Paris"),
                  serial.SERIAL+serial.REPLAY,5,out.append)
    json.dumps(out,allow_nan=False)
    d = {r["mode"]:r["result"] for r in out}
    assert len(d) == 17 and d["block_B"]["B_norm"] < 1e-6
    assert d["inject_country_C"]["C_norm"] < 1e-6
    assert d["block_country"]["B_norm"] < 1e-4
    assert abs(d["add_country"]["B_norm"]-d["add_noise"]["B_norm"]) < 1e-4
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
