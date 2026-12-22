"""CPU-only crossed study checks with real PyTorch hooks."""
from types import SimpleNamespace
import json

import numpy as np
import torch
from torch import nn

from head_jlens_tracing.jlens import crossed as study
from head_jlens_tracing.jlens.crossed_data import prompts, gate, select, correct, tokenize
from head_jlens_tracing.jlens.crossed_fit import vocabulary, atlas, fit_chunk
from head_jlens_tracing.jlens.citybench import rfit
from head_jlens_tracing.jlens.crossed_patch import decompose, align, forward, downstream, senders
from head_jlens_tracing.jlens.crossed_response import discover, scan, screen, restore
from head_jlens_tracing.jlens.global_scan import components


def test_factorial_gate():
    rows = prompts()
    assert len(vocabulary(rows))==512
    assert correct("Euro.","Euro") and not correct("Euro or Yen","Euro")
    for r in rows:
        r.update(ok=True,groups={"entity":[1]})
    jobs = select(rows,gate(rows))
    assert {j["tag"] for j in jobs}=={"same","within","relation","changed","cross","explicit"}
    for j in jobs:
        a,b = rows[j["source"]],rows[j["donor"]]
        assert a["split"]==b["split"]
        if j["tag"] in ("explicit","cross"):
            assert len({a["answer"],b["answer"],j["target"]})==3
            assert b["answers"][a["rel"]]==j["target"]
    for r in rows:
        r["ok"] = False
    assert not select(rows,gate(rows))


def test_decomposition():
    z,y = torch.randn(2,7,32)
    axes = torch.randn(3,2,32)
    edits,info = decompose(z,y,axes,71)
    assert torch.allclose(edits["joint"]+edits["remainder"],y-z,atol=1e-5)
    assert torch.allclose(edits["random"].norm(dim=1),edits["full"].norm(dim=1))
    assert torch.allclose(edits["country_random"].norm(dim=1),edits["country"].norm(dim=1))
    assert (edits["unique_country"]@axes[0].T).abs().max()<1e-4
    assert info["unique_rank"]==2
    assert downstream((1,"h",1),(1,"m",0))
    assert not downstream((1,"h",1),(1,"h",2))
    assert len(set(senders()))==len(senders())


def test_permutation_and_mask():
    x = np.zeros((20,4))
    x[:,0] = 1
    x[:,1] = -1
    x[:,2] = 9
    x[::2,3] = 1
    found = discover(x,np.array([True,True,False,True]))
    assert {r["index"] for r in found}=={0,1}


class Tokenizer:
    eos_token_id = 0

    def encode(self,text,**kwargs):
        return [ord(text[0])%64]

    def __call__(self,text,**kwargs):
        if kwargs.get("return_offsets_mapping"):
            return SimpleNamespace(input_ids=list(range(len(text))),
                                   offset_mapping=[(i,i+1) for i in range(len(text))])
        return SimpleNamespace(input_ids=torch.arange(len(text))[None])

    def batch_decode(self,seq,**kwargs):
        return ["example"]*len(seq)


def test_span_alignment():
    a,b = prompts()[0],prompts()[-1]
    for r in (a,b):
        tokenize(Tokenizer(),"completion",r)
    assert align(a,a)==a["ids"]
    assert align(a,b)[a["groups"]["entity"][-1]]==b["groups"]["entity"][-1]


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Linear(32,32,bias=False)
        self.act_fn = nn.SiLU()

    def forward(self,x):
        return self.down_proj(self.act_fn(x))*.02


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = MLP()
        self.input_layernorm = nn.LayerNorm(32)
        self.post_attention_layernorm = nn.LayerNorm(32)
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(32,32,bias=False)

    def forward(self,x):
        z = self.input_layernorm(x)
        a = x+self.self_attn.o_proj(z*.02)
        return a+self.mlp(self.post_attention_layernorm(a))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(32))
        self.embedding = nn.Embedding(64,32)
        self.lm_head = nn.Linear(32,64)

    def forward(self,input_ids,**kwargs):
        x = self.embedding(input_ids)
        for block in self.layers:
            x = block(x)
        return SimpleNamespace(logits=self.lm_head(x))

    def generate(self,ids,**kwargs):
        logits = self(ids).logits[:,-1]
        self(ids[:,-1:])
        return SimpleNamespace(logits=[logits],sequences=ids)


def test_tiny_pipeline(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    torch.manual_seed(13)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = Toy().requires_grad_(False)
        s = SimpleNamespace(model=model,tok=Tokenizer())
        x = torch.arange(49)[None]
        u = torch.randn(8,32)
        # Toy projection layout is reshaped into the same 928 site indices below.
        bank = fit_chunk(model,[x]*4,u,dict(attention=1),4)
        for l in range(3,32,4):
            bank[l,"h"] = bank[l,"h"].reshape(3,8,16,2)
        bank["R"] = rfit(model,[x]*4,u,batch=4)
        bank["Jpp"] = bank["R"]
        assert atlas(model,x,bank,[0,1])["J"]["target"].shape==(31,49,2)
        sites = components({k:v for k,v in bank.items() if isinstance(k,tuple)})
        assert len(sites)==928
        rows = [dict(id=i,entity=q,country=c,answer=a,rel="capital",ids=[1,2+i,4+i],
                 groups=dict(entity=[1],relation=[0],final=[2],chat_suffix=[2],other=[],
                             punctuation=[],question_suffix=[]))
                for i,(q,c,a) in enumerate([("Hamburg","Germany","Berlin"),("Lyon","France","Paris")])]
        words = ["Hamburg","Lyon","Germany","France","Berlin","Paris","other","word"]
        job = dict(source=0,donor=1,target="Paris",split="dev")
        out = []
        study.evaluate(model,s,words,bank,rows,job,4,"decompose",out.append)
        study.evaluate(model,s,words,bank,rows,job,4,"transfer",out.append)
        assert len(out)==44+75
        path = scan(model,s,bank,words,rows,job,sites,4,tmp_path)
        edges = screen([path],sites,tmp_path)
        assert all(r["exploratory"] for r in edges)
        records = []
        restore(model,s,bank,words,rows,job,sites,4,edges[:1],records.append)
        assert records and all(r["exploratory"] for r in records)
        json.dumps(records+out,allow_nan=False)
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    finally:
        torch.set_num_threads(old)


def test_portable_report(tmp_path):
    import runpy
    from pathlib import Path
    script = Path(__file__).resolve().parents[1]/"scripts/runpod/report_crossed.py"
    root = tmp_path/"run"
    root.mkdir()
    (root/"status.json").write_text('{"status":"crossed_complete"}')
    (root/"design.json").write_text('{"atlas_ids":[1],"primary":[1]}')
    for f in ["atlas_1.pt","response_1.pt","crossed_maps.pt"]:
        (root/f).write_bytes(b"test")
    row = dict(split="test",order="relation_first",rel="capital",tag="cross",site=[2,"m",0],
               edit="full",mask="entity",rival="Paris",target="Paris",target_hit=True,
               donor_hit=False,source_hit=False,clean_ok=True,kl=1,delta=2,norm=4,applied=4,
               receiver=None,mode="full",sender=None,exploratory=True,removed=3,
               patched=4,clean=1,repaired=1)
    for k in ("decompose","transfer","restoration"):
        (root/(k+".jsonl")).write_text(json.dumps(row)+"\n")
    runpy.run_path(str(script))["package"](root)
    assert (tmp_path/"run-results.zip").exists()
    assert (tmp_path/"run-atlas.zip").exists()
