import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from head_jlens_tracing.jlens.fit_9b import guard_identity, validate_corpus, load_artifact, digest
from head_jlens_tracing.jlens.audit_9b import preflight, local_gradients, perturb, pooled_forward
from head_jlens_tracing.jlens.merlo.config import LensSpec
from head_jlens_tracing.jlens.merlo.jacobian import jacobian_for_prompt
from head_jlens_tracing.jlens.merlo.fit import fit


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(4,4,bias=False)
        self.post_attention_layernorm = nn.Identity()
        self.mlp = nn.Linear(4,4,bias=False)

    def forward(self,x):
        z = x.cumsum(dim=1)/20
        middle = x+self.self_attn.o_proj(z)
        return middle+self.mlp(self.post_attention_layernorm(middle))*.1


class Toy:
    def __init__(self):
        torch.manual_seed(9)
        self.layers = nn.ModuleList([Block(),Block()]).requires_grad_(False)
        self.n_layers = 2
        self.d_model = 4
        self.base = torch.randn(1,20,4)

    def encode(self,text,max_length=128):
        return torch.zeros(1,20,dtype=torch.long)

    def forward(self,ids):
        x = self.base.expand(ids.shape[0],-1,-1).clone()
        for block in self.layers:
            x = block(x)
        return x


def spec():
    return LensSpec("toy","toy","",2,4,2,2,0)


def test_chain_rule_and_directional_derivatives(tmp_path):
    model = Toy()
    preflight(model,spec(),"text",tmp_path)
    ids = model.encode("text")
    cotangent = torch.tensor([.1,.2,.3,.4])
    direction = torch.tensor([.5,-.3])
    for mode,position in (("pooled",17),("last",19)):
        _,grad = local_gradients(model,ids,[0,1],cotangent,target_mode=mode)
        observed = (perturb(model,ids,0,position,slice(0,2),direction,.01,mode)-
                    perturb(model,ids,0,position,slice(0,2),direction,-.01,mode))/.02
        exact = grad["zin",0][0,position,:2].dot(direction)
        torch.testing.assert_close(observed.dot(cotangent),exact,atol=2e-5,rtol=2e-3)
    # The estimator excludes the last source position: a last-position intervention
    # cannot change a pooled target ending at the penultimate position.
    a = perturb(model,ids,0,19,slice(0,2),direction,.1,"pooled")
    b = perturb(model,ids,0,19,slice(0,2),direction,-.1,"pooled")
    torch.testing.assert_close(a,b)
    assert not model.layers[0].self_attn.o_proj._forward_pre_hooks


def test_estimator_matches_pooled_intervention_and_batching(tmp_path):
    model = Toy()
    kwargs = dict(anchors=[("zin",0),("zin",1)],d_source=4,max_seq_len=128,skip_first=16)
    matrices,_,valid = jacobian_for_prompt(model,"text",dim_batch=2,**kwargs)
    other,_,_ = jacobian_for_prompt(model,"text",dim_batch=1,**kwargs)
    assert valid == 3
    torch.testing.assert_close(matrices["zin",0],other["zin",0])
    vector = torch.tensor([.4,-.2,.1,.3])
    def run(eps):
        def hook(module,args):
            value=args[0].clone()
            value[:,16:-1] += eps*vector/valid
            return (value,)
        h=model.layers[0].self_attn.o_proj.register_forward_pre_hook(hook)
        try:
            return pooled_forward(model,model.encode("text"))
        finally:
            h.remove()
    observed=(run(.02)-run(-.02))/.04
    torch.testing.assert_close(matrices["zin",0]@vector,observed,atol=3e-5,rtol=3e-3)
    ckpt=tmp_path/"fit.pt"
    first=fit(model,["one"],dim_batch=2,checkpoint_path=ckpt,**kwargs)
    resumed=fit(model,["one","two"],dim_batch=1,checkpoint_path=ckpt,**kwargs)
    assert first.n_done==1 and resumed.n_done==2
    torch.testing.assert_close(first.jacobians["zin",0],resumed.jacobians["zin",0])


def test_resume_identity_and_corpus_overlap(tmp_path):
    identity={"revision":"pinned","corpus":"abc"}
    guard_identity(tmp_path,identity,False)
    guard_identity(tmp_path,identity,True)
    with pytest.raises(ValueError,match="Resume identity"):
        guard_identity(tmp_path,{**identity,"revision":"changed"},True)
    with pytest.raises(ValueError,match="Run exists"):
        guard_identity(tmp_path,identity,False)
    with pytest.raises(ValueError,match="overlap"):
        validate_corpus(dict(train=["a"*600],validation=["a"*600],preflight=["b"*600]))


def test_artifact_checks_checkpoint_and_bytes(tmp_path,monkeypatch):
    from jlens import JacobianLens
    from head_jlens_tracing.jlens import fit_9b
    monkeypatch.setitem(fit_9b.LENSES,fit_9b.PROFILE,spec())
    p=tmp_path/"head_jlens.pt"
    JacobianLens({0:torch.eye(4),1:torch.eye(4)},n_prompts=2,d_model=4).save(str(p))
    meta=dict(profile=fit_9b.PROFILE,revision=fit_9b.REVISION,n_prompts=2,sha256=digest(p))
    p.with_suffix(".json").write_text(json.dumps(meta))
    assert load_artifact(p).n_prompts==2
    with pytest.raises(ValueError,match="checkpoint"):
        load_artifact(p,expected_revision="different")
    with p.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError,match="checksum"):
        load_artifact(p)


def test_audit_writes_all_items_and_resumes_identically(tmp_path,monkeypatch):
    from jlens import JacobianLens
    from head_jlens_tracing.jlens import audit_9b
    model=Toy()
    audit_spec=LensSpec("toy","toy","",2,4,4,1,0)
    matrices,_,_=jacobian_for_prompt(model,"text",anchors=[("zin",0),("zin",1)],d_source=4,dim_batch=2)
    lens=JacobianLens({l:j for (_,l),j in matrices.items()},n_prompts=1,d_model=4)
    monkeypatch.setattr(audit_9b,"validation_texts",lambda model,natural:[("corpus",0,model.encode("text"))])
    audit_9b.evaluate(model,audit_spec,lens,["text"],tmp_path)
    original=(tmp_path/"validation.json").read_bytes()
    records=json.loads(original)
    assert len(records)==16
    assert {r["target_mode"] for r in records}=={"pooled","last"}
    assert all(r["fd_norm"]>0 for r in records)
    audit_9b.evaluate(model,audit_spec,lens,["text"],tmp_path)
    assert (tmp_path/"validation.json").read_bytes()==original
    assert len(list((tmp_path/"validation_items").glob("*.json")))==16
