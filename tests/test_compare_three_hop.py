import hashlib
from head_jlens_tracing.experiments.compare_three_hop import checksum
from head_jlens_tracing.experiments.three_hop import dataset,gate
from head_jlens_tracing.inference import PROFILES,encode_prompt
import torch

def test_hash_verification_rejects_same_size_corruption(tmp_path):
    p=tmp_path/"file"
    p.write_bytes(b"abcd")
    entry=dict(size=4,sha256=hashlib.sha256(b"abcd").hexdigest(),blob_id=None)
    assert checksum(p,entry)
    p.write_bytes(b"abce")
    assert not checksum(p,entry)
    entry.update(sha256=None,blob_id=hashlib.sha1(b"blob 4\0abce").hexdigest())
    assert checksum(p,entry)

def test_both_profiles_disable_thinking():
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            assert kwargs["enable_thinking"] is False
            return messages[0]["content"]+"<think></think>"
        def __call__(self,*args,**kwargs):
            return {"input_ids":torch.tensor([[1]])}
    for model in ("qwen3-8b","qwen3.5-9b"):
        encode_prompt(Tokenizer(),"test",PROFILES[model][1])

def test_comparison_gate_preserves_pair_semantics(tmp_path,monkeypatch):
    from head_jlens_tracing.experiments import three_hop
    monkeypatch.setattr(three_hop,"inputs",lambda *args: (None,None))
    answers=iter(["red","blue","blue","red"])
    session=type("S",(),{"answer":lambda self,ids:next(answers)})()
    family=dataset()["validation"][0].copy()
    family["colors"]=["red","blue","green","yellow"]
    assert gate(session,[family],tmp_path)
