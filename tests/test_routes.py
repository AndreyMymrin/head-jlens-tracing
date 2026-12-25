import torch
from head_jlens_tracing.jlens import routes as r


def test_masks():
    ranks=r.ranking(torch.arange(896.),torch.arange(896.).flip(0))
    assert len(r.SITES)==928
    for name,rank in ranks.items():
        assert sorted(rank)==sorted(r.HEADS)
        assert [int(v.sum()) for v in r.masks(rank)]==[*r.K,880]
        if name.startswith("random"):
            assert [l for l,h in rank]==[l for l,h in ranks["frozen"]]


def test_positions():
    from types import SimpleNamespace
    class Tok:
        def __call__(self,text,**kw):
            return SimpleNamespace(input_ids=list(range(len(text))),
                offset_mapping=[(i,i+1) for i in range(len(text))])
    s=SimpleNamespace(tok=Tok(),style="completion")
    old=r.chain_data.encode_prompt
    try:
        r.chain_data.encode_prompt=lambda tok,q,style:(q+"###",None)
        from head_jlens_tracing.jlens.transfer_map import panel
        for a in panel():
            a["ids"]=list(range(len(a["question"])+3))
            a["groups"]=r.positions(s,a)
            assert all(a["groups"].values())
            assert r.mapped(a,a)==a["ids"]
    finally:
        r.chain_data.encode_prompt=old


def test_selection():
    for src,targets in zip(r.SEND,r.select([torch.rand(5,3,928)])):
        assert all(t[0]>src[0] for t in targets)
        assert any(t[0]==31 for t in targets)
