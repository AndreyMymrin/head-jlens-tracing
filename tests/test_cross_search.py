import torch
from types import SimpleNamespace
from head_jlens_tracing.experiments.cross_search import sites,locate,margins,ranking
from head_jlens_tracing.experiments.transfer import head_scores
from head_jlens_tracing.jlens.merlo.config import LENSES


def test_positions_round_trip_and_template_alignment():
    source={"question_suffix":[4,5,6],"subject":[3]}
    other={"question_suffix":[8,9,10,11,12],"subject":[7]}
    for slot,pos in sites(source):
        assert locate((3,1,*slot),source)==pos
    assert locate((3,1,"question_suffix",1,2),other)==10
    assert ranking({"a":3,"b":10},{"a":2,"b":1},2)==[("a",1.5)]


def test_batched_locker_margin_matches_reference():
    import dataclasses
    spec=dataclasses.replace(LENSES["qwen3.5-4b"],d_model=8,n_heads=2,head_dim=4)
    model=SimpleNamespace(model=SimpleNamespace(norm=torch.nn.RMSNorm(8)),lm_head=torch.nn.Linear(8,12,bias=False))
    lens=SimpleNamespace(jacobians={3:torch.randn(8,8)})
    z=torch.randn(17,8)
    expected=torch.stack([head_scores(model,lens,spec,3,row,[2,7]) for row in z])
    torch.testing.assert_close(margins(SimpleNamespace(model=model),lens,spec,3,z,[2,7]),
                               expected[:,:,1]-expected[:,:,0])
