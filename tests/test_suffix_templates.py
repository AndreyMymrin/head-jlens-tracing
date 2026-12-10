import torch
from head_jlens_tracing.datasets.boxes import generate,questions
from head_jlens_tracing.experiments.pipeline import rows
from head_jlens_tracing.experiments.suffix_templates import template,swaps
from head_jlens_tracing.experiments.value_positions import stimulus

def test_endpoints_and_independent_factors(tmp_path):
    generate(dict(seed=14327,families_per_split=dict(train=1,validation=1,test=1)),tmp_path/"d")
    text=lambda seg:"".join(s for s,_ in seg)
    for scene in rows(tmp_path/"d/test.jsonl"):
        for person in ("Alice","Bob"):
            old=next(q["prompt"] for q in questions(scene) if q["kind"]=="two_hop" and q["person"]==person)
            assert text(template(scene,person,(0,0,0)))==old.replace("this scenario.","this scenario. Answer with one word.")
            assert text(template(scene,person,(1,1,1)))==text(stimulus(scene,person))
            for frame in (0,1):
                a=template(scene,person,(frame,0,0))
                b=template(scene,person,(frame,1,0))
                c=template(scene,person,(frame,0,1))
                assert a[:-3]==b[:-3] and a[-3:]==c[-3:]
                assert sorted(a[:-3])==sorted(c[:-3])

def test_complementary_value_swaps():
    a=torch.arange(12).reshape(4,3)
    b=a+20
    r,i=swaps(a,b,[1,2])
    assert torch.equal(r[[1,2]],a[[1,2]]) and torch.equal(i[[1,2]],b[[1,2]])
    assert torch.equal(r[[0,3]],b[[0,3]]) and torch.equal(i[[0,3]],a[[0,3]])
