import itertools
import json
from collections import Counter
import torch
from head_jlens_tracing.jlens.omega import VOCAB, contract, masks, cpu_pilot


def test_vocabulary_controls():
    rows=json.loads(VOCAB.read_bytes())["rows"]
    assert Counter(r["group"] for r in rows)==dict(task=20,neighbor=60,category=60,frequency=60,background=56)
    assert len({r["label"] for r in rows})==len({r["token"] for r in rows})==256
    assert {r["reference"] for r in rows if r["label"]=="money"}=={"coin"}
    for group in ("frequency","neighbor"):
        assert Counter(r["reference"] for r in rows if r["group"]==group)==Counter({r["label"]:3 for r in rows[:20]})


def test_expectation_over_all_signs():
    n=5
    signs=torch.tensor(list(itertools.product((-1.,1.),repeat=n)),dtype=torch.double)
    jac=torch.arange(n*n*2,dtype=torch.double).reshape(n,n,2)
    omega=masks(n,"cpu",torch.double)
    vjp=torch.einsum("rq,qpd->rpd",signs,jac)
    expected=torch.einsum("bpq,qpd->bd",omega,jac)/n
    torch.testing.assert_close(contract(vjp,signs,omega),expected)


def test_exact_pilot(tmp_path):
    records,_=cpu_pilot(tmp_path)
    assert max(r["relative"] for r in records if r["method"]=="orthogonal" and r["budget"]==32)<1e-10
