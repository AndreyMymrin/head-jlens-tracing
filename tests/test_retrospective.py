import pytest
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scripts.runpod.retrospective import brs, metrics, predictors, top


def test_ties():
    x = np.array([3.,2.,2.,1.])
    np.testing.assert_allclose(top(x,2),[1,.5,.5,0])
    assert np.isclose(metrics(x,x,2)["rho"],1)
    assert np.isclose(metrics(np.ones(4),x,2)["lift"],1)


def test_bridge_signs():
    v = np.array([-1.,0.,1.])
    a = np.stack([v,-v,v])
    np.testing.assert_allclose(brs(a),3*v/v.std())


def test_rankers_only_use_dev():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(12,3,2,5,11))
    z = rng.normal(size=(12,3,4,11))
    scores = predictors(a[:4],z[:4],2)
    np.testing.assert_allclose(scores["future"],np.abs(a[:4,2,0,1]).mean(0))
    np.testing.assert_allclose(scores["brs_patch"],brs(np.abs(z[:4,:,2]).mean(0)))
    np.testing.assert_allclose(scores["direct_patch"],np.abs(z[:4,2,2]).mean(0))
