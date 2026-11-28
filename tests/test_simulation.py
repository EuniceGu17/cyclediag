import numpy as np
import pytest
from cyclediag.simulation import (
    simulate_ar1_batch, ess_ar1_asymptotic, ess_ar1_finite, ess_ar1_mc,
)


def test_ar1_is_reproducible_and_shaped():
    a=simulate_ar1_batch(100,0.5,n_rep=5,seed=88)
    b=simulate_ar1_batch(100,0.5,n_rep=5,seed=88)
    assert a.shape == (5,100)
    np.testing.assert_array_equal(a,b)


def test_lfilter_matches_explicit_recurrence():
    phi=0.7
    n=25
    r=3
    seed=2026
    rng=np.random.default_rng(seed)
    eps=rng.normal(size=(r,n))
    eps[:,0] /= np.sqrt(1-phi**2)
    expected=eps.copy()
    for t in range(1,n):
        expected[:,t]=phi*expected[:,t-1]+eps[:,t]
    np.testing.assert_allclose(
        simulate_ar1_batch(n,phi,n_rep=r,seed=seed),expected,
        rtol=1e-13,atol=1e-13,
    )


def test_finite_reference_simple_checks():
    assert ess_ar1_finite(100,0.0) == pytest.approx(100.0)
    assert ess_ar1_finite(2,0.5) == pytest.approx(2.0/1.5)
    assert ess_ar1_asymptotic(100,0.5) == pytest.approx(100/3)


def test_mc_reference_is_approximate():
    x=simulate_ar1_batch(100,0.0,n_rep=2000,seed=99)
    assert 85.0 < ess_ar1_mc(x,0.0) < 115.0


def test_ar1_parameter_validation():
    with pytest.raises(ValueError):
        simulate_ar1_batch(100,phi=1.0,n_rep=10)
    with pytest.raises(ValueError):
        simulate_ar1_batch(10,phi=0.3,n_rep=0)
