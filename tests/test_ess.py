import numpy as np
import pytest
from cyclediag.ess import ess_geyer
from cyclediag.simulation import simulate_ar1_batch


def test_geyer_returns_finite_for_example():
    x = simulate_ar1_batch(n=1500, phi=0.75, n_rep=1, seed=12)[0]
    capped = ess_geyer(x, max_lag=int(np.sqrt(len(x))))
    full = ess_geyer(x)
    assert np.isfinite(capped) and capped > 0
    assert np.isfinite(full) and full > 0


def test_constant_ess_is_undefined():
    with pytest.warns(RuntimeWarning):
        assert np.isnan(ess_geyer(np.ones(30)))


def test_short_series_ess_is_undefined():
    with pytest.warns(RuntimeWarning):
        assert np.isnan(ess_geyer(np.arange(8.0)))


def test_bad_lags_are_rejected():
    x = np.arange(30.0)
    for lag in (0,-1,30,1.5):
        with pytest.raises(ValueError):
            ess_geyer(x, max_lag=lag)


def test_shift_invariance():
    x = simulate_ar1_batch(n=2000, phi=0.6, n_rep=1, seed=123)[0]
    assert ess_geyer(x+7.5) == pytest.approx(ess_geyer(x), rel=1e-10)


def test_ar1_ess_trend_is_plausible():
    values = []
    for phi in (0.0, 0.5, 0.9):
        traces = simulate_ar1_batch(n=1500,phi=phi,n_rep=12,seed=99)
        values.append(np.median([ess_geyer(x) for x in traces]))
    assert values[0] > values[1] > values[2]
