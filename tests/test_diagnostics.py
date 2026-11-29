import numpy as np
import pandas as pd
import pytest

from cyclediag.diagnostics import diagnose
from cyclediag.simulation import simulate_cycle_panel, between_cycle_variance_share


def test_diagnose_returns_per_cycle_and_labeled_pooled_row():
    panel = simulate_cycle_panel(n_rep=1, n_cycles=4, cycle_length=80, seed=44)
    x = panel[0].reshape(-1)
    meta = pd.DataFrame({"cycle":np.repeat(np.arange(4),80),"phase":["sampling"]*320})
    result = diagnose(x, meta)
    assert result.shape[0] == 5
    assert result["scope"].tolist() == ["per_cycle"]*4+["pooled"]
    assert result.loc[4,"n"] == 320
    assert "pseudo-ESS" in result.loc[4,"warning"]


def test_diagnose_without_metadata():
    x = np.random.default_rng(24).normal(size=200)
    result = diagnose(x)
    assert len(result)==1 and result.iloc[0]["scope"] == "full_trace"
    assert np.isfinite(result.iloc[0]["ess"])


def test_shifts_do_not_change_within_cycle_ess():
    from cyclediag.ess import ess_geyer
    panel = simulate_cycle_panel(n_rep=1, n_cycles=4, cycle_length=200, phi=0.3, seed=55)[0]
    centers = np.array([-3.0,-1.0,1.0,3.0])
    a = [ess_geyer(x) for x in panel]
    b = [ess_geyer(x + centers[i]) for i,x in enumerate(panel)]
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)


def test_total_variance_decomposition():
    panel = simulate_cycle_panel(n_rep=1, n_cycles=4, cycle_length=60, seed=5)[0]
    shifted=panel+np.array([-3,-1,1,3])[:,None]
    frac,within,between,total=between_cycle_variance_share(shifted)
    assert total == pytest.approx(within+between)
    assert frac == pytest.approx(between/total)
    assert frac > 0
