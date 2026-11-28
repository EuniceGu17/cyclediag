import numpy as np
import pytest
from cyclediag.legacy import ess_legacy_geweke, ess_legacy_dense

# Frozen deterministic numerical fixtures from the pinned source convention.
def test_legacy_regression_fixture():
    x = np.linspace(-2.0, 3.0, 120) + 0.2*np.sin(np.linspace(0, 5*np.pi, 120))
    assert ess_legacy_geweke(x) == pytest.approx(6.583055558045652)
    assert ess_legacy_dense(x) == pytest.approx(6.583055558045653)


def test_legacy_constant_difference_is_preserved():
    x = np.ones(100)
    # Geweke legacy treats every lag as rho=1, whereas dense treats rho[lag>0]=0.
    assert ess_legacy_geweke(x) == pytest.approx(100 / (1+2*10))
    assert ess_legacy_dense(x) == pytest.approx(100.0)


def test_legacy_different_stopping_rule():
    x = np.random.default_rng(4).standard_normal(120)
    assert ess_legacy_geweke(x) == pytest.approx(120.0)
    assert ess_legacy_dense(x) == pytest.approx(118.8221894571509)
