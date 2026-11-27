
import numpy as np
import pytest
from scipy.signal import correlate

from cyclediag.acf import acf_direct, acf_fft


@pytest.mark.parametrize(
    "n,max_lag",
    [
        (32, None),
        (256, 10),
        (1024, 50),
        (64, 63),
    ],
)
def test_acf_agrees_with_scipy(n, max_lag):
    """Direct and FFT ACF should match a normalized SciPy reference."""
    x = np.random.default_rng(2026).normal(size=n)

    z = x - x.mean()
    limit = n - 1 if max_lag is None else max_lag

    corr = correlate(
        z, z,
        mode="full",
        method="auto",
    )[n - 1:]

    reference = corr[:limit + 1] / corr[0]

    np.testing.assert_allclose(
        acf_direct(x, max_lag),
        reference,
        atol=1e-10,
        rtol=1e-8,
    )

    np.testing.assert_allclose(
        acf_fft(x, max_lag),
        reference,
        atol=1e-10,
        rtol=1e-8,
    )


@pytest.mark.parametrize(
    "bad_x",
    [
        [1.0],
        [1.0, np.nan],
        [1.0, np.inf],
        [[1, 2], [3, 4]],
    ],
)
def test_invalid_inputs(bad_x):
    """Invalid input should raise ValueError."""
    with pytest.raises(ValueError):
        acf_fft(bad_x)


def test_invalid_lags():
    """Negative, out-of-range, and noninteger lags should be rejected."""
    x = np.arange(10.0)

    for lag in (-1, 10, 1.5):
        with pytest.raises(ValueError):
            acf_direct(x, lag)


def test_constant_trace_is_undefined():
    """Constant traces have undefined normalized ACF."""
    with pytest.warns(RuntimeWarning):
        output = acf_fft(
            np.ones(25),
            max_lag=5,
        )

    assert np.isnan(output).all()
