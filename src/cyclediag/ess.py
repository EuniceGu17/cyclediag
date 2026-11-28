"""Single-chain Geyer-style effective sample size estimator.

Conventions:
- Fixed-N centered sample ACF, from acf_fft.
- Complete adjacent lag pairs (rho[0]+rho[1], rho[2]+rho[3], ...).
- Initial positive sequence, followed by initial monotone correction.
- tau = -1 + 2 * sum(accepted, monotone-adjusted pairs).
- No unconditional cap at N; results are invalid (NaN + warning) if tau <= 0.
- Additional max_lag limits which correlations are available, NOT where
  the initial-positive-sequence criterion would necessarily stop.

This is a descriptive single-chain estimator, not a convergence test.
"""
import warnings
import numpy as np
from .acf import acf_fft


def ess_geyer(x, max_lag=None, min_length=20):
    """Estimate ESS from a 1-D trace using paired ACF and monotone adjustment."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if x.size < 2:
        raise ValueError("x must contain at least two observations")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must be finite")
    if x.size < min_length:
        warnings.warn("ESS unavailable: trace is shorter than min_length", RuntimeWarning, stacklevel=2)
        return float("nan")
    if max_lag is not None and (isinstance(max_lag, (bool, np.bool_)) or not isinstance(max_lag, (int, np.integer)) or not (1 <= max_lag < x.size)):
        raise ValueError("max_lag must be an integer in [1, N-1] for ESS")
    rho = acf_fft(x, max_lag=max_lag)
    if np.isnan(rho[0]):
        return float("nan")  # acf_fft already warns about constants
    count = len(rho)//2
    pairs = rho[0:2*count:2] + rho[1:2*count:2]
    positives = []
    for p in pairs:
        if p <= 0:
            break
        positives.append(float(p))
    if not positives:
        warnings.warn("ESS unavailable: no positive lag pair",RuntimeWarning, stacklevel=2)
        return float("nan")
    monotone_pairs = np.minimum.accumulate(positives)
    tau = -1.0 + 2.0 * np.sum(monotone_pairs)
    if not np.isfinite(tau) or tau <= 0:
        warnings.warn("ESS unavailable: nonpositive autocorrelation time",RuntimeWarning,stacklevel=2)
        return float("nan")
    return float(x.size / tau)
