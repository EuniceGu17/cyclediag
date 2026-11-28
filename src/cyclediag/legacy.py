"""Behavior-preserving adapters for ESS functions in partial_bnn.

Provenance:
  https://github.com/EuniceGu17/partial_bnn
  commit: 22a600fe5d0d5fd638deb51dbee784f93efbf8e0
  experiments/geweke_diagnostics.py: autocorrelation, effective_sample_size
  experiments/analyze_dense_csgmcmc_trace.py: autocorrelation, effective_sample_size

Changes required only for standalone use:
- Prefix helper functions to prevent name clashes.
- The dense script's module-level `max_lag` is replaced with a local value
  calculated using the *identical* default expression.
These functions intentionally keep the original constant-trace, truncation,
clipping and stopping behavior. Never use them as a recommended estimator.
"""

import numpy as np


def _geweke_autocorrelation(chain, max_lag=None):
    x = np.asarray(chain, dtype=float)
    n = len(x)
    if max_lag is None:
        max_lag = int(np.sqrt(n))
    max_lag = min(max_lag, n - 1)
    x = x - np.mean(x)
    var = np.dot(x, x) / n
    if var <= 1e-20:
        return np.ones(max_lag + 1)
    acf = []
    for lag in range(max_lag + 1):
        cov = np.dot(x[:n - lag], x[lag:]) / n
        acf.append(cov / var)
    return np.array(acf)


def ess_legacy_geweke(chain):
    """Original first-negative stopping ESS, with sqrt(n) default cap."""
    x = np.asarray(chain, dtype=float)
    n = len(x)
    if n < 3:
        return float(n)
    acf = _geweke_autocorrelation(x, max_lag=None)
    rho_sum = 0.0
    for rho in acf[1:]:
        if rho < 0:
            break
        rho_sum += rho
    ess = n / (1.0 + 2.0 * rho_sum)
    return max(1.0, min(float(n), ess))


def _dense_autocorrelation(x, lag_limit):
    x = np.asarray(x, dtype=float)
    centered = x - x.mean()
    denom = np.dot(centered, centered)
    if denom <= 1e-30:
        return np.concatenate(([1.0], np.zeros(lag_limit)))
    values = [1.0]
    for lag in range(1, lag_limit + 1):
        values.append(np.dot(centered[:-lag], centered[lag:]) / denom)
    return np.asarray(values)


def ess_legacy_dense(x):
    """Original paired-lag ESS; only adapt the global max_lag dependency."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        raise ValueError("Original dense script requires at least two observations")
    max_lag = min(max(1, int(np.sqrt(n))), n - 1)
    acf = _dense_autocorrelation(x, max_lag)
    paired_sum = 0.0
    k = 1
    while k + 1 < len(acf):
        pair = acf[k] + acf[k + 1]
        if pair <= 0:
            break
        paired_sum += pair
        k += 2
    tau = max(1.0, 1.0 + 2.0 * paired_sum)
    return min(float(n), max(1.0, n / tau))
