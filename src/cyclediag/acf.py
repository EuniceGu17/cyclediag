"""Autocorrelation estimators with matching normalization conventions."""

import warnings
import numpy as np


def _prepare(x, max_lag):
    """Validate a one-dimensional trace and prepare its centered values."""
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or x.size < 2:
        raise ValueError(
            "x must be a 1-D array with at least 2 observations"
        )

    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")

    n = x.size

    if max_lag is None:
        max_lag = n - 1

    if (
        isinstance(max_lag, (bool, np.bool_))
        or not isinstance(max_lag, (int, np.integer))
    ):
        raise ValueError("max_lag must be an integer or None")

    if not 0 <= max_lag < n:
        raise ValueError("max_lag must satisfy 0 <= max_lag < N")

    z = x - x.mean()

    if not np.any(z):
        warnings.warn(
            "ACF undefined for constant sequences",
            RuntimeWarning,
            stacklevel=2,
        )
        return z, int(max_lag), True

    return z, int(max_lag), False


def acf_direct(x, max_lag=None):
    """Compute centered sample ACF using one NumPy dot product per lag."""
    z, max_lag, constant = _prepare(x, max_lag)

    if constant:
        return np.full(max_lag + 1, np.nan)

    denominator = np.dot(z, z)

    return np.asarray([
        np.dot(z[: z.size - k], z[k:]) / denominator
        for k in range(max_lag + 1)
    ])


def acf_fft(x, max_lag=None):
    """Compute the same sample ACF using a zero-padded real FFT."""
    z, max_lag, constant = _prepare(x, max_lag)

    if constant:
        return np.full(max_lag + 1, np.nan)

    n = z.size

    # Pad to the next power of two >= 2*N-1
    fft_size = 1 << (2 * n - 1).bit_length()

    f = np.fft.rfft(z, n=fft_size)

    correlation = np.fft.irfft(
        f * np.conj(f),
        n=fft_size,
    )

    return correlation[: max_lag + 1] / correlation[0]
