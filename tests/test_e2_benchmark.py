"""Correctness tests for the benchmark's SciPy wrapper and output pipeline.

No test makes performance ranking assertions: hardware/timings are variable.
"""

import numpy as np
import pandas as pd
import pytest

from cyclediag.acf import acf_direct, acf_fft
from experiments.e2_acf_benchmark import (
    acf_scipy_auto, run_benchmark, timing_samples,
)


@pytest.mark.parametrize("n,lag", [(64, 10), (128, 50), (256, 255)])
def test_scipy_matches_custom_methods(n, lag):
    x = np.random.default_rng(2026).normal(size=n)
    expected = acf_direct(x, lag)
    np.testing.assert_allclose(acf_fft(x, lag), expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(acf_scipy_auto(x, lag), expected,
                               rtol=1e-8, atol=1e-10)


def test_benchmark_timing_returns_repeats():
    x = np.random.default_rng(123).normal(size=128)
    times = timing_samples(acf_direct, x, 10, repeats=3, warmups=1)
    assert times.shape == (3,)
    assert np.all(times >= 0)


def test_benchmark_quick_run_writes_outputs(tmp_path):
    # Tiny integration check; no timing-speedup assertions.
    df = run_benchmark(sizes=(64,), repeats=1, seed=2026, out_dir=tmp_path)
    assert set(df["method"]) == {"direct", "fft", "scipy_auto"}
    assert set(df["scope"]) == {"full_lag", "limited_lag"}
    assert df["max_abs_error"].max() < 1e-8
    assert (tmp_path / "figures" / "acf_full_lag_runtime.png").exists()
    assert (tmp_path / "figures" / "acf_limited_lag_runtime.png").exists()
    assert (tmp_path / "tables" / "e2_run_metadata.json").exists()
    table = pd.read_csv(tmp_path / "tables" / "e2_speedup_summary.csv")
    assert "direct_over_fft" in table.columns
    assert table["direct_over_fft"].notna().all()


def test_scipy_wrapper_rejects_invalid_input():
    with pytest.raises(ValueError):
        acf_scipy_auto(np.ones(8), 5)
    with pytest.raises(ValueError):
        acf_scipy_auto(np.arange(4.0), 4)
