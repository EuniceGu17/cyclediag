"""E2: reproducible and fair ACF runtime benchmark.

Full-lag benchmark: custom direct vs. custom FFT vs. SciPy auto.
Limited-lag benchmark: custom direct vs. custom FFT only. SciPy's
``correlate(mode='full')`` is NOT a limited-lag algorithm.

Examples
--------
python experiments/e2_acf_benchmark.py --quick
python experiments/e2_acf_benchmark.py --reps 7
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.signal import correlate

from cyclediag.acf import acf_direct, acf_fft


def acf_scipy_auto(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Reference ACF with identical centering/normalization to acf_direct.

    scipy.signal.correlate(mode='full') ALWAYS computes the full set of lags;
    slicing afterwards does not make it a limited-lag algorithm.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite 1-D array with N >= 2")
    n = x.size
    if max_lag is None:
        max_lag = n - 1
    if (
        isinstance(max_lag, (bool, np.bool_))
        or not isinstance(max_lag, (int, np.integer))
        or not 0 <= max_lag < n
    ):
        raise ValueError("max_lag must be an integer in [0, N-1]")
    z = x - x.mean()
    if not np.any(z):
        raise ValueError("Normalized ACF is undefined for constant traces")
    full = correlate(z, z, mode="full", method="auto")
    positive_lags = full[n - 1: n + max_lag]
    return positive_lags / full[n - 1]


def timing_samples(fn, x, max_lag, repeats=7, warmups=2) -> np.ndarray:
    """Record compute-only elapsed time (seconds) after deterministic warmup.

    Input generation, package import, plotting and file I/O are excluded.
    Function-call and validation overhead are included for ALL methods.
    """
    if repeats < 1 or warmups < 0:
        raise ValueError("repeats must be >= 1, warmups >= 0")
    for _ in range(warmups):
        fn(x, max_lag)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        fn(x, max_lag)
        times.append(perf_counter() - start)
    return np.asarray(times)


def _measure_case(x, max_lag, methods, scope, reps):
    """Validate BEFORE timing, and return per-method timing records."""
    reference = acf_direct(x, max_lag)
    records = []
    for name, fn in methods.items():
        candidate = fn(x, max_lag)
        np.testing.assert_allclose(candidate, reference, rtol=1e-8, atol=1e-10)
        error = float(np.max(np.abs(candidate - reference)))
        secs = timing_samples(fn, x, max_lag, repeats=reps)
        records.append({
            "scope": scope,
            "n": int(len(x)),
            "max_lag": int(max_lag),
            "method": name,
            "reps": int(reps),
            "median_ms": float(1000 * np.median(secs)),
            "q25_ms": float(1000 * np.quantile(secs, 0.25)),
            "q75_ms": float(1000 * np.quantile(secs, 0.75)),
            "max_abs_error": error,
        })
    return records


def _save_plots(df: pd.DataFrame, fig_dir: Path):
    full = df[df.scope == "full_lag"]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for method, subset in full.groupby("method", sort=True):
        subset = subset.sort_values("n")
        ax.plot(subset.n, subset.median_ms, marker="o", label=method)
    ax.set(xlabel="Trace length N", ylabel="Median runtime (ms)",
           title="E2: Full-lag ACF runtime (equal output)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "acf_full_lag_runtime.png", dpi=180)
    plt.close(fig)

    limited = df[df.scope == "limited_lag"]
    pivot = limited.pivot_table(index=["n", "max_lag"], columns="method",
                                values="median_ms").reset_index()
    pivot["direct_over_fft"] = pivot["direct"] / pivot["fft"]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for n, subset in pivot.groupby("n"):
        subset = subset.sort_values("max_lag")
        ax.plot(subset.max_lag, subset.direct_over_fft, marker="o", label=f"N={n:,}")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Maximum requested lag L", ylabel="Direct / FFT median runtime",
           title="E2: When is FFT faster for limited lags?")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "acf_limited_lag_runtime.png", dpi=180)
    plt.close(fig)


def run_benchmark(*, sizes=(512, 2048, 4096, 8192), repeats=7,
                  seed=2026, out_dir="results") -> pd.DataFrame:
    """Benchmark three equal-output full-lag methods, two limited-lag methods."""
    if repeats < 1 or any(n < 64 for n in sizes):
        raise ValueError("Requires repeats >= 1 and all sizes >= 64")
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    full_methods = {"direct": acf_direct, "fft": acf_fft, "scipy_auto": acf_scipy_auto}
    limited_methods = {"direct": acf_direct, "fft": acf_fft}
    rng = np.random.default_rng(seed)
    records = []
    for n in sizes:
        x = rng.normal(size=n)  # pre-generate; identical values for every method
        records.extend(_measure_case(x, n - 1, full_methods, "full_lag", repeats))
        # Do not present a full-correlation SciPy result as an L-lag-only method.
        lags = sorted({10, 50, int(np.sqrt(n)), n - 1})
        for lag in lags:
            records.extend(_measure_case(x, lag, limited_methods,
                                         "limited_lag", repeats))
        print(f"Benchmark complete: N={n:,}, L={lags}", flush=True)

    df = pd.DataFrame.from_records(records)
    df.to_csv(table_dir / "e2_benchmark_results.csv", index=False)

    speedups = df.pivot_table(index=["scope", "n", "max_lag"],
                              columns="method", values="median_ms").reset_index()
    speedups["direct_over_fft"] = speedups["direct"] / speedups["fft"]
    speedups.to_csv(table_dir / "e2_speedup_summary.csv", index=False)

    metadata = {
        "seed": seed,
        "sizes": list(sizes),
        "repeats": repeats,
        "warmups_per_method": 2,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scipy_method": "auto, mode=full, centered and normalized",
        "timing_unit": "milliseconds",
        "timing_includes": "computation, function-call and input-validation overhead",
        "timing_excludes": "input generation, import, plot and file I/O",
    }
    (table_dir / "e2_run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    _save_plots(df, fig_dir)
    print("\nFull-lag median runtime (milliseconds):")
    print(speedups[speedups.scope == "full_lag"].round(4).to_string(index=False))
    print(f"\nOutputs saved under: {out_dir}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CycleDiag E2 ACF benchmark")
    parser.add_argument("--quick", action="store_true",
                        help="Fast development run: N=256,1024 and 3 repetitions")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be >= 1")
    sizes = (256, 1024) if args.quick else (512, 2048, 4096, 8192)
    repeats = 3 if args.quick else args.reps
    run_benchmark(sizes=sizes, repeats=repeats,
                  seed=args.seed, out_dir=args.out_dir)
