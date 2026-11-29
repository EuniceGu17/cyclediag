# CycleDiag

**Reliable and Efficient Diagnostics for Cyclical SG-MCMC**  
STATS 607 Advanced Statistical Computing — final project

CycleDiag is a lightweight, CPU-friendly Python toolkit for investigating autocorrelation (ACF) and effective sample size (ESS) calculations motivated by inconsistent implementations in [EuniceGu17/partial_bnn](https://github.com/EuniceGu17/partial_bnn). The work evaluates statistical estimation conventions and computational efficiency; it does **not** introduce a new MCMC sampler or provide a convergence guarantee.

> **Status (November 28, 2026):** E0 numerical ACF implementation and E1 ESS simulation are completed; all 24 E0+E1 tests reportedly passed locally. The E1 **R=500** experiment is documented by committed [summary](docs/e1_ess_summary.csv), [metadata](docs/e1_run_metadata.json), and [figure](docs/e1_ess_ratio_vs_phi.png). E2 is the next implementation milestone. E3 cycle-aware analysis, E4 research-loop integration, and the self-contained demo remain future work.

## Research questions

1. **ESS reliability:** How do ACF truncation and stopping rules change ESS estimates, especially for strongly autocorrelated sequences?
2. **ACF efficiency:** When do custom FFT and direct `np.dot` ACF calculations outperform each other, and how do they compare to SciPy's `correlate(method="auto")`?
3. **Cycle-aware interpretation:** How does between-cycle variation affect naïvely pooled ACF and descriptive pseudo-ESS relative to within-cycle diagnostics?

## Installation

Use Python 3.10–3.12 on macOS/Linux. Main experiments require only CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
make install
make test
```

The current `requirements.txt` contains `-e .[dev]`, not a frozen lockfile. The final reproducibility check will record tested exact package versions.

## Quick start

```python
import numpy as np
from cyclediag import acf_direct, acf_fft, ess_geyer, simulate_ar1_batch

x = simulate_ar1_batch(n=1000, phi=0.9, n_rep=1, seed=2026)[0]
rho_direct = acf_direct(x, max_lag=100)
rho_fft = acf_fft(x, max_lag=100)
print("ACF max error:", np.max(np.abs(rho_direct-rho_fft)))
print("Geyer ESS (sqrt-N lag cap):", ess_geyer(x, max_lag=int(np.sqrt(x.size))))
print("Geyer ESS (full candidate ACF):", ess_geyer(x))
```

`acf.py` uses a shared centered, fixed-N normalization convention in the direct and FFT implementations. `legacy.py` preserves two existing ESS estimator behaviors for comparison; it is **not** the recommended user-facing estimator.

## Implemented source modules

| File | Purpose |
| --- | --- |
| `src/cyclediag/acf.py` | Direct `np.dot` ACF and zero-padded FFT ACF |
| `src/cyclediag/legacy.py` | Regression-tested legacy Geweke/Dense ESS adaptations |
| `src/cyclediag/ess.py` | Single-chain Geyer-style ESS estimator |
| `src/cyclediag/simulation.py` | Vectorized stationary AR(1), analytic/Monte Carlo ESS references |
| `experiments/e1_ess_comparison.py` | E1 AR(1) simulation, summary and figure |
| `tests/` | E0/E1 numerical, regression, input validation and simulation tests |

E2 will add `experiments/e2_acf_benchmark.py` and `tests/test_e2_benchmark.py`. E3 will fill the currently placeholder modules for cycle analysis and a high-level `diagnose()` interface.

## Testing

```bash
make test
# or
python -m pytest -v
```

**Current local-reported checkpoint:** 24 E0/E1 tests passed. The repository does not yet have CI verification; re-run tests in your own environment.

## E1 — ESS estimation comparison (completed)

Stationary Gaussian AR(1) simulations used `phi` in `{0,0.5,0.9,0.95,0.99}`, `N` in `{1000,5000}`, and **500 independent replications per setting**, with master seed **2026**. The committed [run metadata](docs/e1_run_metadata.json) records Python **3.11.9**, macOS ARM64, NumPy **2.4.6**, SciPy **1.17.1**, and pandas **3.1.1**.

**Four methods:**

- `legacy_geweke`: first-negative-ACF stopping with default `sqrt(N)` lag cap;
- `legacy_dense`: original paired-lag stopping with default `sqrt(N)` cap;
- `geyer_capped`: initial-positive/monotone Geyer-style rule, with `sqrt(N)` available-lag cap;
- `geyer_full`: **same Geyer rule**, using a full candidate ACF computed by FFT.

The controlled contrast is `geyer_capped` vs. `geyer_full`: the estimator/stopping rule is held fixed while the additional lag restriction changes. Computing the full candidate ACF **does not** mean blindly summing all sample autocorrelations.

For stationary AR(1), the main reference is the finite-N variance-based ESS:

$$
\operatorname{ESS}_{N,\mathrm{exact}}
=\frac{N}{1+2\sum_{k=1}^{N-1}(1-k/N)\phi^k}.
$$

The figure plots `estimated ESS / finite-N theoretical ESS` across scenarios.

![E1 ESS estimator comparison](docs/e1_ess_ratio_vs_phi.png)

### Selected observed E1 results (R=500)

| Setting | Method | Median ESS | Median / finite-N reference |
| --- | --- | ---: | ---: |
| N=1,000, φ=0.99 | Legacy Geweke | 19.91 | 3.57 |
| N=1,000, φ=0.99 | Legacy Dense | 20.42 | 3.66 |
| N=1,000, φ=0.99 | Geyer Capped | 19.91 | 3.57 |
| N=1,000, φ=0.99 | **Geyer Full** | **9.52** | **1.71** |
| N=5,000, φ=0.99 | Legacy Geweke | 51.19 | 2.00 |
| N=5,000, φ=0.99 | Legacy Dense | 51.19 | 2.00 |
| N=5,000, φ=0.99 | Geyer Capped | 51.68 | 2.02 |
| N=5,000, φ=0.99 | **Geyer Full** | **30.34** | **1.18** |

*Source: [committed E1 summary](docs/e1_ess_summary.csv). Displayed values are medians across 500 replications, not single-run ESS values.*

**Interpretation:** The fixed `sqrt(N)` cap coincides with substantial ESS overestimation for highly dependent AR(1) sequences. Removing this additional cap while retaining the same Geyer stopping rule reduces the discrepancy in these settings. The full-lag Geyer estimate **still** shows finite-sample error and is not universally unbiased. For weaker dependence (e.g. φ=0.5), all four methods are much closer to the finite-N reference.

### Reproduce E1

```bash
make e1-pilot  # R=50; overwrites E1 outputs with a pilot
make e1-full   # R=500; overwrites E1 outputs with the final configuration
```

`results/` is ignored by Git. The `docs/` folder retains a small, version-controlled E1 figure, summary CSV and metadata JSON. Raw E1 estimates and the Monte Carlo reference CSV are regenerated locally by the script.

## E2 — ACF performance benchmarking (next milestone)

**Goal:** benchmark algorithms that compute the **same statistical quantity**. Always check numerical equality before timing. There are two *separate* comparisons:

1. **Full lag:** custom direct `np.dot`, custom zero-padded NumPy FFT, and centered/normalized `scipy.signal.correlate(method="auto")`; `N={512,2048,4096,8192}`, `max_lag=N-1`.
2. **Limited lag:** custom direct and custom FFT at `L={10,50,floor(sqrt(N)),N-1}` (deduplicated). The SciPy `mode="full"` API computes all lags before slicing, so it is *not* represented as a limited-lag method.

After installing the E2 patch:

```bash
make test
make e2-pilot      # quick, N=256/1024, 3 timed repeats
make e2-full       # N=512/2048/4096/8192, >=7 timed repeats
# make benchmark   # same as make e2-full
```

The benchmark records median runtime, IQR, max numerical difference, seed, hardware architecture and package versions. Data generation, file I/O and plots are excluded from timed kernels.

The required E2 outputs (not yet measured in this repository) are:

```text
results/figures/acf_full_lag_runtime.png
results/figures/acf_limited_lag_runtime.png
results/tables/e2_benchmark_results.csv
results/tables/e2_speedup_summary.csv
results/tables/e2_run_metadata.json
```

**Do not report a speedup before the MacBook run.** After E2, copy only verified figures, summary and metadata into `docs/` and record empirical results in `REFLECTION.md`.

## Remaining steps

- **E3:** cycle-aware dose–response using `mu_c = delta * [-3,-1,1,3]` and `delta={0,0.25,0.5,1}` while holding within-cycle AR(1) fluctuations fixed. Clearly label pooled ESS on mean-shifted, nonstationary sequences as *descriptive pseudo-ESS*.
- **E4:** demonstrate a lightweight return to actual Partial BNN research: an already saved `dense_trace.csv` **or** a small, tested integration in `partial_bnn`.
- **Final:** `diagnose()` API, CPU-only notebook demo, 1–3 page final report and 5-minute presentation.

## Statistical and software limitations

- ESS is not proof of convergence; stationarity and weak-dependence assumptions matter, especially for time-varying cSG-MCMC.
- FFT improves computation of candidate autocorrelations; it does not eliminate uncertainty or the statistical truncation problem.
- Comparison with original legacy estimators changes more than a lag cap; only the Geyer capped/full pair isolates that cap.
- E1 AR(1) findings do not automatically establish behavior of high-dimensional neural-network chains.
- Dependencies are not yet fully version-pinned; formal end-to-end fresh-environment reproduction remains a final-stage task.

## Legacy implementation provenance

`src/cyclediag/legacy.py` adapts implementations in [`partial_bnn` at commit `22a600fe5d0d5fd638deb51dbee784f93efbf8e0`](https://github.com/EuniceGu17/partial_bnn/commit/22a600fe5d0d5fd638deb51dbee784f93efbf8e0):

- `experiments/geweke_diagnostics.py`
- `experiments/analyze_dense_csgmcmc_trace.py`

The latter's global `max_lag` dependency was adapted into an explicit local value while preserving the original default behavior.
