# CycleDiag

**Reliable and Efficient Diagnostics for Cyclical SG-MCMC**  
STATS 607 Advanced Statistical Computing — final project

CycleDiag is a lightweight, CPU-friendly Python toolkit for investigating autocorrelation (ACF) and effective sample size (ESS) calculations motivated by inconsistent implementations in [EuniceGu17/partial_bnn](https://github.com/EuniceGu17/partial_bnn). The work evaluates statistical estimation conventions and computational efficiency; it does **not** introduce a new MCMC sampler or provide a convergence guarantee.

> **Status (November 28, 2026):** E0 numerical ACF, E1 stationary-AR(1) ESS comparison (R=500), and E2 ACF benchmarks (seven repetitions) are completed and committed. The E0–E2 `make test` suite passed locally (30 test cases, as reported on November 28); no GitHub CI run is available. E3 source and tests are supplied by the current drop-in patch; the E3 **full experiment is not yet reported**. E4 research integration and the self-contained notebook demo remain unfinished.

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
| `experiments/e2_acf_benchmark.py` | E2 direct/FFT/SciPy timing and numerical validation |
| `tests/test_e2_benchmark.py` | SciPy ACF agreement and benchmark-output validation |
| `tests/` | E0/E1/E2 numerical, regression, input validation and simulation tests |

The E3 patch fills `segmentation.py` and `diagnostics.py`, extends `simulation.py`, and exports a high-level `diagnose()` interface. E3 experiment outputs remain pending until you run it locally.

## Testing

```bash
make test
# or
python -m pytest -v
```

**Current local-reported checkpoint:** E0–E2 `make test` passed (30 tests based on the committed test files). The repository does not yet have CI verification; re-run tests in your own environment.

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

## E2 — ACF performance benchmarking (completed)

E2 compares *the same centered, fixed-N-normalized ACF* under different computational methods. It includes a full-lag three-way benchmark (direct NumPy `np.dot`, custom zero-padded FFT, SciPy `correlate(method="auto")`) and a limited-lag direct-vs-FFT benchmark.

[Full-lag figure](docs/e2_acf_full_lag_runtime.png) · [Limited-lag figure](docs/e2_acf_limited_lag_runtime.png) · [Timing summary](docs/e2_speedup_summary.csv) · [Run metadata](docs/e2_run_metadata.json)

![E2 full-lag ACF runtime](docs/e2_acf_full_lag_runtime.png)

**Measured full-lag results (median of 7 runs on the recorded Mac ARM64 environment):**

| Trace length N | Direct (ms) | FFT (ms) | Direct / FFT |
| ---: | ---: | ---: | ---: |
| 512 | 0.2613 | 0.0185 | 14.15x |
| 2,048 | 1.4101 | 0.0362 | 38.90x |
| 4,096 | 3.6918 | 0.0716 | 51.54x |
| 8,192 | 9.8136 | 0.1316 | **74.58x** |

For *only ten lags*, direct/FFT ratios are **0.65x, 0.57x, 0.40x, 0.29x** at increasing N: here **direct is faster**. Direct computation costs `O(N L)` for `L` requested lags, while the current FFT always performs a padded transform; full-lag costs scale approximately as `O(N^2)` versus `O(N log N)`.

![E2 limited-lag ACF trade-off](docs/e2_acf_limited_lag_runtime.png)

Benchmark protocol: seed `2026`, 2 warm-ups, 7 timed repetitions, numerical agreement checked before timing; timings include function-call and validation overhead but exclude generating inputs, plotting, file I/O and imports. The reported CPU, operating system and library versions are recorded in the linked metadata. Speedups are **machine- and workload-dependent**. SciPy's full-correlation API is a mature third-party reference; it was not described as a specialized limited-lag algorithm. No ESS accuracy claim is made from speed data.

To reproduce:

```bash
make test
make e2-full
```

The commands write generated artifacts to ignored `results/`; the small verified figure/metadata/summary snapshots are committed under `docs/`.

## E3 — Cycle-aware synthetic dose–response (next milestone)

Hold four within-cycle AR(1) sampling segments fixed and shift their means by `delta * [-3, -1, 1, 3]` for `delta in {0, 0.25, 0.5, 1}`. Compare the **descriptive pooled pseudo-ESS**, within-cycle ESS, and between-cycle share of total variance. The same underlying residual paths are used at every delta level; hence a change in pooled results is not caused by generating fresh stochastic paths.

This is an **illustrative synthetic diagnostic experiment**, **not** a cSG-MCMC sampler or a convergence test. The included E3 patch provides `segment_cycles()`, `diagnose()`, unit tests, and `experiments/e3_cycle_dose_response.py`. Run:

```bash
make test
make e3-pilot
make e3-full
```

Do not label E3 as completed or report E3 speed/ESS results until running these commands in your own repository.

## Remaining steps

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
