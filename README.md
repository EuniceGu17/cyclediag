# CycleDiag

**Reliable and Efficient Diagnostics for Cyclical SG-MCMC**  
STATS 607 Advanced Statistical Computing — final project

CycleDiag is a lightweight, CPU-friendly Python toolkit for investigating autocorrelation (ACF) and effective sample size (ESS) calculations motivated by inconsistent implementations in [EuniceGu17/partial_bnn](https://github.com/EuniceGu17/partial_bnn). The work evaluates statistical estimation conventions and computational efficiency; it does **not** introduce a new MCMC sampler or provide a convergence guarantee.

> **Status (November 29, 2026):** All E0–E4 experiments and the real-data research application are complete. The full test suite passed locally (**47 tests**), and the CPU-only demonstration was successfully validated in a clean environment. The original CIFAR-100 / ResNet34 dense trace was checked on the remote GPU server: its SHA-256 matched the analyzed copy (**PASS**). Reproducible results, figures, metadata, and a self-contained notebook are included. The two-page final report has been prepared separately; the five-minute presentation remains. GitHub Actions CI is not configured.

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

The current [`requirements.txt`](requirements.txt) contains `-e .[dev]`, not a frozen lockfile; dependency ranges are declared in [`pyproject.toml`](pyproject.toml). The tested environment, clean-install procedure, and E4 file-integrity check are documented in [Environment and Reproducibility](docs/ENVIRONMENT.md). After exporting the package list from the verified environment, its exact installed versions are recorded in [environment_versions.txt](docs/environment_versions.txt). This snapshot is a reference, not a cross-platform lockfile.

### Verified environment and reproducibility

The project was validated in a clean Python environment on macOS ARM64. All **47 tests** passed, and the CPU-only demonstration completed without the original GPU training infrastructure or private research CSV.

- [Environment setup and reproducibility](docs/ENVIRONMENT.md)
- [Installed versions from the verified environment](docs/environment_versions.txt)
- [E4 research integration and data provenance](docs/research_integration.md)

To run the public demo after installation:

```bash
make test
make demo
```

`make demo` writes `results/demo_executed.ipynb`. The published E1–E4 figures and summaries correspond to the full experiments; the notebook uses smaller, CPU-friendly demonstrations. The original research CSV is not needed for the public demo.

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
| `src/cyclediag/segmentation.py` | Metadata-aware, contiguous cycle/phase extraction |
| `src/cyclediag/diagnostics.py` | High-level `diagnose()` DataFrame summary |
| `experiments/e3_cycle_dose_response.py` | Paired AR(1) mean-shift experiment and diagnostic plots |
| `tests/test_segmentation.py`, `tests/test_diagnostics.py`, `tests/test_e3_experiment.py` | E3 segmentation, invariance, and end-to-end checks |
| `experiments/e4_real_trace.py` | Reads an existing final-cycle dense trace; compares legacy and Geyer ESS and saves figures/metadata |
| `tests/test_e4_real_trace.py` | Six schema, input validation and adapter tests (using synthetic CSV fixtures) |
| `tests/` | E0–E4 numerical, regression, validation and simulation tests |

E4 is a CPU-only reader/analysis adapter; its tests use synthetic fixtures, while the version-controlled `docs/e4_*` results come from an actual saved Partial BNN trace.

## Testing

```bash
make test
# or
python -m pytest -v
```

**Current local-reported checkpoint:** E0–E4 `make test` passed (47 tests based on the committed test files, including six E4 adapter tests). This reports the developer's local execution, not a GitHub CI run; reproduce it with `make test`.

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

## E3 — Cycle-aware synthetic dose–response (completed)

The experiment holds four equal-length stationary AR(1) residual segments fixed within each replication and shifts cycle means via

$$
X_{c,t}^{(\delta)}=Z_{c,t}+\delta a_c,\qquad
(a_1,a_2,a_3,a_4)=(-3,-1,1,3),
\quad\delta\in\{0,0.25,0.5,1\}.
$$

**Final configuration:** 50 paired replications, 4 sampling-labeled segments of 500 observations, `phi=0.3`, master seed `2026`. Input segments are synthetic AR(1) data; this experiment **does not** simulate an actual cyclical SG-MCMC sampler.

[Main figure](docs/e3_dose_response.png) · [Example traces](docs/e3_trace_example.png) · [Summary CSV](docs/e3_summary.csv) · [Metadata](docs/e3_run_metadata.json) · [Example `diagnose()` output](docs/e3_diagnostic_example.csv)

![E3 paired mean-shift dose–response](docs/e3_dose_response.png)

**Observed medians across 50 paired replications:**

| Mean shift δ | Between-cycle variance share | Pooled pseudo-ESS / paired δ=0 | Median within-cycle ESS / paired δ=0 |
| ---: | ---: | ---: | ---: |
| 0 | 0.0021 | 1.0000 | 1.0000 |
| 0.25 | 0.2242 | 0.01610 | 1.0000 |
| 0.5 | 0.5345 | 0.00539 | 1.0000 |
| 1 | 0.8206 | 0.00339 | 1.0000 |

The pooled **descriptive pseudo-ESS** falls sharply as the relative between-cycle variance increases, even though the same AR(1) fluctuations are reused for all dose levels. Within-cycle ESS is unchanged because constant mean shifts do not change centered autocorrelations. This is a controlled illustration of a *diagnostic interpretation issue*, not a global ESS or convergence result. The shape and magnitude of the curve depend on the chosen segment structure and ordering; this is not a universal calibration curve.

**High-level API** (`diagnose`) produces one row per selected segment and an optional pooled row, including sample count, mean, standard deviation, lag-1 ACF, ESS and an interpretive warning:

```python
import numpy as np
import pandas as pd
from cyclediag import diagnose

x = np.random.default_rng(2026).normal(size=100)
metadata = pd.DataFrame({"cycle": np.repeat([0, 1], 50), "phase": ["sampling"] * 100})
print(diagnose(x, meta=metadata, include_pooled=True))
```

Reproduction commands:

```bash
make e3-pilot  # R=6; overwrites local E3 outputs
make e3-full   # R=50; produces final E3 results
```

## E4 — Existing Partial BNN dense-trace analysis (completed)

The E4 adapter was applied to previously saved sampling-phase output from a CIFAR-100 / ResNet34 cSG-MCMC experiment. The original research output location reported by the researcher is:

```text
outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv
```

The version-controlled [E4 metadata](docs/e4_run_metadata.json) identifies the **analyzed copy** as `cyclediag_real_dense_trace.csv` with SHA-256 `1b808e450820d7bf3ce0b3009f7bfb04b3342d0d8e46079b9492e097064abe4e`. The original file was independently checked on the remote GPU server, and its SHA-256 matched this recorded checksum exactly (**PASS**). See [research integration notes](docs/research_integration.md) for the provenance and verification procedure. The raw CSV is **not committed**.

- **Data:** 1,955 saved observations from the **sampling phase of final cycle index 3** (index is zero-based), with eight selected individual parameter entries from the `conv1`, `layer1.0.conv1`, and `layer2.0.conv1` tensors.
- **Workflow:** `experiments/e4_real_trace.py` loads and validates the recorded schema, calls the shared `diagnose()` API, and produces legacy Geweke/Dense, Geyer Capped, and Geyer Full ESS summaries, diagnostic plots and provenance metadata.
- **Recorded lag-1 ACF:** 0.9884–0.9976 across these eight entries, indicating strong **empirical adjacent-observation dependence** within the saved traces.
- **Observed estimates:** Legacy Dense ESS ranges from **23.21 to 27.27**; Geyer Full ranges from **3.48 to 14.92**. For all eight selected entries, the Full estimate is below the legacy Dense estimate. The median of the eight *paired percentage decreases* is approximately **73.5%**; these values describe estimator disagreement, **not accuracy against a known ESS truth**.

### Selected real-trace comparisons

| Recorded parameter entry | Lag-1 ACF | Legacy Dense ESS | Geyer Full ESS |
| --- | ---: | ---: | ---: |
| `conv1.weight::entry[0]` | 0.9976 | 23.21 | 3.51 |
| `conv1.weight::entry[864]` | 0.9968 | 23.93 | 6.24 |
| `layer1.0.conv1.weight::entry[36863]` | 0.9884 | 27.27 | 14.92 |
| `layer2.0.conv1.weight::entry[0]` | 0.9953 | 25.31 | 6.80 |

[Full eight-entry summary](docs/e4_real_trace_summary.csv) · [Run metadata](docs/e4_run_metadata.json) · [Legacy vs. Geyer comparison](docs/e4_ess_comparison.png) · [Selected traces and ACFs](docs/e4_trace_acf_examples.png) · [Research integration notes](docs/research_integration.md)

![E4 real-trace ESS comparison](docs/e4_ess_comparison.png)

**Statistical interpretation:** E1, which has an analytic AR(1) reference, evaluates estimator error in a controlled stationary setting. E4 has no known true ESS for these real, possibly time-inhomogeneous traces. The lower Geyer Full values therefore **cannot** be described as proven bias corrections, formal sample sizes, convergence validation or evidence that the sampler is better/worse. All results concern saved (potentially thinned) observations of *one* final-cycle sampling phase. E4 does not directly demonstrate a multi-cycle trace analysis; E3 demonstrates segmentation using intentionally synthetic cycles.

### Reproduce with your private trace

From the `cyclediag` root, substitute the **absolute path** to the original research output file:

```bash
make e4-real TRACE_CSV="/absolute/path/to/partial_bnn/outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv"
```

This regenerates `results/e4/e4_real_trace_summary.csv`, `e4_ess_comparison.png`, `e4_trace_acf_examples.png`, and `e4_run_metadata.json`. Review the new metadata SHA-256 before comparing against the committed outputs. The main package and demo do **not** need access to the private CSV.

## CPU-only demonstration (self-contained)

The repository includes `examples/demo.ipynb`. It reproduces a **small**, CPU-only demonstration of E0 numerical correctness, E1 AR(1) ESS comparison, E2 direct/FFT timing trade-offs and E3 phase-aware analysis. For E4, it **reads the committed real-data summary**, without requiring access to the private raw trace or retraining a BNN.

```bash
make install
make test
make demo
```

`make demo` executes the notebook and writes `results/demo_executed.ipynb`. The notebook was successfully executed in a clean, CPU-only environment. It uses small test workloads, not the full R=500 E1 or seven-repeat E2 benchmarking protocol; the published full-results CSVs remain the source of record. Execution time depends on the machine and has not been recorded here.

## Final verification and submission

- **Statistical experiments:** E0–E4 completed, with committed summaries, figures, and run metadata.
- **Tests:** All 47 tests passed in the development and clean verification environments (local verification; no GitHub CI run is claimed).
- **CPU-only demonstration:** `examples/demo.ipynb` executed successfully in a clean environment with `make demo`.
- **Research data integrity:** Original Partial BNN `dense_trace.csv` verified against the E4 analyzed copy with SHA-256 (**PASS**).
- **Final report:** Two-page `report-GU.pdf` prepared separately; it is not required by the notebook or Python package.
- **Presentation:** Five-minute presentation and Q&A remain to be delivered.

The public package can be checked with `make install`, `make test`, and `make demo`. The real E4 results can be regenerated separately only when the private source CSV is available. E2 timing figures are hardware-dependent; ESS values on real sampling traces are descriptive rather than convergence guarantees.

## Statistical and software limitations

- ESS is not proof of convergence; stationarity and weak-dependence assumptions matter, especially for time-varying cSG-MCMC.
- FFT improves computation of candidate autocorrelations; it does not eliminate uncertainty or the statistical truncation problem.
- Comparison with original legacy estimators changes more than a lag cap; only the Geyer capped/full pair isolates that cap.
- E1 AR(1) findings do not automatically establish behavior of high-dimensional neural-network chains.
- Dependencies use compatible version ranges; `docs/environment_versions.txt` records one tested environment snapshot rather than guaranteeing identical builds or timings on other platforms.

## Legacy implementation provenance

`src/cyclediag/legacy.py` adapts implementations in [`partial_bnn` at commit `22a600fe5d0d5fd638deb51dbee784f93efbf8e0`](https://github.com/EuniceGu17/partial_bnn/commit/22a600fe5d0d5fd638deb51dbee784f93efbf8e0):

- `experiments/geweke_diagnostics.py`
- `experiments/analyze_dense_csgmcmc_trace.py`

The latter's global `max_lag` dependency was adapted into an explicit local value while preserving the original default behavior.
