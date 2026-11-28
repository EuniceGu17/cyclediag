# CycleDiag

**Reliable and Efficient Diagnostics for Cyclical SG-MCMC**

CycleDiag is a lightweight Python package for investigating **autocorrelation (ACF)** and **effective sample size (ESS)** estimation in cyclical stochastic-gradient MCMC research. It grew out of two inconsistent ESS implementations in the [`partial_bnn`](https://github.com/EuniceGu17/partial_bnn) research codebase.

> **Project status (November 27, 2026):** E0 ACF implementation and E1 ESS/simulation implementations are in the repository. The developer reports all **24 tests passing locally**. E1 experiment scripts are available; the final R=500 run and its accompanying metadata should be verified before reporting numerical results. E2 benchmarking, E3 cycle-aware analysis, and E4 research integration are next.

## Scope and research questions

1. **Statistical reliability:** How do the ACF lag cap and stopping rule affect ESS estimates, especially for highly correlated AR(1) samples?
2. **Computational efficiency:** When does FFT-based ACF improve runtime over direct correlation and SciPy's automatic selection?
3. **Cycle-aware interpretation:** How does between-cycle variation change the interpretation of pooled versus segment-level diagnostics?

The project **does not** implement a new sampler, train a BNN, or claim that ESS proves cSG-MCMC convergence.

## Installation

Tested development workflow (macOS/Linux, Python 3.10–3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
make install
```

`make install` installs the local package in editable mode with development dependencies declared in `pyproject.toml`. The present `requirements.txt` uses `-e .[dev]` and is **not yet a fully locked dependency snapshot**; final versions will be recorded before submission.

## Quick start

```python
import numpy as np
from cyclediag import acf_direct, acf_fft, ess_geyer
from cyclediag import simulate_ar1_batch

x = simulate_ar1_batch(n=1000, phi=0.9, n_rep=1, seed=2026)[0]

rho_direct = acf_direct(x, max_lag=100)
rho_fft = acf_fft(x, max_lag=100)
print("Largest ACF discrepancy:", np.max(np.abs(rho_direct - rho_fft)))
print("Geyer ESS (sqrt-N cap):", ess_geyer(x, max_lag=int(np.sqrt(len(x)))))
print("Geyer ESS (full available ACF):", ess_geyer(x))
```

## Current components

| File | Purpose |
| --- | --- |
| `src/cyclediag/acf.py` | Direct (`np.dot`) and zero-padded FFT autocorrelation with matched normalization |
| `src/cyclediag/legacy.py` | Behavior-preserving adapters for two ESS estimators from `partial_bnn` |
| `src/cyclediag/ess.py` | Single-chain Geyer-style initial-positive/monotone ESS estimator |
| `src/cyclediag/simulation.py` | Stationary AR(1) simulation (`scipy.signal.lfilter`), finite-N and Monte Carlo ESS references |
| `experiments/e1_ess_comparison.py` | E1 simulation, summary CSVs, metadata JSON, and comparison figure |
| `tests/` | Correctness, regression, invalid-input, and simulation checks |

The placeholder modules for cycle-aware diagnostics and plotting will be implemented in subsequent phases.

## Testing

```bash
make test
# or
python -m pytest -v
```

The development checkpoint is **24 locally reported passing tests**, including E0 ACF and E1 legacy ESS, Geyer ESS, and AR(1) simulation tests. Re-run the command to confirm results in your own environment.

## E1 — ESS estimation comparison

### Experiment design

Generate stationary Gaussian AR(1) sequences with:

- `phi` in `{0, 0.5, 0.9, 0.95, 0.99}`
- `N` in `{1000, 5000}`
- `R=50` for a pilot and `R=500` for the final run
- recorded random seeds for repeatability

Compare four approaches:

| Method | Description |
| --- | --- |
| `legacy_geweke` | First-negative-ACF stopping with the original square-root-N lag cap |
| `legacy_dense` | Original paired-lag stopping with the original square-root-N lag cap |
| `geyer_capped` | Standardized Geyer rule with an additional square-root-N lag cap |
| `geyer_full` | Same Geyer rule with the complete *available* ACF (FFT) |

The controlled comparison is **`geyer_capped` vs. `geyer_full`**: it holds the ESS stopping rule fixed and changes only the available maximum lag. The two legacy methods also differ in pairing, clipping, and boundary conventions.

For stationary AR(1), the main theoretical reference is the **finite-sample variance-based ESS**:

$$
\operatorname{ESS}_{N,\mathrm{exact}}
= \frac{N}{1+2\sum_{k=1}^{N-1}\left(1-\frac{k}{N}\right)\phi^k}.
$$

The large-sample approximation is $N(1-\phi)/(1+\phi)$. A Monte Carlo reference based on the variance of replicate means is additionally reported, but it is *estimated*, not exact.

### Run the pilot

```bash
make e1-pilot
```

Inspect the figure, summary, and recorded configuration:

```bash
open results/figures/e1_ess_ratio_vs_phi.png  # macOS
python - <<'PY'
import pandas as pd
p = 'results/tables/e1_ess_summary.csv'
s = pd.read_csv(p)
print(s[(s.n == 1000) & (s.phi == 0.99)][['method', 'median_ess', 'median_ratio']])
print('Scenarios:', s.groupby(['n', 'phi']).ngroups)
PY
cat results/tables/e1_run_metadata.json
```

### Run the final simulation

After validating the pilot:

```bash
make e1-full
```

Check that `results/tables/e1_run_metadata.json` records `"reps": 500`. The full run overwrites the pilot's E1 output files. Review the raw results for missing/nonfinite ESS estimates before interpreting medians.

Generated outputs (ignored by Git):

```text
results/
├── figures/e1_ess_ratio_vs_phi.png
└── tables/
    ├── e1_ess_raw.csv
    ├── e1_ess_references.csv
    ├── e1_ess_summary.csv
    └── e1_run_metadata.json
```

To keep a reproducible, small snapshot for the README/report **after confirming the final run**, copy selected artifacts into the tracked `docs/` folder:

```bash
cp results/figures/e1_ess_ratio_vs_phi.png docs/e1_ess_ratio_vs_phi.png
cp results/tables/e1_run_metadata.json docs/e1_run_metadata.json
cp results/tables/e1_ess_summary.csv docs/e1_ess_summary.csv
```

The repository currently contains `docs/e1_ess_ratio_vs_phi.png`; its run parameters must be checked against the final metadata before it is labeled as a final R=500 result.

![ESS estimates across AR(1) settings](docs/e1_ess_ratio_vs_phi.png)

**Interpretation:** A ratio $\widehat{\operatorname{ESS}}/\operatorname{ESS}_{N,\mathrm{exact}}$ above one means overestimation relative to this finite-sample reference in that simulation setting. Results on AR(1) alone do not establish validity for time-varying cSG-MCMC trajectories.

## Planned next milestones

- **E2:** Direct vs. FFT vs. `scipy.signal.correlate(method="auto")` benchmark with matched normalization and identical lag ranges.
- **E3:** Cycle-aware dose–response experiment with $\mu_c=\delta\{-3,-1,1,3\}$ and $\delta\in\{0,0.25,0.5,1\}$; compare pooled descriptive pseudo-ESS and within-cycle ESS.
- **E4:** Research loop closure: use an existing Partial BNN dense trace or make and test a small integration back into `partial_bnn`.
- **Final deliverables:** `examples/demo.ipynb`, a concise report, and an in-class presentation.

## Limitations

- Classical single-chain ESS uses stationarity/weak-dependence assumptions. It is **not a convergence certificate** for cyclical SG-MCMC.
- Computing all sample ACF lags by FFT does **not** eliminate uncertainty or truncation choices in ESS estimation: the Geyer procedure still applies a data-driven stopping rule.
- ACF of pooled, nonstationary, mean-shifted segments can be misleading. E3 will label such a result as a **descriptive pseudo-ESS**, not a valid global ESS.
- `legacy.py` is for reproducible comparisons, not a recommended estimator.

## Provenance

The legacy estimators are adapted from [`EuniceGu17/partial_bnn`](https://github.com/EuniceGu17/partial_bnn), pinned commit [`22a600fe5d0d5fd638deb51dbee784f93efbf8e0`](https://github.com/EuniceGu17/partial_bnn/commit/22a600fe5d0d5fd638deb51dbee784f93efbf8e0):

- `experiments/geweke_diagnostics.py`
- `experiments/analyze_dense_csgmcmc_trace.py`

The original behavior and the adapter for the dense script's module-level `max_lag` are documented in `src/cyclediag/legacy.py`.
