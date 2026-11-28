# CycleDiag — Development Reflection

## Project goal

Build a reusable, tested, CPU-based diagnostic toolkit that helps investigate inconsistent ESS calculations in my Partial BNN / cyclical SG-MCMC research. The objective is not to invent a new sampler or convergence criterion; it is to make diagnostic computations easier to validate, compare, and reproduce.

## Development log

### November 25, 2026 — Planning and repository design

- **Work:** Defined CycleDiag as a stand-alone `src/`-layout Python package rather than working directly inside the GPU-based `partial_bnn` repository.
- **Decision:** Separate mathematical implementations (`src/cyclediag/`), tests (`tests/`), experiments (`experiments/`), and output artifacts (`results/`).
- **Why:** The final demo should be usable on a standard CPU without CIFAR data or PyTorch training infrastructure.
- **Course connection:** Modular scientific software, isolation of dependencies, and reproducible workflows.

### November 27, 2026 — E0: ACF implementations and validation

- **Work:** Added direct ACF using NumPy dot products and FFT ACF using zero-padding. Both use the same centering and fixed-N autocovariance convention.
- **Verification:** The initial E0 test suite has **10 passing tests** (confirmed locally), including agreement with SciPy and invalid-input/constant-sequence cases.
- **Design decision:** Handle the zero-variance case with `NaN` and a warning; do not pretend an undefined normalized ACF is meaningful.
- **Lesson:** An optimization benchmark is useful only if the baseline and optimized methods compute the **same quantity**. Shared input validation and normalization reduce accidental methodological differences.

### November 27, 2026 — E1: ESS estimators and stationary AR(1) simulations

- **Work:** Added two legacy ESS adapters, a Geyer-style single-chain ESS function, AR(1) generation via `scipy.signal.lfilter`, and finite-sample / Monte Carlo ESS references.
- **Verification:** The E1 legacy, ESS, and simulation tests passed locally; **the combined `make test` suite also passed**. From the current test file parameterization this corresponds to 24 collected tests, assuming no local additions.
- **Source provenance:** Legacy functions come from `partial_bnn` commit `22a600fe5d0d5fd638deb51dbee784f93efbf8e0`.
- **Implementation issue addressed:** The dense legacy code originally relied on a module-level `max_lag`. The standalone adapter calculates that default locally, preserving the intended original behavior rather than introducing a hidden global dependency.
- **Statistical design decision:** The two legacy estimators do not differ *only* in their lag cap. E1 therefore adds a controlled comparison of `geyer_capped` versus `geyer_full`, keeping the Geyer stopping rule fixed.
- **Lesson:** Regression tests protect compatibility with existing research results; controlled experiments are needed to attribute differences to a specific computational choice.

## E1 experiment execution — record after running it

> The repository contains the E1 script and an E1 figure in `docs/`, but the presence of a figure alone does not establish whether the final R=500 experiment has been completed. Complete the entries below using local run outputs.

- **Pilot command:** `make e1-pilot`
- **Pilot result:** [fill in actual status, run date, output files, and any issues]
- **Final command:** `make e1-full`
- **Final result:** [fill in actual status; confirm `"reps": 500` in metadata]
- **Observed comparison at N=1000, phi=0.99:** [copy the actual four medians from `e1_ess_summary.csv`]
- **Theoretical reference:** [from `e1_ess_references.csv`]
- **Interpretation:** [what did the results support, and what uncertainty remains?]
- **Files committed for reporting:** [figure / summary / metadata names]

## Next planned milestones

### E2 — ACF computational benchmarking

- Compare direct NumPy dot-product ACF, own zero-padded FFT ACF, and `scipy.signal.correlate(method="auto")` using matched centering, scaling, and output lags.
- Time the statistical kernel only (exclude data generation, plotting, and file I/O).
- Record several repetitions and their median runtimes, along with package and hardware versions.
- Report cases where FFT is **not** faster, especially for small `max_lag`.

### E3 — Cycle-aware dose–response experiment

- Create fixed-seed synthetic sampling segments sharing the same within-segment AR(1) fluctuations.
- Shift cycle means using `mu_c = delta * [-3, -1, 1, 3]`, varying `delta` over `[0, 0.25, 0.5, 1.0]`.
- Track the between-cycle share of total variance and compare pooled descriptive pseudo-ESS with per-cycle ESS.
- State explicitly that pooled ESS of mean-shifted, nonstationary segments is not a valid formal global ESS.

### E4 — Research code integration

- Use an already saved dense trace if available, **or** integrate the diagnostic package into a small, regression-tested portion of `partial_bnn`.
- Keep integration independent of GPU and CIFAR requirements for the main CycleDiag demo.

## Open issues / notes

- [ ] Confirm the committed `docs/e1_ess_ratio_vs_phi.png` corresponds to the intended run configuration and add matching summary and metadata.
- [ ] Add the E2 benchmark and interpret actual crossover behavior.
- [ ] Add the E3 high-level `diagnose()` interface and segment-level summaries.
- [ ] Record tested dependency versions before final submission.
- [ ] Verify a fresh-environment CPU-only demo.

## Record real debugging as it happens

Use this template for issues you **actually encounter**, rather than inventing problems for the report.

### YYYY-MM-DD — Short issue title

- **Observed behavior:**
- **Root cause / hypothesis:**
- **Changes made:**
- **Validation / evidence:**
- **Lesson for scientific computing:**
