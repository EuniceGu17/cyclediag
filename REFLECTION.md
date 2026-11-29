# CycleDiag — Development Reflection

## Project aim

Develop a tested, reproducible, CPU-friendly diagnostic workflow for autocorrelation and ESS estimation arising from my Partial BNN / cyclical SG-MCMC research. The focus is numerical correctness, controlled evaluation of estimation conventions, computation time, and eventual integration back into the original research workflow. No new sampler or convergence guarantee is claimed.

## Development log

### November 25, 2026 — Scope and independent repository

- **Work:** Scoped a separate `src/`-layout Python package rather than extending the GPU-based training repository directly.
- **Design choice:** Keep reusable algorithms in `src/cyclediag/`, tests in `tests/`, scripts in `experiments/`, and generated outputs in ignored `results/`.
- **Rationale:** The class demo should run on CPU without PyTorch, CIFAR data, or the original training environment.
- **Course connection:** Dependency isolation, software modularity and reproducibility.

### November 27, 2026 — E0: Direct and FFT-based ACF

- **Implemented:** Direct ACF via NumPy dot products and zero-padded FFT ACF; common input validation and fixed-N autocorrelation normalization.
- **Verification:** The E0 suite was reported to pass all **10 tests**, including comparison to SciPy and invalid-input/constant-sequence cases.
- **Technical decision:** Undefined normalized ACF for a constant trace returns `NaN` with a warning rather than a plausible but artificial numeric answer.
- **Lesson:** Comparing runtimes is scientifically meaningful only if both algorithms compute the same quantity. Matching centering, normalization and lag definitions must be validated first.

### November 27–28, 2026 — E1 implementation and regression testing

- **Implemented:** Two legacy ESS adapters, one Geyer-style ESS estimator, batched stationary AR(1) simulation using `scipy.signal.lfilter`, and exact finite-N / empirical Monte Carlo references.
- **Verification:** E1 legacy, ESS and simulation tests passed locally; the combined E0/E1 `make test` suite was also reported to pass **24 tests**.
- **Provenance:** The two legacy functions were adapted from `partial_bnn` commit `22a600fe5d0d5fd638deb51dbee784f93efbf8e0`.
- **Implementation decision:** The older Dense implementation relied on a module-level `max_lag`. The standalone adapter removes that hidden global dependency while reproducing its default behavior.
- **Experimental design decision:** The two legacy implementations differ in more than the lag cap. Therefore `geyer_capped` vs. `geyer_full` holds the Geyer stopping rule constant and more directly isolates the restriction on available lags.
- **Lesson:** A regression-test baseline and a controlled experiment answer different questions: one protects historical behavior; the other isolates a methodological change.

### November 28, 2026 — E1: Completed R=500 AR(1) comparison

**Evidence reviewed:** Committed `docs/e1_run_metadata.json` and `docs/e1_ess_summary.csv` on GitHub `main`. The metadata records 500 replications for each of 10 scenarios (5 `phi` values by 2 trace lengths), master seed 2026, Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, and macOS ARM64. All 40 estimator-scenario summary entries have `valid_count = 500`.

**Selected findings (median across replications):**

| Scenario | Legacy Geweke | Legacy Dense | Geyer Capped | Geyer Full | Finite-N ref (approximately) |
| --- | ---: | ---: | ---: | ---: | ---: |
| N=1,000, phi=0.99 | 19.91 | 20.42 | 19.91 | **9.52** | **5.58** |
| N=5,000, phi=0.99 | 51.19 | 51.19 | 51.68 | **30.34** | **25.64** |

For N=1,000 and phi=0.99, the median ratio to the finite-N reference decreases from approximately **3.57** (`geyer_capped`) to **1.71** (`geyer_full`). For N=5,000 it decreases from approximately **2.02** to **1.18**. Both comparisons use **the same Geyer stopping rule** but different available ACF lag ranges.

**Statistical interpretation:** A fixed `sqrt(N)` cap can substantially overestimate ESS when theoretical autocorrelation decays slowly. The AR(1) example makes the mechanism intuitive: for N=1,000 and phi=0.99, the cap is lag 31, yet theoretical rho(31) is approximately 0.732. Removing the extra cap reduced the discrepancy in these experiments, but **did not eliminate finite-sample error**. In particular, `geyer_full` at N=1,000 still had a median ESS of 9.52 against a theoretical reference near 5.58.

**Limits:** These results describe simulated stationary Gaussian AR(1) sequences. They do not establish that ESS is a valid convergence diagnostic for the nonstationary cSG-MCMC sampling path. The committed summary contains medians/IQRs; raw Monte Carlo paths were not uploaded, but the experiment can regenerate the raw CSV locally.

**Lessons for scientific computing:**

1. Known-theory simulation provides a stronger validation target than comparing two unknown-bias estimates on a real BNN trajectory.
2. A finite-N mean-variance reference avoids treating the large-N AR(1) ESS approximation as an exact answer when dependence is high.
3. Logging seed, software versions, and a compact summary alongside a figure makes it possible to trace a reported result back to its actual configuration.
4. Algorithmic acceleration (E2) and statistical estimation improvements (E1) are separate claims and require different evidence.

## E2 — ACF benchmark (work planned; fill in after running)

- **Question:** For which trace lengths and requested lag ranges is direct `np.dot` faster, and for which is FFT-based ACF faster?
- **Full-lag comparison:** custom direct, custom FFT, and SciPy `correlate(method='auto')`, all with identical centering and normalization.
- **Limited-lag comparison:** custom direct vs. custom FFT; SciPy's full-correlation API is not misleadingly presented as a specialized limited-lag algorithm.
- **Method:** identical pre-generated arrays, warmups, >=7 timed repetitions for the final run, median elapsed time, correctness assertions, recorded package/platform metadata.
- **To record:** [actual command, test count, results paths, full-lag speedup by N, small-lag cases where direct is faster, numerical max error, benchmark noise/limitations].
- **Future lesson learned:** [add only after observing actual implementation or benchmark behavior].

## E3 and E4 (not yet implemented)

- **E3:** Synthetic cycle-aware dose–response with `mu_c = delta * [-3,-1,1,3]`, `delta={0,0.25,0.5,1}`, preserving within-cycle residual paths. Pooled mean-shifted ESS must be labeled descriptive pseudo-ESS, not formal global ESS.
- **E4:** Close the research loop with an existing `dense_trace.csv` or a small, tested `partial_bnn` integration; no new GPU training required.

## Remaining reproducibility and deliverables checklist

- [x] E0 implementation and locally reported passing tests.
- [x] E1 implementation and locally reported passing tests.
- [x] E1 R=500 summary, figure and metadata committed.
- [ ] E2 benchmark code, numerical checks, figures and results.
- [ ] E3 segmentation/`diagnose()` and dose–response experiment.
- [ ] E4 verified research application or integration.
- [ ] CPU-only `examples/demo.ipynb`.
- [ ] Pin/test final dependency versions in a clean environment.
- [ ] 5-minute presentation and 1–3 page final report.

## Real issue log template

Use only for problems actually encountered; do not invent debugging events.

### YYYY-MM-DD — Issue

- **Observed behavior:**
- **Cause / hypothesis:**
- **Action taken:**
- **Validation / evidence:**
- **Lesson learned:**
