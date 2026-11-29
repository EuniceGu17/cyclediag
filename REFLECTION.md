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

### November 28, 2026 — E2: Verified runtime benchmarks

- **Work:** Implemented a three-way full-lag benchmark of `np.dot` direct ACF, custom padded FFT ACF, and centered/normalized SciPy `correlate(method="auto")`. Added a separate limited-lag comparison to measure when direct computation should be preferred.
- **Evidence:** Committed [E2 timing summary](docs/e2_speedup_summary.csv) and [metadata](docs/e2_run_metadata.json); 7 timed runs per method and 2 warm-ups, seed 2026. The local `make test` suite passed (30 test cases before E3); no GitHub CI run is available.
- **Observed full-lag speedups (direct median / FFT median):** N=512: **14.15x**; N=2,048: **38.90x**; N=4,096: **51.54x**; N=8,192: **74.58x**. At N=8,192, median times were **9.8136 ms** (direct) and **0.1316 ms** (FFT).
- **Important counterexample:** At `max_lag=10`, direct/FFT ratios were **0.65x**, **0.57x**, **0.40x**, **0.29x** at those sizes: direct was faster for short requested lag ranges.
- **Reason:** Direct ACF costs approximately `O(N L)` when requesting L lags; this FFT implementation performs the full padded transform even for small L, while full-lag direct scales roughly as `O(N^2)` versus `O(N log N)` for FFT.
- **Methodological choice:** All compared outputs use identical centering and normalization. Numerical equivalence is checked **before** timing. SciPy is a mature reference, not a straw-man limited-lag algorithm.
- **Limitations:** The timings depend on Mac ARM64 hardware, NumPy/SciPy versions, machine load and function overhead. E2 measures *computational efficiency*, not statistical improvement of ESS estimates.
- **Lesson learned:** A good optimization study should include workloads where the optimization loses; otherwise a claimed speedup might merely reflect selective benchmarking.

### November 28, 2026 — E3: Completed cycle-aware dose–response experiment

- **Implementation:** Added `segment_cycles()` for contiguous metadata-based extraction, `diagnose()` for DataFrame summaries, and a synthetic paired experiment that shifts four AR(1) segment means by `delta * [-3, -1, 1, 3]` while reusing the same residual paths.
- **Validation:** The developer reports the full E0–E3 `make test` suite passing locally (41 tests). The committed [E3 metadata](docs/e3_run_metadata.json) confirms `R=50`, `phi=0.3`, 4 cycles of 500 observations, and seed 2026. Each of the four dose settings has 50 valid results in the [summary](docs/e3_summary.csv).
- **Measured findings (medians):** As `delta` increased from `0` to `0.25`, `0.5`, and `1`, the empirical between-cycle variance share changed from **0.0021** to **0.2242**, **0.5345**, and **0.8206**; the pooled descriptive pseudo-ESS ratio to the paired `delta=0` baseline changed from **1.0000** to **0.01610**, **0.00539**, and **0.00339**. The median within-cycle ESS ratio remained **1.0000** at all doses.
- **Interpretation:** The residual trajectories are identical at every dose. Adding a constant to a segment cannot change its within-segment centered ACF, so the invariant within-cycle ESS serves as a correctness check. The dramatically changed pooled pseudo-ESS arises from the segment-mean structure and concatenation, not a change in the within-segment AR(1) dependence.
- **Statistical limitation:** When cycle means differ, the pooled sequence is not a single stationary chain and the pooled ESS-like output is **not** a valid inferential global ESS or a convergence certificate. These effects were deliberately constructed as a stress test; they are not observations of actual cSG-MCMC mixing.
- **Lessons learned:** (1) Paired simulations isolate the intended factor more cleanly than independently regenerating noise at every dose. (2) Diagnostic values depend on how samples are grouped and interpreted, not only on the numerical estimator. (3) Labeling pooled results as pseudo-ESS prevents a precise-looking but misleading conclusion. (4) A high-level API is valuable when it exposes metadata and limitations rather than hiding them.

## November 29, 2026 — E4: Application to an existing Partial BNN trace

**Research connection:** The stored research result comes from an existing CIFAR-100 / ResNet34 cSG-MCMC run, with the original output location reported as `outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv`. The E4 run metadata refers to a local copied input named `cyclediag_real_dense_trace.csv`; its SHA-256 is `1b808e450820d7bf3ce0b3009f7bfb04b3342d0d8e46079b9492e097064abe4e`. Raw training output was not committed to the CycleDiag repo.

- **Implementation:** Added `experiments/e4_real_trace.py` using the existing `diagnose()` API plus four ESS methods. The adapter validates recorded `global_step` and `cycle_index`, selects parameter-statistic columns, and writes summary CSV, plots and run metadata; it requires no model weights, CUDA, CIFAR download or new training.
- **Source-schema insight:** The actual recorder stores only the final cycle's sampling phase and uses a numeric `cycle_phase` position, not a categorical `sampling` label. This code constructs a phase label based on recorder behavior and refuses a multi-cycle CSV rather than silently mislabeling it.
- **Validation:** Six new E4 tests check the adapter and synthetic CSV fixture, and the developer reports the complete `make test` suite passing locally (47 tests). Separately, the committed `docs/e4_real_trace_summary.csv` and `docs/e4_run_metadata.json` are evidence of an actual saved research-trace analysis, not merely the synthetic fixture.
- **Observed data:** **1,955** saved observations, **cycle index 3**, and **eight** selected parameter-entry traces. Lag-1 sample ACF ranges from **0.9884 to 0.9976**. Legacy Dense ESS ranges from **23.21 to 27.27**; Geyer Full ESS ranges from **3.48 to 14.92**. All eight selected entries produced lower Geyer Full values. The median paired relative decrease from legacy Dense ESS to Geyer Full ESS is approximately **73.5%**.
- **Examples:** `conv1.weight::entry[0]` has lag-1 ACF **0.9976**, legacy Dense ESS **23.21**, and Geyer Full ESS **3.51**. `layer1.0.conv1.weight::entry[36863]` has lag-1 ACF **0.9884**, legacy Dense ESS **27.27**, and Geyer Full ESS **14.92**.
- **Interpretation:** E4 establishes practical reuse of CycleDiag on saved real Partial BNN parameter traces and reveals substantial numerical disagreement among ESS conventions. Because no true ESS is known and the saved sampling-phase path may be time-varying, **none of these estimates proves convergence or estimator correctness**. The data include just one final-cycle phase and cannot support a real multi-cycle inference claim.
- **Lessons learned:** (1) Research integration requires matching the original recorder's metadata semantics, not assuming generic cycle labels. (2) A reusable diagnostic package can analyze research output without coupling itself to GPU training infrastructure. (3) E1 and E4 answer complementary questions: E1 evaluates accuracy under a controlled theory-based model; E4 demonstrates practical relevance but cannot establish ground-truth ESS. (4) File hashing and output metadata make results traceable without publishing raw research data.

## November 29, 2026 — Final reproducibility and data-integrity verification

- **Original-data integrity:** Computed the SHA-256 checksum of the original `dense_trace.csv` on the remote GPU server. The checksum exactly matched the value recorded in `docs/e4_run_metadata.json`, and the verification returned **PASS**.
- **Clean-environment validation:** Repeated the installation, full test suite, and CPU-only notebook execution in a clean repository environment. The checks completed successfully.
- **Software verification:** All **47 tests** passed. The demonstration exercises the main CycleDiag functionality without requiring the original GPU training environment or private research data.
- **Research reproducibility:** The E4 analysis is linked to its original source file through a verified checksum, while the public repository contains only the reviewed derived results and metadata.
- **Final report:** Prepared the two-page `report-GU.pdf`, summarizing motivation, computational methods, experimental findings, and lessons learned.

**Lessons learned:** Reproducibility requires more than code that runs in the development environment. A clean installation tests whether the documented workflow is sufficient for another user, while a verified file checksum establishes which original research data produced the reported results. Separating raw research data from public derived artifacts also makes the project easier to share without introducing unnecessary dependencies.

## Remaining reproducibility and deliverables checklist

- [x] E0 implementation and tests.
- [x] E1 simulation results and metadata.
- [x] E2 performance benchmarks.
- [x] E3 cycle-aware diagnostics and results.
- [x] E4 real Partial BNN trace analysis.
- [x] Original research data SHA-256 verification.
- [x] CPU-only demonstration validated in a clean environment.
- [x] Full test suite passed (47 tests).
- [x] Final report prepared (`report-GU.pdf`).
- [ ] Final presentation and Q&A.

## Real issue log template

Use only for problems actually encountered; do not invent debugging events.

### YYYY-MM-DD — Issue

- **Observed behavior:**
- **Cause / hypothesis:**
- **Action taken:**
- **Validation / evidence:**
- **Lesson learned:**
