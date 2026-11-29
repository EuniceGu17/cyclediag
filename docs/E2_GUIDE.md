# E2 — ACF Computational Benchmark: Implementation and Explanation

This guide accompanies `experiments/e2_acf_benchmark.py` and `tests/test_e2_benchmark.py` and matches CycleDiag v3.

## Why E2 exists

E1 concerns the **statistical difference between ESS estimation conventions**. E2 concerns the **cost of calculating the same ACF**. A faster routine has no scientific value if it silently changes centering, normalization, lag definitions, or numerical results.

## Three full-lag methods

1. **Direct `np.dot`:** for each lag `k`, compute a dot product of two overlapping centered slices; the full-lag complexity is approximately `O(N^2)`. The inner product is performed by NumPy, not by a slow Python inner element loop.
2. **Custom FFT:** compute the zero-padded real FFT of the centered trace, inverse-transform `F * conj(F)`, and normalize by the lag-zero value. Full-lag complexity is `O(N log N)`.
3. **SciPy auto:** call `scipy.signal.correlate(z,z,mode="full",method="auto")` and select nonnegative lags, normalizing by zero lag. This is a comparison to a mature library; it may select direct or FFT internally.

**Definition matched by all three:**

$$
\widehat{\rho}(k)=
\frac{\sum_{t=1}^{N-k}(x_t-\bar{x})(x_{t+k}-\bar{x})}
{\sum_{t=1}^{N}(x_t-\bar{x})^2}.
$$

## Two separate comparisons

**Full lag:** `L=N-1`, `N={512,2048,4096,8192}`, compare all three methods. They return the same number of lags and calculate the same ACF.

**Limited lag:** at each `N`, use distinct `L` from `{10,50,floor(sqrt(N)),N-1}`. Compare the two custom implementations. Note that the custom FFT still computes a full padded transform; its result is sliced after the transform. Direct ACF can avoid work on unused lags. **SciPy `mode="full"` is not falsely advertised as an `L`-lag specialized algorithm**.

## Protocol

- Generate each input array once with the recorded seed.
- Verify results are numerically consistent using `np.testing.assert_allclose` BEFORE timing.
- Warm up, then collect elapsed times with `perf_counter`.
- Final runs use seven timings per method; report **median** and 25th/75th percentiles.
- Include function call, input validation and ACF calculation in timings for all methods.
- Exclude random-data generation, imports, file output and plotting.
- Keep other heavy CPU workloads closed when measuring on your Mac.
- Never assert that FFT must win: benchmarks measure machine- and version-specific behavior.

$$
\mathrm{Speedup}=\frac{\operatorname{median}(T_{\mathrm{direct}})}{\operatorname{median}(T_{\mathrm{FFT}})}.
$$

Speedup above 1 means FFT was faster **for the tested workload**; below 1 means direct was faster.

## Step-by-step local commands

From the existing `cyclediag` repo root, with `.venv` activated:

```bash
# 1. Copy the patch's E2 script, test file, and Makefile to matching paths.
git status --short

# 2. Run all previous and new tests.
make test
python -m pytest tests/test_e2_benchmark.py -v

# 3. Verify the experimental pipeline with a tiny workload.
make e2-pilot
ls -lh results/figures results/tables
cat results/tables/e2_run_metadata.json

# 4. Run the full, 7-repeat benchmark.
make e2-full

# 5. Inspect the full-lag result and the crossover patterns.
open results/figures/acf_full_lag_runtime.png
open results/figures/acf_limited_lag_runtime.png
python - <<'PY'
import pandas as pd
s = pd.read_csv('results/tables/e2_speedup_summary.csv')
print(s[s.scope == 'full_lag'].round(3).to_string(index=False))
print('\nLimited-lag, L=10:')
print(s[(s.scope == 'limited_lag') & (s.max_lag == 10)].round(3).to_string(index=False))
PY

# 6. Only after review, copy a small, version-controlled result snapshot.
cp results/figures/acf_full_lag_runtime.png docs/e2_acf_full_lag_runtime.png
cp results/figures/acf_limited_lag_runtime.png docs/e2_acf_limited_lag_runtime.png
cp results/tables/e2_speedup_summary.csv docs/e2_speedup_summary.csv
cp results/tables/e2_run_metadata.json docs/e2_run_metadata.json

# 7. Record actual findings in REFLECTION, then commit/push.
make test
git diff --stat
git add README.md REFLECTION.md Makefile experiments/e2_acf_benchmark.py tests/test_e2_benchmark.py docs/
git commit -m 'Benchmark direct FFT and SciPy autocorrelation methods'
git push origin main
```

**Important:** `make e2-pilot` and `make e2-full` produce identical filenames and overwrite one another. If you run the pilot AFTER the full benchmark, rerun the full benchmark before copying results to `docs/`.

## Inspect artifacts

```
results/figures/acf_full_lag_runtime.png
results/figures/acf_limited_lag_runtime.png
results/tables/e2_benchmark_results.csv
results/tables/e2_speedup_summary.csv
results/tables/e2_run_metadata.json
```

- `e2_benchmark_results.csv`: one row per method, `N` and `L`; median and IQR in milliseconds, numerical maximum error.
- `e2_speedup_summary.csv`: pivoted timing table and `direct_over_fft` ratio.
- `e2_run_metadata.json`: seed, repetitions, hardware architecture, software versions, and what timing includes/excludes.

## What to explain in your 5-minute presentation

> For a long trajectory, the direct full-lag ACF needs a separate dot product for each lag, so its work grows roughly quadratically. Zero-padded FFT computes the same autocorrelation in O(N log N) time. I verified numerical equivalence against direct correlation and SciPy, then measured median runtime across seven repeated runs. Importantly, direct calculation can still win when only a few lags are requested, so the benchmark identifies **when** the optimization is useful rather than claiming FFT is always faster.

## Possible Q&A

**Why does FFT require zero-padding?** Without sufficient padding, the Fourier method computes circular correlation; the end of the series wraps around and changes long-lag terms.

**Why include SciPy?** It is a mature baseline. The goal is a reproducible, transparent workflow with matched conventions, not to claim a new FFT algorithm.

**Why time only after correctness tests?** Otherwise faster output may arise from different statistical definitions or a programming bug.

**Why do small-lag results differ?** Direct needs `O(NL)` work when only `L` lags are requested, while this FFT implementation transforms a zero-padded sequence even if the caller only wants ten lags.

**Does E2 prove the ESS estimate is more accurate?** No. E2 evaluates computational efficiency and numerical equivalence of ACF calculation; E1 separately evaluates ESS estimation conventions.

**How do benchmark environments matter?** CPU, NumPy/SciPy builds, thread settings, OS load and cache behavior can affect timing. State hardware/software and refrain from promising identical speedups elsewhere.
