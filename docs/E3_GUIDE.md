# E3 — Cycle-aware dose–response: method, implementation, interpretation

This document describes the implemented E3 cycle-aware dose–response experiment, including its statistical design, reproducibility workflow, and interpretation limits. Verified results are available in `docs/e3_summary.csv` and the accompanying figures. The patch has been checked independently but must be run and reviewed in the user's Mac repository. Keep E2 results and source files unchanged.

## Research question

When independently generated, locally autocorrelated sampling segments have different means, how does naive pooling change descriptive autocorrelation/ESS calculations relative to analyses that respect segment boundaries?

**Not** a cSG-MCMC sampler, not a test of multimodal exploration, and not a valid global ESS for a nonstationary mixture of segments.

## Controlled model

For replication `r`, cycle `c`, and within-cycle time `t`, first simulate **independent stationary AR(1) residual segments**:

$$
Z_{r,c,t}=\phi Z_{r,c,t-1}+\varepsilon_{r,c,t},\quad
\varepsilon_{r,c,t}\overset{iid}{\sim}N(0,1),\quad \phi=0.3.
$$

The stationary variance is `1/(1-phi**2)`. Use four segments and means

$$
X^{(\delta)}_{r,c,t}=Z_{r,c,t}+\delta\,a_c,\quad
(a_1,a_2,a_3,a_4)=(-3,-1,1,3),\quad
\delta\in\{0,.25,.5,1\}.
$$

**Important pairing:** for a fixed replication `r`, every dose reuses exactly the same `Z` array. Changing only the means permits a controlled comparison. Using new random noise at each dose would add avoidable Monte Carlo variation.

## Why the variance share matters

For equal-length segments, define the mean of cycle `c` as `m_c` and the grand mean as `m`. Using *population* variances (ddof=0),

$$
\underbrace{\operatorname{Var}(X)}_{\text{total}}
=\underbrace{\frac1C\sum_c\operatorname{Var}(X\mid c)}_{\text{within}}
+\underbrace{\frac1C\sum_c(m_c-m)^2}_{\text{between}}.
$$

The horizontal axis is the **empirical between/total variance share**. It need not equal zero at `delta=0`, because finite-sample cycle means fluctuate. For this model the theoretical population share for a randomly selected cycle is approximately `5*delta**2 / (1/(1-phi**2)+5*delta**2)`; the actual figure uses the empirical median share.

## Three displayed metrics

1. **Pooled descriptive pseudo-ESS:** flatten the four sampling segments and compute the same Geyer-style number. Since shifted segments need not form one stationary chain, label this *pseudo-ESS*; it is not a valid inferential ESS/convergence certificate.
2. **Within-cycle ESS:** compute each segment separately using `ess_geyer`, then take their median. It should be (numerically) unchanged under constant mean shifts. That invariance is a **sanity check**, not evidence of cSG-MCMC convergence.
3. **Ratio to delta=0:** divide every replication's pooled pseudo-ESS by **its own** paired delta=0 result, then aggregate ratios across replications (median and IQR). This controls for underlying random paths. Per-cycle ratios use the same paired strategy.

The plot does **not** establish a universal functional relationship between the variance share and global ESS: the cycle order and dependence structure also affect autocorrelation.

## New high-level API

- `segment_cycles(trace, metadata, phase='sampling')`: splits contiguous regions on changes in `cycle` and/or `phase`, respecting order, with explicit `start` and exclusive `stop` positions.
- `diagnose(trace, meta=None, phase='sampling', include_pooled=True)`: returns a pandas DataFrame of descriptive summaries (N, mean, std, lag-1 ACF, ESS, and an interpretive warning). For metadata it includes per-segment rows and an optional *pooled* row explicitly labeled pseudo-ESS.
- `simulate_cycle_panel(...)`: returns AR(1) residual segments with shape `(replications, cycles, length)`.
- `between_cycle_variance_share(segments)`: returns between/total fraction, within, between, and total variance.

The API currently accepts one selected parameter trace at a time, not an entire high-dimensional parameter tensor.

## Local setup and execution

Copy the files included in the patch into the corresponding paths inside the existing `cyclediag` repository, after checking your working tree is clean:

```bash
git pull --ff-only origin main
git status --short
# Copy the patch files as instructed in PATCH_NOTES.md.
make test
python -m pytest tests/test_segmentation.py tests/test_diagnostics.py tests/test_e3_experiment.py -v
make e3-pilot
```

Pilot parameters: `R=6`, `cycle_length=120`, `phi=0.3`. Verify the CSV/figure paths, the dose levels, the variance identity, the explicit warnings, and the paired control values. **Do not interpret pilot medians as finalized estimates.**

Then:

```bash
make e3-full
open results/figures/e3_dose_response.png
open results/figures/e3_trace_example.png
cat results/tables/e3_run_metadata.json
python - <<'PY'
import pandas as pd
x=pd.read_csv('results/tables/e3_summary.csv')
print(x[['delta','between_share_median','pooled_ratio_median',
         'pooled_ratio_q25','pooled_ratio_q75','per_cycle_ratio_median',
         'valid_count']].to_string(index=False))
PY
```

Full default: `R=50`, 4 cycles of 500 AR(1) observations, `phi=0.3`, the four delta levels, seed `2026`. The full run **overwrites** pilot output names.

Outputs:

```text
results/figures/e3_dose_response.png
results/figures/e3_trace_example.png
results/tables/e3_raw.csv
results/tables/e3_summary.csv
results/tables/e3_run_metadata.json
results/tables/e3_diagnostic_example.csv
```

Only after inspecting the full local run, copy a compact snapshot into `docs/` and update the E3 status in README / REFLECTION:

```bash
cp results/figures/e3_dose_response.png docs/e3_dose_response.png
cp results/figures/e3_trace_example.png docs/e3_trace_example.png
cp results/tables/e3_summary.csv docs/e3_summary.csv
cp results/tables/e3_run_metadata.json docs/e3_run_metadata.json
cp results/tables/e3_diagnostic_example.csv docs/e3_diagnostic_example.csv
make test
git add README.md REFLECTION.md Makefile src/cyclediag/ experiments/e3_cycle_dose_response.py tests/ docs/
git commit -m 'Add cycle-aware diagnostic summaries and E3 dose response'
git push origin main
```

## Interpreting results for presentation

The figure compares paired dose levels. If the pooled pseudo-ESS drops while each cycle's estimated ESS is unchanged, the full-sequence autocorrelation is responding to *between-cycle mean shifts*, not solely to the local temporal correlation within segments. The example illustrates **why pooled analysis can conflate effects**; it **does not prove** sampler quality, mixing, or convergence.

Suggested 30-second spoken explanation:

> I reused the same AR(1) residual samples across four conditions and gradually shifted the means of four synthetic sampling segments. This preserves within-segment autocorrelation but increases between-cycle variance. The pooled ESS-like statistic changed markedly, even though the per-cycle ESS remained nearly constant. This shows why we need metadata-aware summaries rather than interpreting a single pooled number as sampling quality.

### Likely Q&A

**Did you make the effect obvious by constructing shifted means?** Yes, deliberately: it is a controlled stress test of a diagnostic workflow. The question is how the statistic responds *quantitatively* to a known perturbation, not whether cSG-MCMC naturally produces those segments.

**Why is per-cycle ESS almost unchanged?** Centering removes a constant shift; ACF and the derived ESS estimator are shift invariant. We recompute the estimates and test that invariance.

**Why is pooled ESS called pseudo-ESS?** Concatenating heterogeneous mean-shifted segments can violate stationarity assumptions used to interpret ESS as effective information in an MCMC estimator.

**Does total-variance share determine ESS by itself?** No. Ordered transitions, dependence within segments, segment sizes and the truncation rule also matter. The curve is conditional on the chosen design.

**Where does a real Partial BNN fit?** E4 will run the same API on an existing dense trace or integrate it back into the research repository; no GPU is required for E3.
