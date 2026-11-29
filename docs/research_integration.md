# E4 Research Integration — Existing Partial BNN Dense Trace

## Status and provenance

**Status:** Analysis of existing real research traces completed; original Partial BNN training code has **not** been changed by this work.

- The researcher identified the original output as `outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv` in the Partial BNN research output tree.
- The CycleDiag run metadata records a copied input named `cyclediag_real_dense_trace.csv` with SHA-256 `1b808e450820d7bf3ce0b3009f7bfb04b3342d0d8e46079b9492e097064abe4e`.
- Raw CSV is not included in this repository. Results are recorded under `docs/e4_*.csv`, `docs/e4_*.json` and `docs/e4_*.png`.
- Reported environment: Python 3.11.9, macOS ARM64, NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1.

## Original research data integrity verification

### Status: VERIFIED — November 29, 2026.

The original research file is stored on the remote GPU server under the Partial BNN repository:

```bash
outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv
```

The SHA-256 checksum was computed directly on the remote server using:

```bash
sha256sum outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv
```

SHA-256:

```bash
1b808e450820d7bf3ce0b3009f7bfb04b3342d0d8e46079b9492e097064abe4e
```

The computed checksum exactly matched the value stored in docs/e4_run_metadata.json. The comparison returned PASS, confirming that the original research file and the copy analyzed by CycleDiag are byte-identical.

The verification was performed by the project author on the remote research server. Raw research data are not included in the public repository; only the derived summaries, figures, and provenance metadata are committed.

## Method and actual data scope

The original `partial_bnn/experiments/cifar_csgmcmc_dense_diagnostics.py` recorder saves **only the sampling phase of the final cycle**. Its `cycle_phase` column is numeric rather than a string phase name. CycleDiag's E4 adapter therefore constructs the `sampling` label from the known recorder behavior, validates that `cycle_index` is constant, and does **not** concatenate different cycles.

The committed E4 analysis contains **1,955 saved observations from cycle index 3**, covering **eight** selected individual entries from `conv1.weight`, `layer1.0.conv1.weight` and `layer2.0.conv1.weight`. The selected entries are a subset of recorded parameter statistics and must not be described as all model parameters. The unit of ACF lag is the **interval between saved observations** (which may differ from a single optimizer update).

For each trace, the adapter reports mean, standard deviation, lag-1 ACF, two legacy ESS estimators, capped Geyer ESS, full-candidate-ACF Geyer ESS, and an interpretation warning. It invokes the same `diagnose()` API demonstrated on synthetic data.

## Observations

| Metric | Observed across eight selected entries |
| --- | --- |
| Lag-1 ACF | 0.9884–0.9976 |
| Legacy Dense ESS | 23.21–27.27 |
| Geyer Full ESS | 3.48–14.92 |
| Paired comparison | Full ESS below Legacy Dense ESS in all eight cases |
| Median paired percentage decrease | ~73.5% |

Example: `conv1.weight::entry[0]` has lag-1 ACF 0.997605, Legacy Dense ESS 23.207 and Geyer Full ESS 3.512. See [full comparison](e4_real_trace_summary.csv), [run metadata](e4_run_metadata.json), [scatter figure](e4_ess_comparison.png), and [trace/ACF examples](e4_trace_acf_examples.png).

## Interpretation and limitations

This is an **applied diagnostic workflow** rather than a ground-truth statistical validation study:

- E1 offers a known finite-N ESS reference on stationary AR(1); E4 does not have a known theoretical ESS for the selected BNN traces.
- High lag-1 sample autocorrelation indicates strong dependence between **adjacent saved observations**; it does not by itself establish convergence, stationarity, or the quality of posterior exploration.
- The cSG-MCMC sampling schedule may be time-varying. Reported ESS estimates should be treated as **descriptive** rather than formal guarantees of effective independent samples.
- The last-cycle trace does not establish multi-cycle behavior. Cycle-aware methodology is illustrated quantitatively in E3's synthetic stress test.
- No retraining, GPU inference, or modification to `partial_bnn` is needed to reproduce the summary from an existing CSV; the CPU-only public demo reads committed E4 summary data, not the private raw input.

## Reproduce E4 (requires the original private CSV)

```bash
make e4-real TRACE_CSV="/absolute/path/to/partial_bnn/outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv"
```

Compare `results/e4/e4_run_metadata.json` SHA-256 and selected trace names with the committed `docs/e4_run_metadata.json` before comparing results. Do not commit raw training data without reviewing permissions and privacy.
