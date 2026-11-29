# E4 — Apply CycleDiag to existing Partial BNN research traces

## Purpose and scientific scope

E0–E3 have shown that the package performs reproducible ACF/ESS comparisons and handles cycle metadata. **E4 closes the loop with the user's existing research.** The recommended route is to load an already saved `dense_trace.csv` from `partial_bnn`, compute side-by-side legacy and CycleDiag ESS summaries, and save a small figure and metadata snapshot. It does not train a model or require a GPU.

**Important:** This is descriptive analysis of sampling-phase traces. The CSV was produced by a time-varying cSG-MCMC schedule; conventional ESS is **not** a convergence proof. There is no exact theoretical ESS for these observed parameter trajectories, so differences between legacy and Geyer estimates are *not* evidence that one method is statistically correct.

## Verified structure of the original research CSV

From `EuniceGu17/partial_bnn`, `experiments/cifar_csgmcmc_dense_diagnostics.py`:

- Output: `.../final_cycle_diagnostics/dense_trace.csv`.
- Recorder **only saves the sampling phase of the final cycle**, as controlled by `in_final_cycle(global_step)` and `in_sampling_phase(phase)`.
- `cycle_index` is the selected cycle ID. `cycle_phase` is a **numeric position** within a cosine schedule, *not* a string such as `sampling`.
- Columns include `sample_index`, `global_step`, `epoch`, `batch_idx`, `cycle_index`, `cycle_phase`, `sampling_phase_progress`, `learning_rate`, `minibatch_loss`, `minibatch_accuracy`, plus parameter statistics named like `layer4.0.conv1.weight::entry[0]`, `linear.weight::norm`, etc.
- Values may be sampled at a `diagnostic_stride`; time lags in the saved array represent **saved observations**, not necessarily consecutive optimizer steps.

The E4 adapter uses the documented recorder behavior to construct `meta = {'cycle': cycle_index, 'phase': 'sampling'}`. It rejects CSVs spanning multiple cycles instead of falsely claiming a cycle-aware multi-cycle analysis.

## Step 1. Add the patch to the existing CycleDiag repo

From the actual local repo root, after confirming your working tree is clean:

```bash
git pull --ff-only origin main
git status --short
# Copy the files in this patch to their corresponding paths.
python -m pytest tests/test_e4_real_trace.py -v
make test
```

The `test_e4_real_trace.py` fixture uses a **synthetic CSV with the real recorder's column schema**. Passing this test verifies the interface, but does not constitute real-data validation.

## Step 2. Locate an existing real dense trace

On the machine or cluster that has the research outputs:

```bash
# Replace this directory with your actual research output root.
find outputs -name dense_trace.csv -print

# Inspect one candidate, without loading the full file.
head -n 2 /actual/path/to/final_cycle_diagnostics/dense_trace.csv
wc -l /actual/path/to/final_cycle_diagnostics/dense_trace.csv
```

If the file lives on the cluster, transfer a copy to your laptop via the method you normally use (VS Code Remote, SFTP, or `scp`). For instance, substituting your **real** account and login host:

```bash
scp 'YOUR_USERNAME@YOUR_ACTUAL_LOGIN_HOST:/absolute/research/output/final_cycle_diagnostics/dense_trace.csv' \
    ~/Downloads/cyclediag_real_dense_trace.csv
```

Avoid committing raw training outputs. Keep the raw CSV in `~/Downloads/` or another private location outside the `cyclediag` repo.

## Step 3. Check the original CSV columns and row counts locally

```bash
python - <<'PY'
import pandas as pd
from pathlib import Path
p = Path('~/Downloads/cyclediag_real_dense_trace.csv').expanduser()
df = pd.read_csv(p, nrows=5)
print('First columns:', df.columns[:12].tolist())
print('Parameter examples:', [c for c in df.columns if '::entry[' in c][:8])
print('Preview shape:', df.shape)
PY
```

If no `::entry[` traces exist, the adapter will fall back to other parameter-statistic columns containing `::`. If `cycle_index` has multiple values, this particular adapter is intentionally not suitable for the data—use `diagnose()` with actual cycle/phase metadata instead.

## Step 4. Run the real-data E4 analysis

```bash
make e4-real TRACE_CSV="$HOME/Downloads/cyclediag_real_dense_trace.csv"
# Or directly:
python experiments/e4_real_trace.py \
    --trace-csv "$HOME/Downloads/cyclediag_real_dense_trace.csv" \
    --out-dir results/e4 --max-traces 8 --max-plots 3
```

For an exact named column:

```bash
python experiments/e4_real_trace.py \
    --trace-csv "$HOME/Downloads/cyclediag_real_dense_trace.csv" \
    --column 'layer4.0.conv1.weight::entry[0]'
```

Only use an exact `--column` value that is **actually present** in your CSV.

### Outputs

```text
results/e4/
├── e4_real_trace_summary.csv
├── e4_ess_comparison.png
├── e4_trace_acf_examples.png
└── e4_run_metadata.json
```

The summary contains `trace_name`, `cycle_index`, `n`, `mean`, `std`, `lag1_acf`, `ess_legacy_geweke`, `ess_legacy_dense`, `ess_geyer_capped`, `ess_geyer_full`, and `warning`.

`e4_ess_comparison.png` shows a scatter plot of the old Dense ESS versus CycleDiag Full ESS, with a 45° equality reference line. It **illustrates method disagreement**; it does not identify a correct answer for these real traces.

`e4_trace_acf_examples.png` shows selected parameter traces against `global_step` and their sampling-phase ACFs. The ACF's lag unit is number of saved observations, not necessarily optimizer iterations.

`e4_run_metadata.json` includes the source file's SHA-256 and the chosen columns, without copying the raw data into the repository.

## Step 5. Interpret E4 honestly

Questions to answer:

1. Which saved parameter statistics were selected? Are they individual entries or aggregates such as norms?
2. How many saved observations were available, and at what `diagnostic_stride`?
3. Did the legacy and new ESS estimates differ? By how much, and for which traces?
4. Do any traces visibly drift or have very slowly decaying ACFs? If so, caution that ESS's stationary-chain interpretation may be inappropriate.
5. Does your current dense CSV show multiple cycles? **It should not**, according to the recorder; do not claim that E4 demonstrates cross-cycle inference.

Suggested presentation description:

> I connected the diagnostic package back to existing sampling-phase parameter traces from my Partial BNN research. The pipeline reproduced the legacy and standardized ESS summaries and visualized their autocorrelation. This demonstrates practical integration, while the estimates remain descriptive because the cyclical algorithm uses a changing learning rate.

## Step 6. Commit only reviewed E4 evidence

```bash
# Only after actually running the real trace and reviewing the outputs:
cp results/e4/e4_ess_comparison.png docs/e4_ess_comparison.png
cp results/e4/e4_trace_acf_examples.png docs/e4_trace_acf_examples.png
cp results/e4/e4_real_trace_summary.csv docs/e4_real_trace_summary.csv
cp results/e4/e4_run_metadata.json docs/e4_run_metadata.json

# Review before commit; do NOT add the raw dense_trace.csv.
git status --short
make test
git add README.md REFLECTION.md Makefile experiments/e4_real_trace.py \
    tests/test_e4_real_trace.py docs/E4_GUIDE.md docs/e4_*.png \
    docs/e4_real_trace_summary.csv docs/e4_run_metadata.json
git commit -m 'Apply CycleDiag to existing Partial BNN sampling traces'
git push origin main
```

The `README.md` and `REFLECTION.md` files supplied with the starter patch **do not** claim real-data E4 completion; add the observed findings after the actual run.

## Fallback when no real CSV exists

Do not try to reconstruct or invent a BNN trace. Instead, make a small tested integration into the research code:

1. In `partial_bnn`, open `experiments/analyze_dense_csgmcmc_trace.py`. This script already loops through `trace_names` and calculates the legacy `ess` before assembling each results dictionary.
2. Install your local CycleDiag in the environment used to run that analysis (`python -m pip install -e /absolute/path/to/cyclediag`), or otherwise make it available as a documented dependency.
3. Near the imports, add `from cyclediag import ess_geyer`.
4. In the existing `for name in trace_names:` loop, **keep** `ess = effective_sample_size(x)` as the historical result, then add:

```python
new_ess = (
    ess_geyer(x)
    if len(x) >= 20 and np.any(x - x.mean())
    else float('nan')
)
```

5. Add `'ess_cyclediag_full': new_ess` to the existing `results.append({...})` dictionary, leaving the legacy `ess` untouched. This makes the old/new comparison explicit without breaking historical columns.
6. Use a small deterministic test fixture conforming to the analyzer's input schema, run the analysis without retraining a BNN, and verify that its result CSV has both columns. Commit the modified research code, test and docs to `partial_bnn` only after checking behavior.

This fallback creates a **real code-level integration** even if actual research data are unavailable. Do not claim a measured real-trace improvement unless the analyzer has truly run on a saved trace.

## Remaining project work

After E4, implement `examples/demo.ipynb` containing CPU-only E0 ACF correctness, a small AR(1) E1 ESS comparison, one E3 cycle-aware `diagnose()` example and optionally a pointer to the E4 outputs. Verify fresh-environment reproduction within the course's under-30-minute demonstration requirement. Then prepare the 5-minute presentation and 1–3 page final report.
