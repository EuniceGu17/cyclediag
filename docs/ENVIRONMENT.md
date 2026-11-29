# Environment and Reproducibility

This document describes the software environment, clean-install procedure, tests, demonstration, and research-data provenance for **CycleDiag**, the STATS 607 Advanced Statistical Computing final project.

## 1. Platform and dependency scope

CycleDiag is a **CPU-only** Python package. Its public tests and demonstration do **not** require PyTorch, CUDA, CIFAR-100, model checkpoints, access to the original GPU server, or private research data.

- **Supported Python:** 3.10–3.12, as declared in `pyproject.toml` (`>=3.10,<3.13`).
- **Development / experimental platform recorded in E1–E4 metadata:** macOS ARM64, Python 3.11.9.
- **Versions recorded for the experiments:** NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.1.
- **Other dependencies:** Matplotlib for visualization; pytest for testing; Jupyter and nbconvert for the notebook demo. See `pyproject.toml` for declared requirements and `docs/environment_versions.txt` for the complete package-version snapshot from the final tested environment.

The versions above come from the committed experiment metadata. They should **not** be interpreted as the exact versions of a separate clean-install environment unless independently confirmed against that environment's package list.

## 2. Installation and clean-environment verification

From a fresh checkout of the repository:

```bash
git clone https://github.com/EuniceGu17/cyclediag.git
cd cyclediag

# Use a supported Python interpreter (3.11 is a tested choice).
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

make install
make test
```

If the command `python3.11` is not installed, use `python3` after verifying that it reports Python 3.10, 3.11, or 3.12.

**Verification status (November 29, 2026):** The project author reports that a fresh-environment installation, the full test suite (**47 passing tests**), and the CPU-only notebook demo completed successfully. This is a locally verified workflow, **not** a claim that a GitHub Actions CI workflow has run.

## 3. Self-contained CPU demonstration

Run:

```bash
make demo
```

The Makefile executes `examples/demo.ipynb` through `jupyter nbconvert` and writes:

```text
results/demo_executed.ipynb
```

The demo covers:

1. Numerical agreement of direct and FFT-based autocorrelation (E0).
2. A small AR(1) ESS comparison (E1).
3. Direct-versus-FFT runtime behavior on small CPU workloads (E2).
4. Cycle-aware summaries and a synthetic mean-shift example (E3).
5. A view of the committed **derived** real-trace results (E4), without opening the private original CSV.

The demo uses small workloads for presentation purposes; it does **not** rerun the full Monte Carlo study or full performance benchmark. The course demo is designed to run within the 30-minute limit. Runtime depends on hardware; no specific elapsed time is claimed here because a timed measurement has not been recorded in this document.

## 4. Reproducing the full experiments

From the repository root with `.venv` installed:

```bash
make e1-full   # AR(1) ESS study: 500 replications per scenario
make e2-full   # ACF benchmark: 7 timing repetitions per scenario
make e3-full   # Synthetic cycle-mean-shift study: 50 paired replications
```

The scripts write new artifacts under `results/`, which is ignored by Git. Verified, compact summaries, figures, and JSON metadata from the original runs are committed under `docs/`:

- **E1:** `docs/e1_ess_summary.csv`, `docs/e1_run_metadata.json`.
- **E2:** `docs/e2_speedup_summary.csv`, `docs/e2_run_metadata.json`.
- **E3:** `docs/e3_summary.csv`, `docs/e3_run_metadata.json`.
- **E4:** `docs/e4_real_trace_summary.csv`, `docs/e4_run_metadata.json`.

Performance timings will vary across machines, operating systems, BLAS/FFT builds, and CPU load. Do not expect identical E2 milliseconds or speedup ratios on another computer. Running a `*-pilot` target after the corresponding full experiment may overwrite local output files of the same names.

## 5. E4 research-data provenance and SHA-256 verification

E4 analyzed a previously generated **CIFAR-100 / ResNet34 Partial BNN** diagnostic trace. The original file is stored in the remote GPU server's Partial BNN repository at:

```text
outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv
```

The analyzed local copy was named `cyclediag_real_dense_trace.csv`. Its SHA-256 checksum, recorded in `docs/e4_run_metadata.json`, is:

```text
1b808e450820d7bf3ce0b3009f7bfb04b3342d0d8e46079b9492e097064abe4e
```

**Verification: PASS (November 29, 2026).** The project author independently ran `sha256sum` on the **original file on the remote Linux GPU server** and confirmed that its SHA-256 matched the recorded checksum exactly. This establishes byte-level agreement between the original file and the copy analyzed for E4; it does not by itself establish statistical validity or sampler convergence.

To repeat the integrity check, run from the `partial-bnn` project root **on the remote server**:

```bash
sha256sum outputs/cifar100_csgmcmc_ResNet34_dense_diag/final_cycle_diagnostics/dense_trace.csv
```

The recorded E4 application contains **1,955 saved observations** and **eight selected parameter-entry traces** from **the sampling phase of final cycle index 3**. It is not a real multi-cycle analysis; see `docs/research_integration.md` for data scope and interpretation limits.

The raw `dense_trace.csv` is **not** distributed in this repository. If the original CSV is available locally, rerun the E4 adapter with:

```bash
make e4-real TRACE_CSV="/absolute/path/to/dense_trace.csv"
```

The public notebook demo remains fully runnable without the private CSV.

## 6. Recording the final environment snapshot

After activating the **same virtual environment that passed the final tests and demo**, run:

```bash
python --version
python -m pip list --format=freeze > docs/environment_versions.txt
```

The file `docs/environment_versions.txt` is a **snapshot of installed versions**, not a cross-platform lockfile. The `requirements.txt` file contains `-e .[dev]`, and `pyproject.toml` specifies dependency ranges; installation should use `make install` in the project root rather than trying to install `cyclediag==0.1.0` from a package index.

If the clean verification was performed in a *different clone*, generate the snapshot **in that clone's validated environment** and copy `environment_versions.txt` back into this repository's `docs/` directory. Check for any locally sensitive or machine-specific lines before committing.

## 7. Scope and interpretation limits

- The ESS values on real Partial BNN traces are **descriptive**. The true ESS is unknown and stationarity is not established; they do not certify convergence.
- Pooled results on the synthetic, mean-shifted E3 trajectories are explicitly labeled **pseudo-ESS**.
- FFT improves the computational cost of obtaining autocorrelations; it does not by itself make an ESS estimator statistically unbiased.
- Experimental metadata records the source data, random seeds, parameter settings, and package/platform versions where applicable.
