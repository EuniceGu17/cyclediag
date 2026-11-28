# Phase 2 drop-in files for CycleDiag

This folder is a **starter patch, not a replacement Git repository**.
Verified against `EuniceGu17/cyclediag` (main, commit `1b67c65`) and legacy partial_bnn commit `22a600fe5d0d5fd638deb51dbee784f93efbf8e0`.

1. Back up or commit current local changes if any.
2. Copy `src/cyclediag/{ess.py,legacy.py,simulation.py,__init__.py}` into your existing repo.
3. Copy `tests/{test_ess.py,test_legacy.py,test_simulation.py}`.
4. Copy `experiments/e1_ess_comparison.py`.
5. Optionally copy the Makefile to add `make e1-pilot` and `make e1-full`.
6. **Do not overwrite your `acf.py`**. The `acf.py` included here is an exact functional copy of the reviewed starting code for isolated verification.
7. Run `make test`, then `make e1-pilot`.
8. Inspect `results/tables` and `results/figures` before scaling up to `make e1-full`.

The research legacy functions are behavior-preserving adaptations, not recommended diagnostic estimators.
The output `ess_mc_empirical` is a noisy Monte Carlo reference, **not the exact ESS**.
