# CycleDiag

Reliable and Efficient Diagnostics for Cyclical SG-MCMC.

## Overview

CycleDiag is a lightweight Python toolkit for evaluating autocorrelation computation and effective sample size estimation in cyclical SG-MCMC research.

The project focuses on:

1. ESS estimation and truncation strategies.
2. Efficient ACF computation using FFT.
3. Cycle-aware diagnostic summaries.
4. Reproducible statistical computing workflows.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Testing
```bash
make test
```

## Project Status
Development in progress.

Current stage: ACF numerical correctness.

## Research Background
This project was motivated by inconsistent ESS implementations in an existing Partial BNN research codebase.

## Limitations
ESS should not be interpreted as proof of convergence for nonstationary cyclical sampling trajectories.

