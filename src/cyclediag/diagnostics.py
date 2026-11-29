"""High-level, descriptive sampling-trace diagnostic summaries."""

import warnings
import numpy as np
import pandas as pd

from .acf import acf_fft
from .ess import ess_geyer
from .segmentation import segment_cycles


def _describe(x, *, scope, cycle, phase):
    x = np.asarray(x, dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        lag1 = float(acf_fft(x, max_lag=1)[1]) if x.size >= 2 else float("nan")
        ess = float(ess_geyer(x)) if x.size >= 2 else float("nan")
    flags = [str(w.message) for w in caught]
    if scope == "pooled":
        flags.append("Descriptive pseudo-ESS only: pooled phases/cycles may be nonstationary")
    elif scope == "per_cycle":
        flags.append("Within-segment ESS is descriptive; stationarity not established")
    else:
        flags.append("ESS assumes appropriate stationarity/weak dependence")
    return {
        "scope": scope,
        "cycle": cycle,
        "phase": phase,
        "n": int(x.size),
        "mean": float(x.mean()) if x.size else float("nan"),
        "std": float(x.std(ddof=0)) if x.size else float("nan"),
        "lag1_acf": lag1,
        "ess": ess,
        "warning": "; ".join(flags),
    }


def diagnose(trace, meta=None, phase="sampling", include_pooled=True):
    """Return a DataFrame of trace or contiguous per-cycle summaries.

    With metadata, select `phase`, summarize each contiguous cycle block,
    and optionally append a pooled, clearly labeled *pseudo*-ESS row.
    This function makes no convergence claim.
    """
    x = np.asarray(trace, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("trace must be a finite 1-D array of length >=2")
    if meta is None:
        return pd.DataFrame([_describe(x, scope="full_trace", cycle=None, phase="all")])
    blocks = segment_cycles(x, meta, phase=phase)
    if not blocks:
        raise ValueError("no segments match requested phase")
    rows = [
        _describe(seg.values, scope="per_cycle", cycle=seg.cycle, phase=seg.phase)
        for seg in blocks
    ]
    if include_pooled:
        pooled = np.concatenate([seg.values for seg in blocks])
        rows.append(_describe(pooled, scope="pooled", cycle=None, phase=phase or "all"))
    return pd.DataFrame(rows)
