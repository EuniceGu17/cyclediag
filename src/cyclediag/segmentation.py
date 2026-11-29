"""Split a trace on contiguous cycle/phase metadata boundaries."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Segment:
    cycle: object
    phase: str
    start: int
    stop: int  # exclusive
    values: np.ndarray


def segment_cycles(trace, metadata, phase="sampling"):
    """Extract contiguous segments matching a phase (or all if phase=None).

    Parameters
    ----------
    trace : 1-D array with length N
    metadata : pandas.DataFrame with N rows and 'cycle', 'phase' columns
    phase : str or None
        Select only this phase, or include all phases.

    Notes
    -----
    A later block with the same (cycle, phase) label remains a distinct
    segment, because segmentation is based on contiguous chronology.
    """
    x = np.asarray(trace, dtype=float)
    if x.ndim != 1 or x.size < 1 or not np.all(np.isfinite(x)):
        raise ValueError("trace must be nonempty, finite and one-dimensional")
    if not isinstance(metadata, pd.DataFrame) or not {"cycle", "phase"}.issubset(metadata.columns):
        raise ValueError("metadata must be a DataFrame with cycle and phase columns")
    if len(metadata) != x.size:
        raise ValueError("metadata length must match trace length")
    if metadata[["cycle", "phase"]].isna().any().any():
        raise ValueError("cycle/phase metadata cannot be missing")
    if phase is not None and not isinstance(phase, str):
        raise ValueError("phase must be a string or None")
    cycles = metadata["cycle"].to_numpy()
    phases = metadata["phase"].astype(str).to_numpy()
    boundaries = [0]
    for idx in range(1, x.size):
        if cycles[idx] != cycles[idx - 1] or phases[idx] != phases[idx - 1]:
            boundaries.append(idx)
    boundaries.append(x.size)
    output = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        this_phase = str(phases[start])
        if phase is not None and this_phase != phase:
            continue
        output.append(Segment(
            cycle=cycles[start].item() if isinstance(cycles[start], np.generic) else cycles[start],
            phase=this_phase,
            start=start,
            stop=stop,
            values=x[start:stop],
        ))
    return output
