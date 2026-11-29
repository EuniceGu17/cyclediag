import numpy as np
import pandas as pd
import pytest
from cyclediag.segmentation import segment_cycles


def test_cycle_and_phase_metadata_split_contiguous_blocks():
    x = np.arange(10, dtype=float)
    meta = pd.DataFrame({
        "cycle": [0,0,0,0,0,1,1,1,1,1],
        "phase": ["exploration","exploration","sampling","sampling","sampling",
                  "exploration","sampling","sampling","sampling","sampling"],
    })
    segments = segment_cycles(x, meta, phase="sampling")
    assert [(s.cycle, s.start, s.stop) for s in segments] == [(0,2,5), (1,6,10)]
    np.testing.assert_array_equal(segments[0].values, [2.0,3.0,4.0])


def test_irregular_cycle_lengths_and_all_phases():
    x = np.arange(7, dtype=float)
    meta = pd.DataFrame({"cycle":[0,0,1,1,1,2,2], "phase":["sampling"]*7})
    segs = segment_cycles(x,meta,phase=None)
    assert [(s.start,s.stop) for s in segs] == [(0,2),(2,5),(5,7)]


@pytest.mark.parametrize("bad", ["missing", "length", "nan"])
def test_invalid_metadata(bad):
    x = np.arange(5, dtype=float)
    meta = pd.DataFrame({"cycle":[0]*5,"phase":["sampling"]*5})
    if bad == "missing":
        meta = meta.drop(columns="phase")
    if bad == "length":
        meta = meta.iloc[:4]
    if bad == "nan":
        meta.loc[1, "phase"] = None
    with pytest.raises(ValueError):
        segment_cycles(x,meta)
