import pandas as pd
import pytest
from experiments.e3_cycle_dose_response import run_experiment


def test_e3_tiny_run(tmp_path):
    raw, summary = run_experiment(reps=3,cycle_length=40,phi=0.3,seed=9,out_dir=tmp_path)
    assert len(raw)==12  # 3 paired replicates x 4 delta levels
    assert list(summary.delta)==[0,0.25,0.5,1.0]
    assert set(summary.valid_count)=={3}
    for _, block in raw.groupby("rep"):
        import numpy as np
        np.testing.assert_allclose(block.per_cycle_ratio_to_delta0, 1.0, rtol=1e-10, atol=1e-10)
    assert (raw.loc[raw.delta==0,"pooled_ratio_to_delta0"]==1).all()
    assert (tmp_path/"figures"/"e3_dose_response.png").exists()
    assert (tmp_path/"figures"/"e3_trace_example.png").exists()
    assert (tmp_path/"tables"/"e3_run_metadata.json").exists()
    diagnostic=pd.read_csv(tmp_path/"tables"/"e3_diagnostic_example.csv")
    assert "warning" in diagnostic.columns


def test_e3_rejects_bad_parameters(tmp_path):
    with pytest.raises(ValueError):
        run_experiment(reps=1,out_dir=tmp_path)
