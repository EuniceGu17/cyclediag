"""Small, CPU-only schema checks; synthetic fixture is NOT an E4 real-data result."""
import json
import numpy as np
import pandas as pd
import pytest
from experiments.e4_real_trace import run_real_trace, select_parameter_columns


def _fixture(path, n=160, cycles=False):
    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "sample_index": np.arange(n),
        "global_step": 100 + np.arange(n) * 2,
        "cycle_index": np.where(np.arange(n)<n//2, 3, 4) if cycles else np.full(n, 3),
        "cycle_phase": np.linspace(.7, .99, n),  # numeric, NOT 'sampling'
        "sampling_phase_progress": np.linspace(0, 1, n),
        "learning_rate": np.linspace(.0001, .00001, n),
        "minibatch_loss": np.linspace(0.9, 0.1, n),
        "layer4.0.conv1.weight::entry[0]": rng.normal(size=n),
        "linear.weight::entry[11]": rng.normal(size=n),
        "linear.bias::mean": rng.normal(size=n),
    })
    df.to_csv(path, index=False)
    return df


def test_e4_adapter_generates_summary_and_plots(tmp_path):
    path = tmp_path / "dense_trace.csv"
    _fixture(path)
    result = run_real_trace(path, tmp_path / "outputs", max_traces=2, max_plots=1)
    assert len(result) == 2
    assert result.n.tolist() == [160, 160]
    assert result.trace_name.str.contains("::entry").all()
    assert result.ess_geyer_full.notna().all()
    assert (tmp_path / "outputs" / "e4_ess_comparison.png").is_file()
    assert (tmp_path / "outputs" / "e4_trace_acf_examples.png").is_file()
    meta = json.loads((tmp_path / "outputs" / "e4_run_metadata.json").read_text())
    assert meta["cycle_index"] == 3
    assert meta["n_saved_observations"] == 160
    assert "numeric" in meta["phase_assumption"]


def test_e4_rejects_multiple_cycles(tmp_path):
    path = tmp_path / "dense_trace.csv"
    _fixture(path, cycles=True)
    with pytest.raises(ValueError, match="final-cycle-only"):
        run_real_trace(path, tmp_path / "outputs")


def test_e4_rejects_missing_parameter_columns(tmp_path):
    data = pd.DataFrame({"cycle_index": [3]*30, "global_step": range(30), "cycle_phase": [.8]*30})
    path = tmp_path / "dense_trace.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="No columns"):
        run_real_trace(path, tmp_path / "outputs")


def test_e4_select_parameter_columns_rejects_missing_and_metadata(tmp_path):
    data = _fixture(tmp_path / "dense_trace.csv")
    with pytest.raises(ValueError, match="not found"):
        select_parameter_columns(data, ["missing_parameter"], 2)
    with pytest.raises(ValueError, match="metadata"):
        select_parameter_columns(data, ["minibatch_loss"], 2)


def test_e4_marks_constant_parameter_statistic_undefined(tmp_path):
    path = tmp_path / "dense_trace.csv"
    df = _fixture(path)
    df["layer4.0.conv1.weight::entry[0]"] = 7.0
    df.to_csv(path, index=False)
    summary = run_real_trace(path, tmp_path / "results", requested=["layer4.0.conv1.weight::entry[0]"], max_plots=0)
    assert np.isnan(summary.loc[0, "ess_geyer_full"])
    assert "Constant" in summary.loc[0, "warning"]


def test_e4_rejects_short_trace(tmp_path):
    path = tmp_path / "dense_trace.csv"
    _fixture(path, n=12)
    with pytest.raises(ValueError, match="20"):
        run_real_trace(path, tmp_path / "results")
