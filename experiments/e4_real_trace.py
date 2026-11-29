"""E4: analyze an existing final-cycle Partial BNN dense_trace.csv.

Does not run PyTorch, access CIFAR, or train a model. Designed for
`experiments/cifar_csgmcmc_dense_diagnostics.py` output in partial_bnn.

Example:
  python experiments/e4_real_trace.py --trace-csv /path/to/dense_trace.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from cyclediag import acf_fft, diagnose, ess_geyer
from cyclediag.legacy import ess_legacy_geweke, ess_legacy_dense

METADATA = {
    "sample_index", "global_step", "epoch", "batch_idx", "cycle_index",
    "cycle_phase", "sampling_phase_progress", "learning_rate",
    "minibatch_loss", "minibatch_accuracy",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_parameter_columns(df: pd.DataFrame, requested: list[str] | None,
                             max_traces: int) -> list[str]:
    """Select recorded parameter statistics, preferring individual entries."""
    if max_traces < 1:
        raise ValueError("max_traces must be >= 1")
    if requested:
        names = list(dict.fromkeys(requested))
        missing = [name for name in names if name not in df.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")
        if any(name in METADATA for name in names):
            raise ValueError("Choose recorded parameter statistics, not metadata columns")
        return names
    names = [name for name in df if name not in METADATA and "::" in name]
    entries = [name for name in names if "::entry[" in name]
    other = [name for name in names if name not in entries]
    return (entries + other)[:max_traces]


def run_real_trace(trace_csv: str | Path, out_dir: str | Path = "results/e4",
                   requested: list[str] | None = None,
                   max_traces: int = 8, max_plots: int = 3) -> pd.DataFrame:
    """Generate legacy-vs-new diagnostic comparison for an existing dense CSV.

    Recorder-specific assumptions:
    - the original dense recorder saves only the final cycle's sampling phase;
    - cycle_phase is a numerical *position* in the cycle, not a phase label;
    - cycle_index should therefore have one unique value here.
    """
    path = Path(trace_csv).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find trace CSV: {path}")
    if max_plots < 0:
        raise ValueError("max_plots must be >= 0")

    data = pd.read_csv(path)
    if len(data) < 20:
        raise ValueError("Need at least 20 saved observations for this example")
    if "global_step" in data.columns:
        step = pd.to_numeric(data["global_step"], errors="raise").to_numpy()
        if not np.all(np.isfinite(step)) or np.any(np.diff(step) <= 0):
            raise ValueError("global_step must be finite and strictly increasing")
    else:
        step = np.arange(len(data))

    if "cycle_index" not in data:
        raise ValueError("Expected cycle_index from the original dense trace recorder")
    cycle_values = pd.to_numeric(data["cycle_index"], errors="raise")
    if cycle_values.isna().any() or cycle_values.nunique() != 1:
        raise ValueError("E4 adapter expects a final-cycle-only dense trace; do not pool multiple cycles")
    cycle_id = int(cycle_values.iloc[0])

    # Original recorder saves rows ONLY from in_sampling_phase(), and writes
    # continuous numeric cycle_phase. Do not compare cycle_phase to 'sampling'.
    meta = pd.DataFrame({"cycle": [cycle_id] * len(data),
                         "phase": ["sampling"] * len(data)})

    selected = select_parameter_columns(data, requested, max_traces)
    if not selected:
        raise ValueError("No columns like 'layer.weight::entry[0]' found; supply --column")

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, usable = [], []
    for name in selected:
        try:
            x = pd.to_numeric(data[name], errors="raise").to_numpy(dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Non-numeric parameter trace {name!r}") from exc
        if not np.all(np.isfinite(x)):
            raise ValueError(f"Nonfinite values in parameter trace {name!r}")
        if not np.any(x - x.mean()):
            # Avoid inventing an ESS for a constant statistic.
            rows.append({"trace_name": name, "cycle_index": cycle_id,
                         "n": len(x), "mean": float(x.mean()), "std": 0.0,
                         "lag1_acf": np.nan, "ess_legacy_geweke": np.nan,
                         "ess_legacy_dense": np.nan, "ess_geyer_capped": np.nan,
                         "ess_geyer_full": np.nan, "warning": "Constant parameter statistic: ESS undefined"})
            continue
        # The actual research recorder has one cycle/phase. Use the existing
        # high-level package API; exclude pooled pseudo-ESS row intentionally.
        diag = diagnose(x, meta=meta, phase="sampling", include_pooled=False).iloc[0]
        rows.append({"trace_name": name, "cycle_index": cycle_id,
                     "n": len(x), "mean": float(diag["mean"]),
                     "std": float(diag["std"]), "lag1_acf": float(diag["lag1_acf"]),
                     "ess_legacy_geweke": ess_legacy_geweke(x),
                     "ess_legacy_dense": ess_legacy_dense(x),
                     "ess_geyer_capped": ess_geyer(x, max_lag=int(np.sqrt(len(x)))),
                     "ess_geyer_full": float(diag["ess"]),
                     "warning": str(diag["warning"])})
        usable.append((name, x))

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "e4_real_trace_summary.csv", index=False)

    if usable:
        fig, ax = plt.subplots(figsize=(6.3, 5.2))
        valid = summary.dropna(subset=["ess_legacy_dense", "ess_geyer_full"])
        ax.scatter(valid["ess_legacy_dense"], valid["ess_geyer_full"], alpha=.8)
        lim = max(float(valid[["ess_legacy_dense", "ess_geyer_full"]].max().max()) * 1.08, 1)
        ax.plot([0, lim], [0, lim], linestyle="--", color="gray", linewidth=1)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Legacy Dense ESS (descriptive)",
               ylabel="CycleDiag Geyer Full ESS (descriptive)",
               title="E4: Existing Partial BNN sampling-phase traces")
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(output / "e4_ess_comparison.png", dpi=170)
        plt.close(fig)

        shown = usable[:max_plots]
        if shown:
            fig, axes = plt.subplots(len(shown), 2, figsize=(11.5, 3.1 * len(shown)), squeeze=False)
            for (name, x), (ax1, ax2) in zip(shown, axes):
                ax1.plot(step, x, linewidth=.7)
                ax1.set(xlabel="global_step" if "global_step" in data else "sample index",
                        ylabel="parameter statistic", title=name)
                a = acf_fft(x, max_lag=min(100, len(x)-1))
                ax2.plot(np.arange(len(a)), a, linewidth=1)
                ax2.set(xlabel="lag (saved observations)", ylabel="ACF", title="Sampling-phase ACF")
                ax1.grid(alpha=.2)
                ax2.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(output / "e4_trace_acf_examples.png", dpi=170)
            plt.close(fig)

    metadata = {
        "source_filename": path.name,
        "source_sha256": _sha256(path),
        "n_saved_observations": len(data),
        "cycle_index": cycle_id,
        "selected_parameter_traces": selected,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "phase_assumption": "Original recorder logs final cycle sampling phase only; cycle_phase column is numeric cycle position",
        "interpretation": "Descriptive ESS estimates on saved thinned sampling-phase observations; not a convergence claim",
        "raw_csv_committed": False,
    }
    (output / "e4_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Analyzed {len(selected)} parameter traces / {len(data)} saved rows; results in {output}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CycleDiag E4 existing Partial BNN trace")
    parser.add_argument("--trace-csv", required=True, help="Original dense_trace.csv from Partial BNN research")
    parser.add_argument("--out-dir", default="results/e4")
    parser.add_argument("--column", action="append", dest="requested", help="Exact parameter-statistic column; repeatable")
    parser.add_argument("--max-traces", type=int, default=8)
    parser.add_argument("--max-plots", type=int, default=3)
    a = parser.parse_args()
    run_real_trace(a.trace_csv, a.out_dir, a.requested, a.max_traces, a.max_plots)
