"""E3: controlled cycle-mean shift dose-response for descriptive ESS.

Synthetic sampling segments only: NOT cSG-MCMC simulation and NOT a
valid global ESS on the nonstationary pooled sequence.

Examples
--------
python experiments/e3_cycle_dose_response.py --quick
python experiments/e3_cycle_dose_response.py --reps 50
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from cyclediag.ess import ess_geyer
from cyclediag.simulation import simulate_cycle_panel, between_cycle_variance_share
from cyclediag.diagnostics import diagnose

DOSES = (0.0, 0.25, 0.5, 1.0)
CENTERS = np.array([-3.0, -1.0, 1.0, 3.0])


def run_experiment(*, reps=50, cycle_length=500, phi=0.3,
                   seed=2026, out_dir="results") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired simulation: reuse identical AR(1) fluctuations at every delta.

    Output ratios divide each replicate's ESS by its own delta=0 baseline,
    not by a theoretical global ESS (which is undefined for mean-shifted pools).
    """
    if reps < 2 or cycle_length < 20 or not (0 <= phi < 1):
        raise ValueError("requires reps>=2, cycle_length>=20 and 0<=phi<1")
    out_dir = Path(out_dir)
    fig_dir, table_dir = out_dir / "figures", out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    panel = simulate_cycle_panel(
        n_rep=reps, n_cycles=len(CENTERS), cycle_length=cycle_length,
        phi=phi, seed=seed,
    )
    rows = []
    for rep, segments in enumerate(panel):
        # A constant shift does not change within-segment ACF/ESS.
        baseline_per_cycle = float(np.nanmedian([ess_geyer(x) for x in segments]))
        baseline_pooled = float(ess_geyer(segments.reshape(-1)))
        for delta in DOSES:
            shifted = segments + delta * CENTERS[:, None]
            share, within_var, between_var, total_var = between_cycle_variance_share(shifted)
            pooled = float(ess_geyer(shifted.reshape(-1)))
            median_per_cycle = float(np.nanmedian([ess_geyer(x) for x in shifted]))
            rows.append({
                "rep": rep, "delta": float(delta), "between_share": share,
                "within_var": within_var, "between_var": between_var,
                "total_var": total_var,
                "pooled_pseudo_ess": pooled,
                "per_cycle_ess_median": median_per_cycle,
                "pooled_ratio_to_delta0": pooled / baseline_pooled,
                "per_cycle_ratio_to_delta0": median_per_cycle / baseline_per_cycle,
            })
    raw = pd.DataFrame(rows)
    summary = (raw.groupby("delta", as_index=False)
       .agg(between_share_median=("between_share", "median"),
            between_share_q25=("between_share", lambda x: x.quantile(0.25)),
            between_share_q75=("between_share", lambda x: x.quantile(0.75)),
            pooled_ess_median=("pooled_pseudo_ess", "median"),
            per_cycle_ess_median=("per_cycle_ess_median", "median"),
            pooled_ratio_median=("pooled_ratio_to_delta0", "median"),
            pooled_ratio_q25=("pooled_ratio_to_delta0", lambda x: x.quantile(0.25)),
            pooled_ratio_q75=("pooled_ratio_to_delta0", lambda x: x.quantile(0.75)),
            per_cycle_ratio_median=("per_cycle_ratio_to_delta0", "median"),
            valid_count=("pooled_ratio_to_delta0", "count")))
    raw.to_csv(table_dir / "e3_raw.csv", index=False)
    summary.to_csv(table_dir / "e3_summary.csv", index=False)
    metadata = {
        "seed": seed, "reps": reps, "phi": phi, "cycle_length": cycle_length,
        "n_cycles": len(CENTERS), "centers": CENTERS.tolist(),
        "deltas": list(DOSES), "python": platform.python_version(),
        "platform": platform.platform(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
        "data_status": "synthetic AR(1) sampling segments, not output from cSG-MCMC",
        "pooled_ess_status": "descriptive pseudo-ESS: nonstationary when cycle means shift",
        "normalization": "per-replicate delta=0 ESS baseline; paired residual paths",
    }
    (table_dir / "e3_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    s = summary.sort_values("between_share_median")
    x = s["between_share_median"].to_numpy()
    ax.plot(x, s["pooled_ratio_median"], marker="o", label="Pooled pseudo-ESS / delta=0")
    ax.fill_between(x, s["pooled_ratio_q25"], s["pooled_ratio_q75"], alpha=0.18)
    ax.plot(x, s["per_cycle_ratio_median"], marker="s", linestyle="--",
            label="Per-cycle ESS / delta=0")
    for row in s.itertuples():
        ax.annotate(f"δ={row.delta:g}", (row.between_share_median, row.pooled_ratio_median),
                    xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.axhline(1, color="black", linewidth=1, linestyle=":")
    ax.set(xlabel="Observed between-cycle share of total variance (median)",
           ylabel="Ratio to matched delta=0 baseline",
           title=f"E3: Mean-shift dose response (R={reps}, phi={phi})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "e3_dose_response.png", dpi=180)
    plt.close(fig)

    # One trace at delta=0 and delta=1; all are synthetic sampling-labeled segments.
    first = panel[0]
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 5.8), sharex=True)
    for ax, delta in zip(axes, (0.0, 1.0)):
        shifted = first + delta * CENTERS[:, None]
        for c, values in enumerate(shifted):
            start = c * cycle_length
            ax.axvspan(start, start+cycle_length, alpha=0.08)
            ax.plot(np.arange(start, start+cycle_length), values, linewidth=0.7,
                    label=f"Cycle {c+1}")
            ax.axhline(float(np.mean(values)), xmin=start/(len(CENTERS)*cycle_length),
                       xmax=(start+cycle_length)/(len(CENTERS)*cycle_length),
                       linestyle=":", linewidth=1)
        ax.set_ylabel(f"δ={delta:g}\nvalue")
        ax.grid(alpha=0.15)
    axes[1].set_xlabel("Step (concatenated synthetic sampling segments)")
    fig.suptitle("E3: Same AR(1) fluctuations, different cycle-mean shifts")
    fig.tight_layout()
    fig.savefig(fig_dir / "e3_trace_example.png", dpi=180)
    plt.close(fig)

    # Demonstrate high-level API and metadata-based segmentation on an example.
    trace = (first + CENTERS[:, None]).reshape(-1)
    meta = pd.DataFrame({
        "cycle": np.repeat(np.arange(len(CENTERS)), cycle_length),
        "phase": ["sampling"] * len(trace),
    })
    diagnose(trace, meta, include_pooled=True).to_csv(
        table_dir / "e3_diagnostic_example.csv", index=False
    )
    print(summary.round(3).to_string(index=False))
    print(f"Saved E3 results to {out_dir}")
    return raw, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CycleDiag E3 synthetic dose-response")
    parser.add_argument("--quick", action="store_true", help="R=6, cycle_length=120")
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--cycle-length", type=int, default=500)
    parser.add_argument("--phi", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-dir", default="results")
    opts = parser.parse_args()
    run_experiment(reps=6 if opts.quick else opts.reps,
                   cycle_length=120 if opts.quick else opts.cycle_length,
                   phi=opts.phi, seed=opts.seed, out_dir=opts.out_dir)
