"""Run pilot/final AR(1) ESS experiment from the CycleDiag v3 proposal.

Usage:
    python experiments/e1_ess_comparison.py --reps 50
    python experiments/e1_ess_comparison.py --reps 500

No raw BNN data or GPU needed. Generated files are under results/.
"""
import argparse
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy

from cyclediag.ess import ess_geyer
from cyclediag.legacy import ess_legacy_geweke, ess_legacy_dense
from cyclediag.simulation import (
    simulate_ar1_batch, ess_ar1_finite, ess_ar1_asymptotic, ess_ar1_mc
)

PHIS = (0.0, 0.5, 0.9, 0.95, 0.99)
SIZES = (1000, 5000)
METHODS = ("legacy_geweke", "legacy_dense", "geyer_capped", "geyer_full")


def run(reps, seed, out_dir):
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    rng=np.random.default_rng(seed)
    estimates=[]
    references=[]
    for n in SIZES:
        for phi in PHIS:
            # Independent seed for every scenario, recorded for reproducibility.
            cell_seed=int(rng.integers(0, 2**32-1))
            paths=simulate_ar1_batch(n,phi,n_rep=reps,seed=cell_seed)
            exact=ess_ar1_finite(n,phi)
            refs={"n":n,"phi":phi,"seed":cell_seed,"reps":reps,
                  "ess_exact_finite":exact,"ess_asymptotic":ess_ar1_asymptotic(n,phi),
                  "ess_mc_empirical":ess_ar1_mc(paths,phi)}
            references.append(refs)
            cutoff=int(np.sqrt(n))
            for r,x in enumerate(paths):
                vals={
                    "legacy_geweke":ess_legacy_geweke(x),
                    "legacy_dense":ess_legacy_dense(x),
                    "geyer_capped":ess_geyer(x,max_lag=cutoff),
                    "geyer_full":ess_geyer(x),
                }
                for method,value in vals.items():
                    estimates.append({"n":n,"phi":phi,"rep":r,"method":method,
                                      "ess":value,"ess_ratio":value/exact})
            print(f"N={n:5d} phi={phi:.2f}: {reps} replications done")

    raw=pd.DataFrame(estimates)
    refs=pd.DataFrame(references)
    summary=(raw.groupby(["n","phi","method"],as_index=False)
             .agg(median_ess=("ess","median"),
                  median_ratio=("ess_ratio","median"),
                  q25_ratio=("ess_ratio",lambda s:s.quantile(.25)),
                  q75_ratio=("ess_ratio",lambda s:s.quantile(.75)),
                  valid_count=("ess_ratio","count")))

    raw.to_csv(table_dir/"e1_ess_raw.csv",index=False)
    refs.to_csv(table_dir/"e1_ess_references.csv",index=False)
    summary.to_csv(table_dir/"e1_ess_summary.csv",index=False)
    config={"reps":reps,"master_seed":seed,"phis":PHIS,"n_values":SIZES,
            "python":platform.python_version(),"platform":platform.platform(),
            "numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__}
    (table_dir/"e1_run_metadata.json").write_text(json.dumps(config,indent=2))

    fig, axes=plt.subplots(1,len(SIZES),figsize=(12,4.8),sharey=False)
    for ax,n in zip(axes,SIZES):
        part=summary[summary.n==n]
        for method in METHODS:
            rows=part[part.method==method].sort_values("phi")
            x=rows.phi.to_numpy()
            y=rows.median_ratio.to_numpy()
            yerr=np.vstack([y-rows.q25_ratio.to_numpy(),rows.q75_ratio.to_numpy()-y])
            ax.errorbar(x,y,yerr=yerr,marker="o",capsize=3,label=method)
        ax.axhline(1.0,color="black",linestyle="--",linewidth=1)
        ax.set_title(f"N = {n:,}")
        ax.set_xlabel("AR(1) phi")
        ax.set_ylabel("Estimated ESS / exact finite-N ESS")
        ax.grid(alpha=.2)
    axes[-1].legend(loc="upper left",fontsize=8)
    fig.suptitle(f"ESS estimator comparison (R={reps}; empirical medians and IQR)")
    fig.tight_layout()
    fig.savefig(fig_dir/"e1_ess_ratio_vs_phi.png",dpi=180)
    plt.close(fig)
    print("Saved:",fig_dir/"e1_ess_ratio_vs_phi.png")
    return raw,refs,summary


if __name__ == "__main__":
    p=argparse.ArgumentParser(description="CycleDiag E1: AR(1) ESS comparison")
    p.add_argument("--reps",type=int,default=50,help="Pilot: 50/100; final: 500")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--out-dir",default="results")
    args=p.parse_args()
    if args.reps<2:
        p.error("--reps must be at least 2 to estimate Monte Carlo variance")
    run(args.reps,args.seed,args.out_dir)
