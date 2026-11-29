"""Stationary Gaussian AR(1) simulation and analytic ESS references."""
import numpy as np
from scipy.signal import lfilter


def simulate_ar1_batch(n, phi, n_rep=100, seed=2026):
    """Generate independent stationary AR(1) paths of shape (n_rep, n).

    X[0]~N(0,1/(1-phi**2)), X[t]=phi*X[t-1]+eps[t].
    Only the first innovation column is rescaled to ensure stationarity.
    """
    if not isinstance(n, (int,np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")
    if not isinstance(n_rep, (int,np.integer)) or n_rep < 1:
        raise ValueError("n_rep must be an integer >= 1")
    if not np.isfinite(phi) or not (-1 < phi < 1):
        raise ValueError("phi must satisfy -1 < phi < 1")
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=(n_rep,n))
    eps[:,0] /= np.sqrt(1.0-phi**2)
    return lfilter([1.0],[1.0,-phi],eps,axis=1)


def ess_ar1_asymptotic(n, phi):
    """Large-n approximation N*(1-phi)/(1+phi)."""
    return float(n*(1.0-phi)/(1.0+phi))


def ess_ar1_finite(n, phi):
    """Exact variance-of-sample-mean ESS for stationary AR(1), finite N."""
    if n < 2 or not (-1 < phi < 1):
        raise ValueError("Require n>=2 and abs(phi)<1")
    k=np.arange(1,n,dtype=float)
    tau=1.0+2.0*np.sum((1.0-k/n)*np.power(phi,k))
    return float(n/tau)


def ess_ar1_mc(paths, phi):
    """MC sample-mean variance reference (noisy, R>=2 required)."""
    paths=np.asarray(paths,dtype=float)
    if paths.ndim!=2 or paths.shape[0]<2:
        raise ValueError("paths must have shape (R,N) with R>=2")
    sigma2=1.0/(1.0-phi**2)
    return float(sigma2/np.var(np.mean(paths,axis=1),ddof=1))


def simulate_cycle_panel(n_rep=50, n_cycles=4, cycle_length=500,
                         phi=0.3, seed=2026):
    """Generate paired zero-mean stationary AR(1) sampling segments.

    Returns an array of shape (n_rep, n_cycles, cycle_length).
    All experimental delta levels should reuse the *same* base array.
    This is a synthetic diagnostic example, not a cSG-MCMC sampler.
    """
    if isinstance(n_cycles, (bool, np.bool_)) or not isinstance(n_cycles, (int, np.integer)) or n_cycles < 2:
        raise ValueError("n_cycles must be an integer >= 2")
    if isinstance(cycle_length, (bool, np.bool_)) or not isinstance(cycle_length, (int, np.integer)) or cycle_length < 20:
        raise ValueError("cycle_length must be an integer >= 20")
    flat = simulate_ar1_batch(
        n=cycle_length, phi=phi, n_rep=n_rep * n_cycles, seed=seed
    )
    return flat.reshape(n_rep, n_cycles, cycle_length)


def between_cycle_variance_share(segments):
    """Between / total population variance for equal-length cycle segments.

    For a 2-D array (cycles, steps):
    Var(all samples) = mean(Var(within each cycle)) + Var(cycle means).
    Return (between_share, within_var, between_var, total_var).
    Finite-sample between variance is not exactly zero at delta=0.
    """
    values = np.asarray(segments, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("segments must have shape (cycles>=2, steps>=2)")
    if not np.all(np.isfinite(values)):
        raise ValueError("segments must contain finite numbers")
    within = float(np.mean(np.var(values, axis=1, ddof=0)))
    between = float(np.var(np.mean(values, axis=1), ddof=0))
    total = float(np.var(values, ddof=0))
    if total <= 0:
        return float("nan"), within, between, total
    return between / total, within, between, total
