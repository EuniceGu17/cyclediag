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
