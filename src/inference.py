"""Analytical standard errors for volatility: i.i.d. formula and HAC (Newey-West).

Both use the delta method. With s^2 the sample variance and z_t = (r_t - mean)^2:

    Var(s^2) ~ LRV(z) / n          (LRV = long-run variance of z_t)
    se(s)    ~ se(s^2) / (2 s)

The i.i.d. formula uses LRV(z) = Var(z) = m4 - s^4 (the 4th-moment condition from the lectures).
The HAC version adds the autocovariances of z_t, which are large under volatility clustering.
"""
import numpy as np
from scipy import stats


def autocov(x, maxlag):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    return np.array([x[k:] @ x[: n - k] / n for k in range(maxlag + 1)])


def nw_bandwidth_rule(n):
    """Newey-West (1987) rule of thumb: floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def nw_bandwidth_auto(x):
    """Newey-West (1994) automatic bandwidth for the Bartlett kernel."""
    n = len(x)
    m = int(np.floor(4 * (n / 100) ** (2 / 9)))
    g = autocov(x, m)
    s0 = g[0] + 2 * g[1:].sum()
    s1 = 2 * (np.arange(1, m + 1) * g[1:]).sum()
    if s0 <= 0:
        return m
    gamma = 1.1447 * ((s1 / s0) ** 2) ** (1 / 3)
    return int(min(np.floor(gamma * n ** (1 / 3)), n - 1))


def long_run_variance(x, bandwidth=None):
    """Bartlett-kernel (Newey-West) long-run variance of x."""
    x = np.asarray(x, float)
    L = nw_bandwidth_auto(x) if bandwidth is None else int(bandwidth)
    g = autocov(x, L)
    w = 1 - np.arange(1, L + 1) / (L + 1)
    return g[0] + 2 * (w * g[1:]).sum(), L


def vol_se_iid(r, ann=252):
    r = np.asarray(r, float)
    n = len(r)
    s = np.std(r, ddof=1)
    z = (r - r.mean()) ** 2
    var_s2 = z.var() / n
    return np.sqrt(var_s2) / (2 * s) * np.sqrt(ann)


def vol_se_hac(r, ann=252, bandwidth=None):
    r = np.asarray(r, float)
    n = len(r)
    s = np.std(r, ddof=1)
    z = (r - r.mean()) ** 2
    lrv, L = long_run_variance(z, bandwidth)
    return np.sqrt(max(lrv, 0) / n) / (2 * s) * np.sqrt(ann), L


def normal_ci(est, se, alpha=0.05):
    q = stats.norm.ppf(1 - alpha / 2)
    return est - q * se, est + q * se
