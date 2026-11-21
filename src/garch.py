"""GARCH(1,1) fit and parametric (model-based) bootstrap of annualised volatility.

Returns are scaled to percent for numerical stability when fitting.
The parametric bootstrap simulates B paths of the same length from the fitted model and
recomputes the sample volatility on each, i.e. Monte Carlo from the estimated model.
"""
import numpy as np
from arch import arch_model


def fit_garch(r, dist="t"):
    am = arch_model(np.asarray(r) * 100, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False)
    res = am.fit(disp="off", show_warning=False)
    p = res.params
    out = {
        "mu": p["mu"], "omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"],
        "nu": p.get("nu", np.nan), "persistence": p["alpha[1]"] + p["beta[1]"],
        "loglik": res.loglikelihood,
    }
    pers = out["persistence"]
    out["uncond_vol_ann_pct"] = np.sqrt(out["omega"] / (1 - pers) * 252) if pers < 1 else np.nan
    return out


def simulate_garch(n, B, omega, alpha, beta, mu=0.0, nu=None, rng=None, burn=500, h0=None):
    """Vectorised simulation of B independent GARCH(1,1) paths of length n (percent units)."""
    rng = rng or np.random.default_rng()
    pers = alpha + beta
    h = np.full(B, h0 if h0 is not None else (omega / (1 - pers) if pers < 1 else omega / 0.01))
    out = np.empty((B, n))
    for t in range(-burn, n):
        if nu is None or np.isnan(nu):
            e = rng.standard_normal(B)
        else:
            e = rng.standard_t(nu, B) * np.sqrt((nu - 2) / nu)
        x = np.sqrt(h) * e
        if t >= 0:
            out[:, t] = mu + x
        h = omega + alpha * x ** 2 + beta * h
    return out


def garch_bootstrap_vol(r, B, rng, dist="t", ann=252):
    """Parametric bootstrap replicates of annualised vol (decimal units) and the fitted parameters."""
    p = fit_garch(r, dist)
    sims = simulate_garch(len(r), B, p["omega"], p["alpha"], p["beta"], p["mu"],
                          p["nu"] if dist == "t" else None, rng)
    reps = sims.std(axis=1, ddof=1) / 100 * np.sqrt(ann)
    return reps, p
