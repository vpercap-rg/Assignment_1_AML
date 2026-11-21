"""Monte Carlo study: which method gives honest standard errors and intervals for volatility?

Data-generating process: a calm GARCH(1,1) regime followed by a turbulent one (Student-t
innovations), so the true volatility of each regime and of the pooled sample is known.

For every replication we draw one "observed" series and apply each inference method to
(a) the calm regime, (b) the turbulent regime and (c) the full sample. We record whether each
95% interval covers the true value and how the estimated SE compares with the true SE, which
we obtain from a separate, large Monte Carlo run.
"""
import os
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

from . import bootstrap as bs
from .garch import simulate_garch, garch_bootstrap_vol
from .inference import vol_se_iid, vol_se_hac, normal_ci


def fourth_moment_check(cfg):
    """beta^2 + 2 alpha beta + k alpha^2 per regime; must be < 1 for a finite 4th moment."""
    nu = cfg["SIM_DF"]
    k = 3 * (nu - 2) / (nu - 4) if nu > 4 else np.inf
    return {name: p["beta"] ** 2 + 2 * p["alpha"] * p["beta"] + k * p["alpha"] ** 2
            for name, p in cfg["SIM_REGIMES"].items()}


def uncond_var(p):
    return p["omega"] / (1 - p["alpha"] - p["beta"])


def true_values(cfg):
    n1, n2 = cfg["SIM_N"]
    p1, p2 = cfg["SIM_REGIMES"]["calm"], cfg["SIM_REGIMES"]["turbulent"]
    v1, v2 = uncond_var(p1), uncond_var(p2)
    to_ann = lambda v: np.sqrt(v) / 100 * np.sqrt(252)
    return {"calm": to_ann(v1), "turbulent": to_ann(v2), "full": to_ann((n1 * v1 + n2 * v2) / (n1 + n2))}


def draw(cfg, B, rng):
    """B simulated series. Returns (calm, turbulent) arrays in decimal units, shape (B, n_k)."""
    n1, n2 = cfg["SIM_N"]
    p1, p2 = cfg["SIM_REGIMES"]["calm"], cfg["SIM_REGIMES"]["turbulent"]
    nu = cfg["SIM_DF"]
    x1 = simulate_garch(n1, B, p1["omega"], p1["alpha"], p1["beta"], 0.0, nu, rng)
    x2 = simulate_garch(n2, B, p2["omega"], p2["alpha"], p2["beta"], 0.0, nu, rng)
    return x1 / 100, x2 / 100


def true_se(cfg, rng):
    x1, x2 = draw(cfg, cfg["SIM_TRUTH_REPS"], rng)
    full = np.hstack([x1, x2])
    f = lambda x: x.std(axis=1, ddof=1) * np.sqrt(252)
    return {"calm": f(x1).std(), "turbulent": f(x2).std(), "full": f(full).std()}


def _one_rep(args):
    rep, cfg, seed = args
    rng = np.random.default_rng(seed)
    x1, x2 = draw(cfg, 1, rng)
    calm, turb = x1[0], x2[0]
    samples = {"calm": calm, "turbulent": turb, "full": np.concatenate([calm, turb])}
    B, alpha = cfg["SIM_B"], cfg["ALPHA"]
    rows = []

    def add(sample, method, est, se, lo, hi, scheme=None, l=None, rule=None):
        rows.append(dict(rep=rep, sample=sample, method=method, scheme=scheme, block_length=l,
                         block_rule=rule, est=est, se=se, ci_lo=lo, ci_hi=hi))

    for name, r in samples.items():
        est = r.std(ddof=1) * np.sqrt(252)
        se = vol_se_iid(r)
        add(name, "Analytical i.i.d.", est, se, *normal_ci(est, se, alpha))
        se, _ = vol_se_hac(r)
        add(name, "HAC (Newey-West)", est, se, *normal_ci(est, se, alpha))
        reps = bs.boot_vol(r, "iid", B, rng)
        s = bs.summarize(est, reps, alpha)
        add(name, "bootstrap", est, s["se"], s["pct_lo"], s["pct_hi"], "iid", 1, "fixed")
        l_sb, l_cbb = bs.optimal_block_length(r)
        for sc in ["mbb", "cbb", "sb"]:
            for l, rule in [(l, "fixed") for l in cfg["SIM_BLOCK_LENGTHS"]] + \
                           [(l_sb if sc == "sb" else l_cbb, "Politis-White")]:
                l_use = l if sc == "sb" else max(1, int(round(l)))
                reps = bs.boot_vol(r, sc, B, rng, l_use)
                s = bs.summarize(est, reps, alpha)
                add(name, "bootstrap", est, s["se"], s["pct_lo"], s["pct_hi"], sc, l_use, rule)
        if cfg["SIM_INCLUDE_GARCH"]:
            # A fitted persistence at or above ~1 means an (almost) non-stationary model whose
            # simulated paths explode; record the failure instead of a meaningless interval.
            try:
                from .garch import fit_garch
                if fit_garch(r, "t")["persistence"] >= 0.999:
                    raise ValueError("non-stationary fit")
                reps, _ = garch_bootstrap_vol(r, B, rng, "t")
                lo_q, hi_q = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
                m = reps.mean()
                add(name, "GARCH bootstrap", est, reps.std(ddof=1), est - (hi_q - m), est - (lo_q - m))
            except Exception:
                add(name, "GARCH bootstrap", est, np.nan, np.nan, np.nan)

    # full sample, resampling within each regime (regime boundaries known)
    est = samples["full"].std(ddof=1) * np.sqrt(252)
    l = bs.optimal_block_length(samples["full"])[0]
    reps = bs.boot_vol_stratified([calm, turb], "sb", B, rng, l)
    s = bs.summarize(est, reps, alpha)
    add("full", "Stratified stationary bootstrap", est, s["se"], s["pct_lo"], s["pct_hi"], "sb", l, "Politis-White")
    return rows


def run(cfg, seed, workers=None):
    workers = workers or max(1, (os.cpu_count() or 1))
    ss = np.random.SeedSequence(seed)
    child = ss.spawn(cfg["SIM_REPS"] + 1)
    truth = true_values(cfg)
    tse = true_se(cfg, np.random.default_rng(child[0]))
    tasks = [(i, cfg, child[i + 1]) for i in range(cfg["SIM_REPS"])]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(_one_rep, tasks, chunksize=4):
            rows.extend(out)
    raw = pd.DataFrame(rows)
    raw["true_vol"] = raw["sample"].map(truth)
    raw["true_se"] = raw["sample"].map(tse)
    raw["covers"] = (raw["ci_lo"] <= raw["true_vol"]) & (raw["true_vol"] <= raw["ci_hi"])
    # H2: does a full-sample interval say anything about either regime?
    raw["covers_calm"] = (raw["ci_lo"] <= truth["calm"]) & (truth["calm"] <= raw["ci_hi"])
    raw["covers_turbulent"] = (raw["ci_lo"] <= truth["turbulent"]) & (truth["turbulent"] <= raw["ci_hi"])
    raw["width"] = raw["ci_hi"] - raw["ci_lo"]
    return raw, truth, tse


def summarize(raw):
    keys = ["sample", "method", "scheme", "block_rule", "block_length"]
    g = raw.copy()
    # Politis-White block lengths vary by replication: group them as one method
    g.loc[g["block_rule"] == "Politis-White", "block_length"] = np.nan
    g["valid"] = g["se"].notna()
    for c in ["covers", "covers_calm", "covers_turbulent"]:
        g[c] = g[c].astype(float)
        g.loc[~g["valid"], c] = np.nan
    out = g.groupby(keys, dropna=False).agg(
        coverage=("covers", "mean"),
        se_ratio=("se", lambda s: np.nanmean(s) / g.loc[s.index, "true_se"].iloc[0]),
        mean_se=("se", "mean"),
        true_se=("true_se", "first"),
        mean_width=("width", "mean"),
        covers_calm=("covers_calm", "mean"),
        covers_turbulent=("covers_turbulent", "mean"),
        valid_reps=("valid", "sum"),
        reps=("valid", "size"),
    ).reset_index()
    return out
