"""Inference for annualised volatility on one sample: every method, one tidy table."""
import numpy as np
import pandas as pd

from . import bootstrap as bs
from .garch import garch_bootstrap_vol
from .inference import vol_se_iid, vol_se_hac, normal_ci


def _row(sample, method, est, se, lo, hi, scheme=None, l=None, rule=None, **extra):
    return dict(sample=sample, method=method, scheme=scheme, block_length=l, block_rule=rule,
                est=est, se=se, ci_lo=lo, ci_hi=hi, **extra)


def infer_vol(name, r, rng, B, block_lengths, schemes, alpha=0.05, ann=252,
              garch=True, garch_B=499, garch_dist="t"):
    """All inference methods for one return series. Returns a list of result rows."""
    r = np.asarray(r, float)
    est = np.std(r, ddof=1) * np.sqrt(ann)
    rows = []

    se = vol_se_iid(r, ann)
    rows.append(_row(name, "Analytical i.i.d.", est, se, *normal_ci(est, se, alpha)))
    se, L = vol_se_hac(r, ann)
    rows.append(_row(name, "HAC (Newey-West)", est, se, *normal_ci(est, se, alpha), bandwidth=L))

    reps = bs.boot_vol(r, "iid", B, rng, ann=ann)
    s = bs.summarize(est, reps, alpha)
    rows.append(_row(name, "bootstrap", est, s["se"], s["pct_lo"], s["pct_hi"], "iid", 1, "fixed",
                     basic_lo=s["basic_lo"], basic_hi=s["basic_hi"]))

    l_sb, l_cbb = bs.optimal_block_length(r)
    for sc in [x for x in schemes if x != "iid"]:
        lens = [(l, "fixed") for l in block_lengths if l < len(r) / 4]
        lens.append((l_sb if sc == "sb" else l_cbb, "Politis-White"))
        for l, rule in lens:
            l_use = l if sc == "sb" else max(1, int(round(l)))
            reps = bs.boot_vol(r, sc, B, rng, l_use, ann)
            s = bs.summarize(est, reps, alpha)
            rows.append(_row(name, "bootstrap", est, s["se"], s["pct_lo"], s["pct_hi"], sc, l_use, rule,
                             basic_lo=s["basic_lo"], basic_hi=s["basic_hi"]))

    if garch:
        reps, p = garch_bootstrap_vol(r, garch_B, rng, garch_dist, ann)
        lo_q, hi_q = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
        m = reps.mean()
        # centre the simulated spread on the sample estimate (the model's own level may differ)
        rows.append(_row(name, "GARCH bootstrap", est, reps.std(ddof=1), est - (hi_q - m), est - (lo_q - m),
                         garch_persistence=p["persistence"], garch_alpha=p["alpha"], garch_beta=p["beta"]))
    return rows


def ratio_inference(name, r_num, r_den, rng, B, scheme, l, alpha=0.05, ann=252):
    """Volatility ratio (num/den) with independent bootstraps of the two samples."""
    est = np.std(r_num, ddof=1) / np.std(r_den, ddof=1)
    a = bs.boot_vol(r_num, scheme, B, rng, l, ann)
    b = bs.boot_vol(r_den, scheme, B, rng, l, ann)
    reps = a / b
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return dict(comparison=name, scheme=scheme, block_length=l, ratio=est, se=reps.std(ddof=1),
                ci_lo=lo, ci_hi=hi, p_value_ratio_le_1=float(np.mean(reps <= 1)))
