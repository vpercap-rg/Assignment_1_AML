"""Resampling schemes and bootstrap inference for annualised volatility.

Every scheme returns a (B, n) integer array of indices into the original series:
    iid : single days drawn with replacement (Efron 1979)
    mbb : moving block bootstrap, overlapping blocks of fixed length l (Kunsch 1989)
    cbb : circular block bootstrap, blocks wrap around the end of the series (Politis & Romano 1992)
    sb  : stationary bootstrap, random block lengths ~ Geometric(1/l) (Politis & Romano 1994)
"""
import numpy as np


def idx_iid(n, B, rng, l=None):
    return rng.integers(0, n, size=(B, n), dtype=np.int64)


def idx_mbb(n, B, rng, l):
    k = int(np.ceil(n / l))
    starts = rng.integers(0, n - l + 1, size=(B, k))
    return (starts[:, :, None] + np.arange(l)).reshape(B, -1)[:, :n]


def idx_cbb(n, B, rng, l):
    k = int(np.ceil(n / l))
    starts = rng.integers(0, n, size=(B, k))
    return ((starts[:, :, None] + np.arange(l)) % n).reshape(B, -1)[:, :n]


def idx_sb(n, B, rng, l):
    p = 1.0 / l
    new_block = rng.random((B, n)) < p
    jumps = rng.integers(0, n, size=(B, n))
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = jumps[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], jumps[:, t], (idx[:, t - 1] + 1) % n)
    return idx


SCHEME_FUNCS = {"iid": idx_iid, "mbb": idx_mbb, "cbb": idx_cbb, "sb": idx_sb}


def boot_vol(r, scheme, B, rng, l=None, ann=252, chunk=250):
    """Bootstrap replicates of annualised volatility for one series."""
    r = np.asarray(r, float)
    n = len(r)
    f = SCHEME_FUNCS[scheme]
    out = np.empty(B)
    for s in range(0, B, chunk):
        b = min(chunk, B - s)
        idx = f(n, b, rng, l)
        out[s : s + b] = r[idx].std(axis=1, ddof=1) * np.sqrt(ann)
    return out


def boot_vol_stratified(segments, scheme, B, rng, l=None, ann=252):
    """Resample each regime separately (keeping its length), then pool.

    Returns replicates of the full-sample volatility that keep the regime proportions fixed.
    """
    n_tot = sum(len(s) for s in segments)
    ss = np.zeros(B)
    sums = np.zeros(B)
    for seg in segments:
        seg = np.asarray(seg, float)
        idx = SCHEME_FUNCS[scheme](len(seg), B, rng, l)
        x = seg[idx]
        sums += x.sum(axis=1)
        ss += (x ** 2).sum(axis=1)
    var = (ss - sums ** 2 / n_tot) / (n_tot - 1)
    return np.sqrt(var) * np.sqrt(ann)


def summarize(est, reps, alpha=0.05):
    """SE plus percentile and basic intervals from bootstrap replicates."""
    lo_q, hi_q = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {
        "se": reps.std(ddof=1),
        "bias": reps.mean() - est,
        "pct_lo": lo_q, "pct_hi": hi_q,
        "basic_lo": 2 * est - hi_q, "basic_hi": 2 * est - lo_q,
    }


def optimal_block_length(r):
    """Politis & White (2004), with the Patton, Politis & White (2009) correction.

    Applied to squared demeaned returns, since those drive the variance of the volatility estimate.
    """
    from arch.bootstrap import optimal_block_length as obl
    z = (np.asarray(r, float) - np.mean(r)) ** 2
    res = obl(z)
    return float(res["stationary"].iloc[0]), float(res["circular"].iloc[0])
