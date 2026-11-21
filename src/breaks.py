"""Variance-break detection: ICSS algorithm (Inclan & Tiao 1994).

Two test statistics are available inside the algorithm:
    "it"     : the original Inclan-Tiao statistic, which assumes i.i.d. normal returns.
               It over-rejects badly under fat tails and GARCH (Sanso, Arago & Carrion 2004).
    "kappa2" : the Sanso-Arago-Carrion correction, which divides by a long-run (Newey-West)
               estimate of the variance of squared returns. Recommended for daily returns.
Both have the same 5% asymptotic critical value, 1.358.
"""
import numpy as np
import pandas as pd

from .inference import long_run_variance


def _stat(a, test):
    """Return (max statistic, argmax position k) for the series a (already demeaned)."""
    T = len(a)
    a2 = a ** 2
    C = np.cumsum(a2)
    k = np.arange(1, T + 1)
    if test == "it":
        D = C / C[-1] - k / T
        vals = np.sqrt(T / 2) * np.abs(D)
    else:
        omega4, _ = long_run_variance(a2 - a2.mean())
        vals = np.abs(C - k / T * C[-1]) / np.sqrt(T * max(omega4, 1e-300))
    vals = vals[:-1]                      # a break at the very last point is not a break
    j = int(np.argmax(vals))
    return vals[j], j                     # j = index of the last observation of the first segment


def _significant(a, lo, hi, test, crit, min_len):
    """Test segment a[lo:hi]. Return absolute break index or None."""
    if hi - lo < 2 * min_len:
        return None
    seg = a[lo:hi]
    stat, j = _stat(seg, test)
    if stat > crit:
        return lo + j + 1                 # first index of the new regime
    return None


def icss(r, test="kappa2", crit=1.358, min_len=20, max_iter=50):
    """ICSS algorithm. Returns a sorted list of break indices (first obs of each new regime)."""
    a = np.asarray(r, float) - np.mean(r)
    T = len(a)

    def search(lo, hi):
        found = []
        k = _significant(a, lo, hi, test, crit, min_len)
        if k is None:
            return found
        # first change point: keep shrinking the right end
        t2, first = k, k
        while True:
            kk = _significant(a, lo, t2, test, crit, min_len)
            if kk is None:
                break
            first, t2 = kk, kk
        # last change point: keep shrinking the left end
        t1, last = k, k
        while True:
            kk = _significant(a, t1, hi, test, crit, min_len)
            if kk is None:
                break
            last, t1 = kk, kk
        found += [first, last]
        if last - first > 2 * min_len:
            found += search(first, last)
        return found

    cps = sorted(set(search(0, T)))

    # Step 3 of ICSS: re-check each candidate between its neighbours until nothing changes
    for _ in range(max_iter):
        new = []
        bounds = [0] + cps + [T]
        for j in range(1, len(bounds) - 1):
            k = _significant(a, bounds[j - 1], bounds[j + 1], test, crit, min_len)
            if k is not None:
                new.append(k)
        new = sorted(set(new))
        if new == cps:
            break
        cps = new
    return cps


def merge_short(r, cps, min_len):
    """Merge segments shorter than min_len into the neighbour with the closest volatility."""
    r = np.asarray(r, float)
    cps = list(cps)
    while True:
        bounds = [0] + cps + [len(r)]
        lens = np.diff(bounds)
        j = int(np.argmin(lens))
        if lens[j] >= min_len or not cps:
            return cps
        seg_sd = np.std(r[bounds[j]:bounds[j + 1]])
        left = np.std(r[bounds[j - 1]:bounds[j]]) if j > 0 else np.inf
        right = np.std(r[bounds[j + 1]:bounds[j + 2]]) if j + 1 < len(lens) else np.inf
        if abs(left - seg_sd) <= abs(right - seg_sd):
            cps.remove(bounds[j])          # join with the left neighbour
        else:
            cps.remove(bounds[j + 1])      # join with the right neighbour


def variance_change_test(df, date, window_before=250, window_after=250, ann=252):
    """HAC-robust test of a change in variance at `date`.

    Compares mean squared (demeaned) returns in the trading days before `date` with those from
    `date` on. The standard error uses Newey-West long-run variances on each side, so volatility
    clustering does not inflate the significance. H0: equal variance.
    """
    from scipy import stats
    r = df["log_return"]
    pos = r.index.searchsorted(pd.Timestamp(date))
    before = r.iloc[max(0, pos - window_before):pos].values
    after = r.iloc[pos:pos + window_after].values
    zb = (before - before.mean()) ** 2
    za = (after - after.mean()) ** 2
    lb, _ = long_run_variance(zb - zb.mean())
    la, _ = long_run_variance(za - za.mean())
    diff = za.mean() - zb.mean()
    se = np.sqrt(lb / len(zb) + la / len(za))
    t = diff / se
    return {
        "date": r.index[pos].date(),
        "vol_before_pct": np.sqrt(zb.mean() * ann) * 100,
        "vol_after_pct": np.sqrt(za.mean() * ann) * 100,
        "ratio": np.sqrt(za.mean() / zb.mean()),
        "t_stat": t,
        "p_value": 2 * (1 - stats.norm.cdf(abs(t))),
    }


def regime_labels(df, episodes):
    """Return a Series: episode name for turbulent days, 'calm' otherwise."""
    lab = pd.Series("calm", index=df.index)
    for name, (s, e) in episodes.items():
        lab.loc[s:e] = name
    return lab


def segments_table(df, cps, ann=252):
    r = df["log_return"].values
    bounds = [0] + list(cps) + [len(r)]
    rows = []
    for j in range(len(bounds) - 1):
        seg = r[bounds[j]:bounds[j + 1]]
        rows.append({
            "segment": j + 1,
            "start": df.index[bounds[j]].date(),
            "end": df.index[bounds[j + 1] - 1].date(),
            "n": len(seg),
            "ann_vol_pct": np.std(seg, ddof=1) * np.sqrt(ann) * 100,
        })
    return pd.DataFrame(rows)
