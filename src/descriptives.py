"""Summary statistics and dependence diagnostics (Ljung-Box, ARCH-LM)."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf


def summary_stats(r, ann=252):
    r = np.asarray(r, float)
    lb_r = acorr_ljungbox(r, lags=[10], return_df=True)
    lb_r2 = acorr_ljungbox((r - r.mean()) ** 2, lags=[10], return_df=True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        arch_lm = het_arch(r - r.mean(), nlags=5)
    return {
        "n": len(r),
        "mean_ann_pct": r.mean() * ann * 100,
        "vol_ann_pct": r.std(ddof=1) * np.sqrt(ann) * 100,
        "skewness": stats.skew(r),
        "excess_kurtosis": stats.kurtosis(r),
        "min_pct": r.min() * 100,
        "max_pct": r.max() * 100,
        "acf1_r": acf(r, nlags=1, fft=True)[1],
        "acf1_r2": acf((r - r.mean()) ** 2, nlags=1, fft=True)[1],
        "LB10_r_p": float(lb_r["lb_pvalue"].iloc[0]),
        "LB10_r2_p": float(lb_r2["lb_pvalue"].iloc[0]),
        "ARCH_LM5_p": float(arch_lm[1]),
    }


def summary_table(samples, ann=252):
    """samples: dict name -> array of returns."""
    return pd.DataFrame({k: summary_stats(v, ann) for k, v in samples.items()}).T


def acf_table(r, nlags=50):
    r = np.asarray(r, float)
    return pd.DataFrame({
        "lag": np.arange(1, nlags + 1),
        "acf_r": acf(r, nlags=nlags, fft=True)[1:],
        "acf_r2": acf((r - r.mean()) ** 2, nlags=nlags, fft=True)[1:],
        "acf_abs_r": acf(np.abs(r - r.mean()), nlags=nlags, fft=True)[1:],
    })
