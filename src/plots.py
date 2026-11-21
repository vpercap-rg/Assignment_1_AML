"""Figures for the report (static PNGs, light theme, fixed categorical colour order)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SCHEME_COLOR = {"iid": SERIES[0], "mbb": SERIES[1], "cbb": SERIES[2], "sb": SERIES[3]}
SCHEME_NAME = {"iid": "i.i.d. bootstrap", "mbb": "Moving block", "cbb": "Circular block", "sb": "Stationary"}
SHADE = "#e9e7e1"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "figure.dpi": 150,
})


def _save(fig, path):
    """Save PNG (for viewing) and PDF (vector, for the LaTeX report) side by side."""
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _shade_episodes(ax, episodes):
    for s, e in episodes.values():
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=SHADE, lw=0, zorder=0)


def fig_series(df, episodes, path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    _shade_episodes(axes[0], episodes)
    axes[0].plot(df.index, df["Close"], color=SERIES[0], lw=1.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Index level (log scale)")
    axes[0].set_title("S&P 500 index and daily log returns (shaded: turbulent episodes)")
    _shade_episodes(axes[1], episodes)
    axes[1].plot(df.index, df["log_return"] * 100, color=SERIES[0], lw=0.5)
    axes[1].set_ylabel("Daily log return (%)")
    fig.tight_layout()
    _save(fig, path)


def fig_acf(acf_df, n, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    band = 1.96 / np.sqrt(n)
    for ax, col, title in [(axes[0], "acf_r", "Returns"), (axes[1], "acf_r2", "Squared returns")]:
        ax.vlines(acf_df["lag"], 0, acf_df[col], color=SERIES[0], lw=2)
        ax.axhspan(-band, band, color=SHADE, lw=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"Autocorrelation: {title.lower()}")
        ax.set_xlabel("Lag (trading days)")
    axes[0].set_ylabel("Autocorrelation")
    fig.tight_layout()
    _save(fig, path)


def fig_rolling_vol(df, labels, episodes, path, window=63, ann=252):
    rv = df["log_return"].rolling(window).std() * np.sqrt(ann) * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    _shade_episodes(ax, episodes)
    ax.plot(rv.index, rv, color=SERIES[0], lw=1, label=f"Rolling {window}-day volatility")
    for name, color in [("calm", SERIES[2]), ("turbulent", SERIES[1])]:
        mask = (labels == "calm") if name == "calm" else (labels != "calm")
        v = df.loc[mask, "log_return"].std() * np.sqrt(ann) * 100
        ax.axhline(v, color=color, lw=1.5, ls="--", label=f"{name.capitalize()} regime: {v:.1f}%")
    ax.set_ylabel("Annualised volatility (%)")
    ax.set_title("Rolling volatility and regime averages")
    ax.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, path)


def fig_se_vs_block(res, samples, path):
    """res: empirical results table; samples: list of sample names to show."""
    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.8), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, samples):
        d = res[res["sample"] == s]
        for sc in ["mbb", "cbb", "sb"]:
            dd = d[(d["method"] == "bootstrap") & (d["scheme"] == sc) & d["block_length"].notna()
                   & (d["block_rule"] == "fixed")].sort_values("block_length")
            ax.plot(dd["block_length"], dd["se"] * 100, marker="o", ms=4, color=SCHEME_COLOR[sc],
                    label=SCHEME_NAME[sc])
        iid = d[(d["method"] == "bootstrap") & (d["scheme"] == "iid")]["se"].iloc[0] * 100
        hac = d[d["method"] == "HAC (Newey-West)"]["se"].iloc[0] * 100
        ax.axhline(iid, color=SCHEME_COLOR["iid"], lw=1.5, ls="--", label="i.i.d. bootstrap")
        ax.axhline(hac, color=INK2, lw=1.5, ls=":", label="HAC (Newey-West)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([5, 10, 20, 40, 80, 160])
        ax.set_xticklabels(["5", "10", "20", "40", "80", "160"])
        ax.set_xlabel("Block length (days)")
        ax.set_title(s)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Standard error of volatility (pp)")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Bootstrap standard error of annualised volatility vs block length", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def fig_ci_forest(ci_df, path):
    """ci_df columns: sample, label, est, lo, hi."""
    samples = list(dict.fromkeys(ci_df["sample"]))
    fig, axes = plt.subplots(1, len(samples), figsize=(4.2 * len(samples), 0.42 * ci_df.groupby("sample").size().max() + 1.4))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, samples):
        d = ci_df[ci_df["sample"] == s].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        ax.hlines(y, d["lo"] * 100, d["hi"] * 100, color=SERIES[0], lw=2)
        ax.plot(d["est"] * 100, y, "o", color=SERIES[0], ms=5, mec=SURFACE, mew=1.5)
        ax.set_yticks(y)
        ax.set_yticklabels(d["label"] if s == samples[0] else [""] * len(d))
        ax.set_title(s)
        ax.set_xlabel("Annualised volatility (%)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("95% confidence intervals for annualised volatility, by method", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def fig_sim(summary, metric, ylabel, title, path, ref=None, ylim=None):
    samples = list(dict.fromkeys(summary["sample"]))
    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, samples):
        d = summary[summary["sample"] == s]
        for sc in ["mbb", "cbb", "sb"]:
            dd = d[(d["method"] == "bootstrap") & (d["scheme"] == sc) & (d["block_rule"] == "fixed")]
            dd = dd.sort_values("block_length")
            ax.plot(dd["block_length"], dd[metric], marker="o", ms=4, color=SCHEME_COLOR[sc], label=SCHEME_NAME[sc])
        for m, ls, col, lab in [("bootstrap", "--", SCHEME_COLOR["iid"], "i.i.d. bootstrap"),
                                ("HAC (Newey-West)", ":", INK2, "HAC (Newey-West)"),
                                ("Analytical i.i.d.", "-.", SERIES[4], "Analytical i.i.d."),
                                ("GARCH bootstrap", (0, (1, 1)), SERIES[6], "GARCH bootstrap")]:
            sel = d[(d["method"] == m)] if m != "bootstrap" else d[(d["method"] == m) & (d["scheme"] == "iid")]
            if len(sel) and np.isfinite(sel[metric].iloc[0]):
                v = sel[metric].iloc[0]
                if ylim is not None and v > ylim[1]:
                    ax.annotate(f"{lab}: {v:.1f} (off scale)", xy=(0.02, 0.97), xycoords="axes fraction",
                                va="top", fontsize=8, color=INK2)
                    continue
                ax.axhline(v, color=col, ls=ls, lw=1.5, label=lab)
        if ref is not None:
            ax.axhline(ref, color=INK, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([5, 10, 20, 40, 80])
        ax.set_xticklabels(["5", "10", "20", "40", "80"])
        ax.set_xlabel("Block length (days)")
        ax.set_title(s)
    if ylim is not None:
        axes[0].set_ylim(*ylim)
    axes[0].set_ylabel(ylabel)
    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _save(fig, path)
