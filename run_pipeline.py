"""Run the full analysis, or selected steps.

    python run_pipeline.py                      # everything
    python run_pipeline.py --steps descriptives breaks
    python run_pipeline.py --steps simulation --quick   # small simulation to test the code

Outputs go to outputs/tables (CSV) and outputs/figures (PNG).
"""
import argparse
import time
import numpy as np
import pandas as pd

import config as C
from src.data import load_returns
from src import report_export as rx
from src import descriptives as ds, breaks as br, empirical as emp, simulation as sim, plots as pl, bootstrap as bs

STEPS = ["descriptives", "breaks", "empirical", "simulation", "export"]


def samples_from_regimes(df, labels):
    r = df["log_return"]
    out = {"Full sample": r.values, "Calm": r[labels == "calm"].values, "Turbulent": r[labels != "calm"].values}
    for name in C.EPISODES:
        seg = r[labels == name].values
        if len(seg) >= 250:                       # long enough to bootstrap on its own
            out[name] = seg
    return out


def step_descriptives(df, labels):
    samples = {"Full sample": df["log_return"].values,
               "Calm": df.loc[labels == "calm", "log_return"].values,
               "Turbulent": df.loc[labels != "calm", "log_return"].values}
    for name in C.EPISODES:
        samples[name] = df.loc[labels == name, "log_return"].values
    tab = ds.summary_table(samples, C.ANN)
    tab.to_csv(C.TAB_DIR / "T1_descriptive_statistics.csv", float_format="%.4f")
    acf = ds.acf_table(df["log_return"].values, 50)
    acf.to_csv(C.TAB_DIR / "T1b_acf_full_sample.csv", index=False, float_format="%.4f")
    pl.fig_series(df, C.EPISODES, C.FIG_DIR / "F1_index_and_returns.png")
    pl.fig_acf(acf, len(df), C.FIG_DIR / "F2_acf_returns_vs_squared.png")
    pl.fig_rolling_vol(df, labels, C.EPISODES, C.FIG_DIR / "F3_rolling_volatility.png")
    print(tab[["n", "vol_ann_pct", "excess_kurtosis", "acf1_r", "acf1_r2", "LB10_r2_p"]].round(3).to_string())


def step_breaks(df, labels):
    r = df["log_return"].values
    # 1) test the episode boundaries we impose
    rows = []
    for name, (s, e) in C.EPISODES.items():
        n_ep = int((labels == name).sum())
        w = C.BREAK_TEST_WINDOW
        start = br.variance_change_test(df, s, w, min(w, n_ep), C.ANN)
        end_date = df.index[df.index.searchsorted(pd.Timestamp(e), side="right")]
        end = br.variance_change_test(df, end_date, min(w, n_ep), w, C.ANN)
        rows += [dict(episode=name, boundary="start", **start), dict(episode=name, boundary="end", **end)]
    t = pd.DataFrame(rows)
    t.to_csv(C.TAB_DIR / "T2_episode_break_tests.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
    # 2) robustness: what does a purely data-driven search (ICSS) find?
    counts = []
    for test in ["it", "kappa2"]:
        cps = br.icss(r, test, C.ICSS_CRIT, C.ICSS_MIN_LEN)
        merged = br.merge_short(r, cps, C.MIN_SEGMENT)
        seg = br.segments_table(df, merged, C.ANN)
        seg.to_csv(C.TAB_DIR / f"T3_icss_{test}_segments.csv", index=False, float_format="%.2f")
        counts.append(dict(test=test, breaks_found=len(cps), breaks_after_merging=len(merged)))
        print(f"ICSS ({test}): {len(cps)} breaks found, {len(merged)} after merging segments < {C.MIN_SEGMENT} days")
    pd.DataFrame(counts).to_csv(C.TAB_DIR / "T3c_icss_counts.csv", index=False)


def step_empirical(df, labels):
    rng = np.random.default_rng(C.SEED)
    samples = samples_from_regimes(df, labels)
    rows = []
    for name, r in samples.items():
        t0 = time.time()
        rows += emp.infer_vol(name, r, rng, C.B_EMPIRICAL, C.BLOCK_LENGTHS, C.SCHEMES, C.ALPHA, C.ANN,
                              garch=True, garch_B=C.B_GARCH, garch_dist=C.GARCH_DIST)
        print(f"  {name}: n={len(r)}, {time.time() - t0:.0f}s")
    # full sample with resampling inside each regime (calm / turbulent) separately
    full = samples["Full sample"]
    est = np.std(full, ddof=1) * np.sqrt(C.ANN)
    l = bs.optimal_block_length(full)[0]
    reps = bs.boot_vol_stratified([samples["Calm"], samples["Turbulent"]], "sb", C.B_EMPIRICAL, rng, l, C.ANN)
    s = bs.summarize(est, reps, C.ALPHA)
    rows.append(dict(sample="Full sample", method="Stratified stationary bootstrap", scheme="sb", block_length=l,
                     block_rule="Politis-White", est=est, se=s["se"], ci_lo=s["pct_lo"], ci_hi=s["pct_hi"]))
    res = pd.DataFrame(rows)
    res.to_csv(C.TAB_DIR / "T4_empirical_inference_all_methods.csv", index=False, float_format="%.6f")

    # block lengths chosen by Politis-White
    pw = pd.DataFrame([dict(sample=k, **dict(zip(["stationary", "circular"], bs.optimal_block_length(v))))
                       for k, v in samples.items()])
    pw.to_csv(C.TAB_DIR / "T5_politis_white_block_lengths.csv", index=False, float_format="%.1f")
    print(pw.round(1).to_string(index=False))

    # volatility ratio turbulent / calm
    ratios = [emp.ratio_inference("Turbulent / Calm", samples["Turbulent"], samples["Calm"], rng,
                                  C.B_EMPIRICAL, sc, l_, C.ALPHA, C.ANN)
              for sc, l_ in [("iid", None), ("sb", bs.optimal_block_length(samples["Turbulent"])[0])]]
    pd.DataFrame(ratios).to_csv(C.TAB_DIR / "T6_volatility_ratio.csv", index=False, float_format="%.4f")

    # headline table: one row per sample and main method
    def pick(d, method, scheme=None, rule=None, l=None):
        q = d[d["method"] == method]
        if scheme: q = q[q["scheme"] == scheme]
        if rule: q = q[q["block_rule"] == rule]
        if l is not None: q = q[q["block_length"] == l]
        return q.iloc[0] if len(q) else None
    main = []
    for s in res["sample"].unique():
        d = res[res["sample"] == s]
        for label, args in [("Analytical i.i.d.", ("Analytical i.i.d.",)),
                            ("HAC (Newey-West)", ("HAC (Newey-West)",)),
                            ("i.i.d. bootstrap", ("bootstrap", "iid")),
                            ("Moving block, l=20", ("bootstrap", "mbb", "fixed", 20)),
                            ("Circular block, Politis-White l", ("bootstrap", "cbb", "Politis-White")),
                            ("Stationary, Politis-White l", ("bootstrap", "sb", "Politis-White")),
                            ("Stratified stationary", ("Stratified stationary bootstrap",)),
                            ("GARCH bootstrap", ("GARCH bootstrap",))]:
            row = pick(d, *args)
            if row is not None:
                main.append(dict(sample=s, label=label, est=row["est"], se=row["se"], lo=row["ci_lo"], hi=row["ci_hi"],
                                 block_length=row["block_length"]))
    main = pd.DataFrame(main)
    main.to_csv(C.TAB_DIR / "T4b_empirical_main_methods.csv", index=False, float_format="%.6f")
    pl.fig_se_vs_block(res, ["Full sample", "Calm", "Turbulent"], C.FIG_DIR / "F4_se_vs_block_length.png")
    pl.fig_ci_forest(main[main["sample"].isin(["Full sample", "Calm", "Turbulent"])],
                     C.FIG_DIR / "F5_confidence_intervals_by_method.png")
    show = main.copy()
    for c in ["est", "se", "lo", "hi"]:
        show[c] = show[c] * 100
    print(show.round(2).to_string(index=False))


def plot_simulation_from_tables():
    summ = pd.read_csv(C.TAB_DIR / "T8_simulation_summary.csv")
    pl.fig_sim(summ, "coverage", "Coverage of 95% interval", "Simulation: coverage of 95% intervals",
               C.FIG_DIR / "F6_sim_coverage.png", ref=0.95, ylim=(0.5, 1.02))
    pl.fig_sim(summ, "se_ratio", "Mean estimated SE / true SE", "Simulation: accuracy of the standard error",
               C.FIG_DIR / "F7_sim_se_ratio.png", ref=1.0, ylim=(0, 2))


def step_simulation(quick=False):
    cfg = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    if quick:
        cfg.update(SIM_REPS=40, SIM_B=199, SIM_TRUTH_REPS=1000)
    print("4th-moment condition (must be < 1):", {k: round(v, 3) for k, v in sim.fourth_moment_check(cfg).items()})
    t0 = time.time()
    raw, truth, tse = sim.run(cfg, C.SEED)
    raw.to_csv(C.TAB_DIR / "T7_simulation_raw.csv", index=False, float_format="%.6f")
    summ = sim.summarize(raw)
    summ.to_csv(C.TAB_DIR / "T8_simulation_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame({"true_vol": truth, "true_se": tse}).to_csv(C.TAB_DIR / "T9_simulation_truth.csv", float_format="%.6f")
    pl.fig_sim(summ, "coverage", "Coverage of 95% interval", "Simulation: coverage of 95% intervals",
               C.FIG_DIR / "F6_sim_coverage.png", ref=0.95, ylim=(0.5, 1.02))
    pl.fig_sim(summ, "se_ratio", "Mean estimated SE / true SE", "Simulation: accuracy of the standard error",
               C.FIG_DIR / "F7_sim_se_ratio.png", ref=1.0, ylim=(0, 2))
    print(f"Simulation: {cfg['SIM_REPS']} replications in {time.time() - t0:.0f}s")
    print("True vol:", {k: round(v * 100, 2) for k, v in truth.items()}, "| true SE:", {k: round(v * 100, 3) for k, v in tse.items()})
    key = summ[(summ["block_rule"] != "fixed") | (summ["scheme"] == "iid") | (summ["method"] != "bootstrap")]
    print(key[["sample", "method", "scheme", "coverage", "se_ratio", "covers_calm", "covers_turbulent", "valid_reps"]].round(3).to_string(index=False))


def step_export(df, labels):
    """Write LaTeX tables, PDF figures and numbers.tex into report/ (run after the other steps)."""
    num = rx.export(C, C.TAB_DIR, C.FIG_DIR, C.ROOT / "report", df)
    print(f"Wrote report/tables, report/figures and report/numbers.tex ({len(num)} numbers)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--quick", action="store_true", help="small simulation for testing")
    a = ap.parse_args()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df = load_returns(C.DATA_PATH)
    labels = br.regime_labels(df, C.EPISODES)
    print(f"Data: {len(df)} daily returns, {df.index[0].date()} to {df.index[-1].date()}; "
          f"turbulent days: {(labels != 'calm').sum()}")
    for s in a.steps:
        print(f"\n=== {s} ===")
        if s == "simulation":
            step_simulation(a.quick)
        else:
            globals()[f"step_{s}"](df, labels)


if __name__ == "__main__":
    main()
