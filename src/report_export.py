"""Write LaTeX tables, figures and key numbers into report/ for main.tex.

Tables are bare booktabs tabulars (captions and labels live in main.tex), so rerunning the
pipeline updates the report without touching the text. Key numbers quoted in the text are
written as LaTeX macros to report/numbers.tex.
"""
import shutil
import numpy as np
import pandas as pd


def _tabular(df, colspec, header, path):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _p(x):
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def export(cfg_mod, tab_dir, fig_dir, report_dir, df=None):
    out_t = report_dir / "tables"
    out_f = report_dir / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    for pdf in fig_dir.glob("*.pdf"):
        shutil.copy(pdf, out_f / pdf.name)

    num = {}

    # ---------------------------------------------------------------- descriptives
    d = pd.read_csv(tab_dir / "T1_descriptive_statistics.csv", index_col=0)
    t = pd.DataFrame({
        "Sample": d.index,
        "$n$": d["n"].astype(int).map("{:,}".format).str.replace(",", "{,}"),
        "Vol.\\ (\\%)": d["vol_ann_pct"].map("{:.1f}".format),
        "Mean (\\%)": d["mean_ann_pct"].map("{:.1f}".format),
        "Skew.": d["skewness"].map("{:.2f}".format),
        "Ex.\\ kurt.": d["excess_kurtosis"].map("{:.1f}".format),
        "$\\hat\\rho_1(r)$": d["acf1_r"].map("{:.3f}".format),
        "$\\hat\\rho_1(r^2)$": d["acf1_r2"].map("{:.3f}".format),
        "LB$_{10}(r^2)$ $p$": d["LB10_r2_p"].map(_p),
        "ARCH-LM $p$": d["ARCH_LM5_p"].map(_p),
    })
    _tabular(t, "lrrrrrrrrr", " & ".join(t.columns), out_t / "tab_descriptives.tex")
    num["NObs"] = f"{int(d.loc['Full sample', 'n']):,}".replace(",", "{,}")
    num["VolFull"] = f"{d.loc['Full sample', 'vol_ann_pct']:.1f}"
    num["VolCalm"] = f"{d.loc['Calm', 'vol_ann_pct']:.1f}"
    num["VolTurb"] = f"{d.loc['Turbulent', 'vol_ann_pct']:.1f}"
    num["NTurb"] = f"{int(d.loc['Turbulent', 'n']):,}".replace(",", "{,}")
    num["AcfR"] = f"{d.loc['Full sample', 'acf1_r']:.3f}"
    num["AcfRsq"] = f"{d.loc['Full sample', 'acf1_r2']:.3f}"
    num["KurtFull"] = f"{d.loc['Full sample', 'excess_kurtosis']:.1f}"

    # ---------------------------------------------------------------- break tests
    b = pd.read_csv(tab_dir / "T2_episode_break_tests.csv")
    t = pd.DataFrame({
        "Episode": b["episode"], "Boundary": b["boundary"], "Date": b["date"],
        "Vol.\\ before (\\%)": b["vol_before_pct"].map("{:.1f}".format),
        "Vol.\\ after (\\%)": b["vol_after_pct"].map("{:.1f}".format),
        "Ratio": b["ratio"].map("{:.2f}".format),
        "$t$": b["t_stat"].map("{:.2f}".format),
        "$p$": b["p_value"].map(_p),
    })
    _tabular(t, "llcrrrrr", " & ".join(t.columns), out_t / "tab_break_tests.tex")
    num["BreaksSig"] = str(int((b["p_value"] < 0.05).sum()))
    num["BreaksTotal"] = str(len(b))
    for test, key in [("it", "IcssIT"), ("kappa2", "IcssKappa")]:
        seg = pd.read_csv(tab_dir / f"T3_icss_{test}_segments.csv")
        num[key + "Segments"] = str(len(seg))
    cnt = pd.read_csv(tab_dir / "T3c_icss_counts.csv").set_index("test")
    num["IcssITBreaks"] = str(int(cnt.loc["it", "breaks_found"]))
    num["IcssKappaBreaks"] = str(int(cnt.loc["kappa2", "breaks_found"]))
    seg = pd.read_csv(tab_dir / "T3_icss_it_segments.csv")
    t = pd.DataFrame({"Seg.": seg["segment"], "Start": seg["start"], "End": seg["end"],
                      "$n$": seg["n"], "Vol.\\ (\\%)": seg["ann_vol_pct"].map("{:.1f}".format)})
    _tabular(t, "rllrr", " & ".join(t.columns), out_t / "tab_icss_it_segments.tex")

    # ---------------------------------------------------------------- empirical inference
    m = pd.read_csv(tab_dir / "T4b_empirical_main_methods.csv")
    order = list(dict.fromkeys(m["label"]))
    samples = ["Full sample", "Calm", "Turbulent"]
    rows = []
    for lab in order:
        r = {"Method": lab}
        for s in samples:
            q = m[(m["label"] == lab) & (m["sample"] == s)]
            if len(q):
                q = q.iloc[0]
                r[s + " SE"] = f"{q['se'] * 100:.2f}"
                r[s + " CI"] = f"[{q['lo'] * 100:.1f}, {q['hi'] * 100:.1f}]"
            else:
                r[s + " SE"], r[s + " CI"] = "--", "--"
        rows.append(r)
    t = pd.DataFrame(rows)
    head = ("Method & \\multicolumn{2}{c}{Full sample} & \\multicolumn{2}{c}{Calm} & \\multicolumn{2}{c}{Turbulent} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n & SE & 95\\% CI & SE & 95\\% CI & SE & 95\\% CI")
    est = {s: m[m["sample"] == s]["est"].iloc[0] * 100 for s in samples}
    _tabular(t, "lrcrcrc", head, out_t / "tab_inference_main.tex")
    # episodes
    rows = []
    for lab in order:
        r = {"Method": lab}
        for s in [x for x in m["sample"].unique() if x not in samples]:
            q = m[(m["label"] == lab) & (m["sample"] == s)]
            r[s] = f"{q.iloc[0]['se'] * 100:.2f}" if len(q) else "--"
        rows.append(r)
    t = pd.DataFrame(rows)
    t = t[(t.drop(columns="Method") != "--").any(axis=1)]
    _tabular(t, "l" + "r" * (len(t.columns) - 1), " & ".join(t.columns), out_t / "tab_inference_episodes.tex")

    def get(s, lab, col):
        return m[(m["sample"] == s) & (m["label"] == lab)].iloc[0][col] * 100
    num["SEiidFull"] = f"{get('Full sample', 'i.i.d. bootstrap', 'se'):.2f}"
    num["SEhacFull"] = f"{get('Full sample', 'HAC (Newey-West)', 'se'):.2f}"
    num["SEsbFull"] = f"{get('Full sample', 'Stationary, Politis-White l', 'se'):.2f}"
    num["SEratioFull"] = f"{get('Full sample', 'Stationary, Politis-White l', 'se') / get('Full sample', 'i.i.d. bootstrap', 'se'):.1f}"

    pw = pd.read_csv(tab_dir / "T5_politis_white_block_lengths.csv")
    t = pd.DataFrame({"Sample": pw["sample"], "Stationary (mean block)": pw["stationary"].map("{:.0f}".format),
                      "Circular (block)": pw["circular"].map("{:.0f}".format)})
    _tabular(t, "lrr", " & ".join(t.columns), out_t / "tab_block_lengths.tex")
    num["PWFull"] = f"{pw.loc[pw['sample'] == 'Full sample', 'stationary'].iloc[0]:.0f}"

    ra = pd.read_csv(tab_dir / "T6_volatility_ratio.csv")
    t = pd.DataFrame({"Scheme": ra["scheme"].map({"iid": "i.i.d. bootstrap", "sb": "Stationary bootstrap"}),
                      "Block length": ra["block_length"].map(lambda x: "--" if pd.isna(x) else f"{x:.0f}"),
                      "Ratio": ra["ratio"].map("{:.2f}".format), "SE": ra["se"].map("{:.3f}".format),
                      "95\\% CI": [f"[{a:.2f}, {b:.2f}]" for a, b in zip(ra["ci_lo"], ra["ci_hi"])]})
    _tabular(t, "lrrrc", " & ".join(t.columns), out_t / "tab_vol_ratio.tex")
    sb = ra[ra["scheme"] == "sb"].iloc[0]
    num["Ratio"] = f"{sb['ratio']:.2f}"
    num["RatioLo"] = f"{sb['ci_lo']:.2f}"
    num["RatioHi"] = f"{sb['ci_hi']:.2f}"

    # ---------------------------------------------------------------- simulation
    ss = pd.read_csv(tab_dir / "T8_simulation_summary.csv")
    truth = pd.read_csv(tab_dir / "T9_simulation_truth.csv", index_col=0)
    def pick(sample, method, scheme=None, rule=None):
        q = ss[(ss["sample"] == sample) & (ss["method"] == method)]
        if scheme: q = q[q["scheme"] == scheme]
        if rule: q = q[q["block_rule"] == rule]
        return q.iloc[0] if len(q) else None
    methods = [("Analytical i.i.d.", "Analytical i.i.d.", None, None),
               ("HAC (Newey-West)", "HAC (Newey-West)", None, None),
               ("i.i.d. bootstrap", "bootstrap", "iid", None),
               ("Moving block (PW)", "bootstrap", "mbb", "Politis-White"),
               ("Circular block (PW)", "bootstrap", "cbb", "Politis-White"),
               ("Stationary (PW)", "bootstrap", "sb", "Politis-White"),
               ("Stratified stationary", "Stratified stationary bootstrap", None, None),
               ("GARCH bootstrap", "GARCH bootstrap", None, None)]
    rows = []
    for lab, meth, sc, rule in methods:
        r = {"Method": lab}
        for s in ["calm", "turbulent", "full"]:
            q = pick(s, meth, sc, rule)
            if q is None or pd.isna(q["coverage"]):
                r[s + "c"], r[s + "r"] = "--", "--"
            else:
                r[s + "c"] = f"{q['coverage']:.2f}"
                r[s + "r"] = f"{q['se_ratio']:.2f}" if q["se_ratio"] < 10 else "$>$10"
                if q["valid_reps"] < q["reps"]:
                    r[s + "c"] += f"$^{{a}}$"
        rows.append(r)
    t = pd.DataFrame(rows)
    head = ("Method & \\multicolumn{2}{c}{Calm} & \\multicolumn{2}{c}{Turbulent} & \\multicolumn{2}{c}{Full sample} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n & Cov. & SE ratio & Cov. & SE ratio & Cov. & SE ratio")
    _tabular(t, "lrrrrrr", head, out_t / "tab_sim_main.tex")
    g = pick("full", "GARCH bootstrap")
    num["SimGarchFailed"] = str(int(g["reps"] - g["valid_reps"])) if g is not None else "--"
    num["SimReps"] = str(int(ss["reps"].max()))
    q = pick("calm", "bootstrap", "iid"); num["SimCovIidCalm"] = f"{q['coverage']:.2f}"
    q = pick("calm", "bootstrap", "sb", "Politis-White"); num["SimCovSbCalm"] = f"{q['coverage']:.2f}"

    fx = ss[(ss["method"] == "bootstrap") & (ss["block_rule"] == "fixed") & (ss["scheme"] != "iid")]
    pv = fx.pivot_table(index=["sample", "scheme"], columns="block_length", values="coverage").reset_index()
    pv["sample"] = pv["sample"].str.capitalize()
    pv["scheme"] = pv["scheme"].map({"mbb": "Moving", "cbb": "Circular", "sb": "Stationary"})
    cols = [c for c in pv.columns if c not in ("sample", "scheme")]
    t = pd.DataFrame({"Sample": pv["sample"], "Scheme": pv["scheme"],
                      **{f"$\\ell={int(c)}$": pv[c].map("{:.2f}".format) for c in cols}})
    _tabular(t, "ll" + "r" * len(cols), " & ".join(t.columns), out_t / "tab_sim_coverage_by_block.tex")

    reg = cfg_mod.SIM_REGIMES
    t = pd.DataFrame([
        {"Regime": k.capitalize(), "$n$": cfg_mod.SIM_N[i], "$\\omega$": v["omega"], "$\\alpha$": v["alpha"],
         "$\\beta$": v["beta"], "$\\alpha+\\beta$": f"{v['alpha'] + v['beta']:.2f}",
         "True vol.\\ (\\%)": f"{truth.loc[k, 'true_vol'] * 100:.1f}",
         "True SE (pp)": f"{truth.loc[k, 'true_se'] * 100:.2f}"}
        for i, (k, v) in enumerate(reg.items())])
    _tabular(t, "lrrrrrrr", " & ".join(t.columns), out_t / "tab_sim_design.tex")
    num["SimDF"] = str(cfg_mod.SIM_DF)
    num["SimB"] = str(cfg_mod.SIM_B)
    num["BEmp"] = f"{cfg_mod.B_EMPIRICAL:,}".replace(",", "{,}")
    if df is not None:
        fmt = lambda ts: f"{ts.day} {ts.strftime('%B %Y')}"
        num["DataStart"], num["DataEnd"] = fmt(df.index[0]), fmt(df.index[-1])

    lines = ["% Generated by run_pipeline.py --steps export. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items() if v != ""]
    (report_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return num
