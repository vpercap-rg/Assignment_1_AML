"""Project settings. Change values here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "sp500_daily_returns_yahoo.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

SEED = 20261121          # one seed for the whole project, so every number is reproducible
ANN = 252                # trading days per year (annualisation factor)
ALPHA = 0.05             # 95% confidence intervals

# ---------------------------------------------------------------- bootstrap
B_EMPIRICAL = 1999       # bootstrap replications on the real data
BLOCK_LENGTHS = [5, 10, 20, 40, 80, 160]   # fixed block lengths to compare (days)
SCHEMES = ["iid", "mbb", "cbb", "sb"]      # i.i.d., moving block, circular block, stationary

# ---------------------------------------------------------------- regimes
# Turbulent episodes (start, end), inclusive. Every other day is "calm".
# Each start and end date is tested for a change in variance (HAC-robust test, see breaks.py).
EPISODES = {
    "Black Monday 1987": ("1987-10-14", "1987-12-31"),
    "Dot-com bust":      ("2000-03-24", "2003-03-31"),
    "Financial crisis":  ("2007-10-09", "2009-06-30"),
    "COVID crash":       ("2020-02-20", "2020-06-30"),
    "2022 bear market":  ("2022-01-04", "2022-10-12"),
}
BREAK_TEST_WINDOW = 250  # trading days before/after each date used in the variance-change test

# ---------------------------------------------------------------- break detection (ICSS), robustness only
ICSS_CRIT = 1.358        # 5% asymptotic critical value for both the IT and kappa2 statistics
ICSS_MIN_LEN = 20        # minimum segment length the algorithm will split
MIN_SEGMENT = 250        # for reporting: segments shorter than this are merged into a neighbour

# ---------------------------------------------------------------- GARCH parametric bootstrap
GARCH_DIST = "t"         # innovation distribution for the fitted GARCH(1,1): "normal" or "t"
B_GARCH = 499            # simulated paths for the GARCH bootstrap

# ---------------------------------------------------------------- simulation study
SIM_REPS = 300           # Monte Carlo replications (each one = one simulated "observed" sample)
SIM_B = 499              # bootstrap replications inside each Monte Carlo replication
SIM_TRUTH_REPS = 5000    # replications used to compute the true sampling distribution
SIM_N = (1000, 1000)     # observations in regime 1 and regime 2 (about 4 years each)
# GARCH(1,1) parameters per regime, daily returns in percent: omega, alpha, beta
# Keep beta^2 + 2*alpha*beta + k*alpha^2 < 1 (k = E[z^4]): that is the condition for a finite
# 4th moment of returns, which the volatility estimator needs (lecture: finite 4th moments for the
# variance). Values near 1 make every method converge very slowly. simulation.fourth_moment_check()
# prints the value for each regime.
SIM_REGIMES = {
    "calm":      dict(omega=0.0333, alpha=0.05, beta=0.90),  # persistence 0.95, unconditional vol ~13% p.a.
    "turbulent": dict(omega=0.28,   alpha=0.08, beta=0.85),  # persistence 0.93, unconditional vol ~32% p.a.
}
SIM_DF = 8               # Student-t degrees of freedom for simulated innovations
SIM_BLOCK_LENGTHS = [5, 10, 20, 40, 80]
SIM_INCLUDE_GARCH = True # the GARCH bootstrap is the slowest method; set False for quick runs
