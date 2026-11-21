"""Load the return series."""
import numpy as np
import pandas as pd


def load_returns(path):
    """Read the CSV produced by the yfinance download and return a DataFrame indexed by date.

    Columns: Close, log_return (daily, decimal units).
    """
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    df = df[~df.index.duplicated()]
    if "log_return" not in df:
        df["log_return"] = np.log(df["Close"]).diff()
    df = df.dropna(subset=["log_return"])
    return df


def ann_vol(r, ann=252):
    """Annualised volatility: sample standard deviation times sqrt(ann)."""
    return np.std(r, ddof=1) * np.sqrt(ann)
