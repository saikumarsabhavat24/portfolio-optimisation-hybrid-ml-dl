"""Load adjusted daily prices or the clearly labelled offline exercise."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/sample/synthetic_prices.csv"
NSE = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
       "ITC.NS", "LT.NS", "SBIN.NS", "BHARTIARTL.NS", "HINDUNILVR.NS",
       "AXISBANK.NS", "MARUTI.NS"]
DEMO = [f"DEMO{i:02d}" for i in range(1, 13)]


def make_sample():
    """Simulated business days and fictional prices. No exchange data here."""
    dates = pd.bdate_range("2021-01-01", "2025-12-31", name="Date")
    rng = np.random.default_rng(42)
    market = rng.normal(0.0003, 0.008, len(dates))
    prices = pd.DataFrame(index=dates)
    for i, symbol in enumerate(DEMO):
        # Shared market moves create correlation. Some series have larger shocks.
        noise = rng.normal(size=len(dates))
        if i % 2 == 1:
            noise = rng.standard_t(6, size=len(dates))
        changes = market + (0.007 + 0.0007 * i) * noise
        prices[symbol] = 100 * np.exp(changes.cumsum())
    prices.to_csv(SAMPLE, float_format="%.6f")


def read_csv(path):
    return pd.read_csv(path, index_col="Date", parse_dates=["Date"])


def load_sample(symbols, start, end):
    return read_csv(SAMPLE).loc[str(start):str(end), symbols]


def download_prices(symbols, start, end):
    import yfinance as yf

    # Yahoo excludes its end date. Our form includes both endpoints.
    end_exclusive = pd.Timestamp(end) + pd.Timedelta(days=1)
    try:
        data = yf.download(symbols, start=str(start), end=end_exclusive.date(),
                           interval="1d", auto_adjust=False, progress=False,
                           threads=False, timeout=12)
    except Exception as error:
        raise RuntimeError(f"Yahoo Finance download failed. {error}") from error
    if data.empty or "Adj Close" not in data:
        raise RuntimeError("Yahoo Finance returned no adjusted prices. Check access, dates and tickers.")
    prices = data["Adj Close"].reindex(columns=symbols)
    missing = prices.columns[prices.isna().all()].tolist()
    if missing:
        raise RuntimeError("No adjusted data for " + ", ".join(missing))
    prices.index.name = "Date"
    return prices


if __name__ == "__main__":
    make_sample()
