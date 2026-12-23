"""One row per common trading date, one column per asset."""
import numpy as np
import pandas as pd


def clean_prices(raw):
    prices = raw.copy()
    prices.index = pd.to_datetime(prices.index, errors="coerce")
    prices = prices.loc[prices.index.notna()]
    prices = prices.loc[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.replace([np.inf, -np.inf], np.nan)
    # Keep only shared dates. Backfilling would use a future quote.
    prices = prices.where(prices > 0).dropna()
    prices.index.name = "Date"
    if prices.columns.has_duplicates or len(prices) < 2:
        raise ValueError("Need unique symbols and at least two common dates with valid prices.")
    return prices


def daily_returns(prices):
    # A change from 100 to 101 means a simple return of 0.01.
    return prices.pct_change(fill_method=None).iloc[1:]
