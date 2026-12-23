"""Indicators measured after the close on day t."""
import numpy as np
import pandas as pd


def indicators(price):
    features = pd.DataFrame(index=price.index)
    features["Price"] = price
    features["Return"] = price.pct_change(fill_method=None)
    features["Lag 1"] = features["Return"].shift(1)
    features["Lag 2"] = features["Return"].shift(2)
    for days in [5, 10, 20]:
        # A simple moving average gives equal weight to recent closes.
        features[f"SMA {days}"] = price.rolling(days).mean()

    # Exponential averages put more weight on recent closes.
    features["EMA 12"] = price.ewm(span=12, adjust=False).mean()
    slow = price.ewm(span=26, adjust=False).mean()
    features["MACD"] = features["EMA 12"] - slow

    # Simple 14-day RSI. A completely flat window is neutral.
    change = price.diff()
    gains = change.clip(lower=0).rolling(14).mean()
    losses = (-change.clip(upper=0)).rolling(14).mean()
    rsi = 100 * gains / (gains + losses)
    features["RSI 14"] = rsi.mask(gains + losses == 0, 50)
    features["Momentum 10"] = price.pct_change(10, fill_method=None)
    features["Volatility 20"] = features["Return"].rolling(20).std()
    return features


def model_inputs(price):
    # Convert price levels to ratios so expensive stocks are comparable to cheap ones.
    features = indicators(price)
    for column in ["SMA 5", "SMA 10", "SMA 20", "EMA 12"]:
        features[column] = price / features[column] - 1
    features["MACD"] = features["MACD"] / price
    return features.drop(columns="Price").dropna()


def make_examples(history, window=10):
    """One sequence per stock and date. Never cross from one stock to another."""
    sequences = []
    rows = []
    forecasts = []
    for symbol in history:
        price = history[symbol]
        features = model_inputs(price)
        values = features.to_numpy()
        # The target, never an input, compares tomorrow's close with today's.
        next_return = price.shift(-1) / price - 1
        for i in range(window - 1, len(values) - 1):
            date = features.index[i]
            sequences.append(values[i - window + 1:i + 1])
            rows.append([date, symbol, int(next_return.loc[date] > 0)])
        # Today has no known label. Reserve its window for stock selection.
        forecasts.append(values[-window:])

    labels = pd.DataFrame(rows, columns=["Date", "Stock", "Actual"])
    labels = labels.sort_values(["Date", "Stock"])
    x = np.array(sequences)[labels.index]
    return x, labels.reset_index(drop=True), np.array(forecasts)
