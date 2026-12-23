"""Use the same assumptions for both portfolio methods."""
import numpy as np
import pandas as pd

DAYS = 252
CAP = 0.57
METHODS = ["NSGA-III", "Markowitz"]


def check_weights(weights):
    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite.")
    if np.min(weights) < -1e-8 or np.max(weights) > CAP + 1e-8:
        raise ValueError("Allocation outside the long-only 57% bound.")
    if not np.allclose(weights.sum(axis=-1), 1, rtol=0, atol=1e-7):
        raise ValueError("Weights must add up to one.")


def estimates(returns):
    mean = returns.mean().to_numpy() * DAYS
    covariance = returns.cov().to_numpy() * DAYS
    if np.linalg.eigvalsh(covariance).min() <= 1e-12:
        raise ValueError("Risk cannot be estimated reliably. Check for constant or duplicate series.")
    return mean, covariance


def portfolio_stats(weights, mean, covariance, risk_free):
    # Each row of weights is one portfolio. Variance is w' C w.
    expected = weights @ mean
    variance = ((weights @ covariance) * weights).sum(axis=-1)
    volatility = np.sqrt(variance)
    sharpe = (expected - risk_free) / volatility
    concentration = (weights ** 2).sum(axis=-1)
    return expected, volatility, sharpe, concentration


def compare(test_returns, allocation, risk_free):
    # A constant-weight backtest implies daily rebalancing without fees.
    daily = test_returns @ allocation
    wealth = (1 + daily).cumprod()
    # Include the initial capital when the first day is a loss.
    peak = wealth.cummax().clip(lower=1)
    drawdown = wealth / peak - 1
    result = pd.DataFrame(index=allocation.columns)
    result.index.name = "Method"
    result["Annual return"] = daily.mean() * DAYS
    result["Volatility"] = daily.std() * np.sqrt(DAYS)
    result["Sharpe"] = (result["Annual return"] - risk_free) / result["Volatility"].replace(0, np.nan)
    result["Max drawdown"] = drawdown.min()
    result["Diversification"] = 1 - (allocation ** 2).sum()
    result["Total return"] = wealth.iloc[-1] - 1
    return result, wealth, drawdown


def volatility_reduction(comparison):
    benchmark = comparison.loc["Markowitz", "Volatility"]
    optimised = comparison.loc["NSGA-III", "Volatility"]
    if benchmark == 0:
        return np.nan
    return 100 * (benchmark - optimised) / benchmark
