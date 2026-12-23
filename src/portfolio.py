"""Compute the frontier, benchmark and subsequent portfolio returns."""
import numpy as np
import pandas as pd

from src.evaluation import METHODS, compare, estimates, portfolio_stats
from src.markowitz import max_sharpe
from src.nsga3_optimizer import optimise
from src.preprocessing import daily_returns
from src.stock_selection import split_dates


def build_portfolios(prices, scores, risk_free=0.05, generations=80):
    _, signal_date = split_dates(prices)
    selected = scores.index[scores["Selected"]].tolist()
    if len(selected) != 10:
        raise ValueError("Expected exactly ten selected assets.")

    returns = daily_returns(prices[selected])
    mean, covariance = estimates(returns.loc[:signal_date])
    chosen, frontier = optimise(selected, mean, covariance, risk_free, generations)
    benchmark = max_sharpe(mean, covariance, risk_free)
    weights = np.array([chosen, benchmark])
    allocation = pd.DataFrame(weights.T, index=selected, columns=METHODS)
    allocation.index.name = "Stock"
    ret, vol, sharpe, hhi = portfolio_stats(weights, mean, covariance, risk_free)
    expected = pd.DataFrame({"Expected return": ret, "Volatility": vol, "Sharpe": sharpe,
                             "Diversification": 1 - hhi}, index=METHODS)
    expected.index.name = "Method"

    # Signal at close t. Assume the trade fills at close t+1, then start earning returns.
    future = returns.loc[returns.index > signal_date]
    comparison, wealth, drawdown = compare(future.iloc[1:], allocation, risk_free)
    wealth.loc[future.index[0]] = 1.0
    drawdown.loc[future.index[0]] = 0.0
    return {"allocation": allocation, "frontier": frontier, "expected": expected,
            "comparison": comparison, "wealth": wealth.sort_index(),
            "drawdown": drawdown.sort_index()}
