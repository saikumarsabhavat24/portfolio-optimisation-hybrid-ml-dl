import numpy as np
import pandas as pd
import pytest

from src.data_collection import SAMPLE, read_csv
from src.evaluation import (CAP, check_weights, compare, estimates, portfolio_stats,
                            volatility_reduction)
from src.markowitz import max_sharpe
from src.nsga3_optimizer import normalise, optimise
from src.portfolio import build_portfolios
from src.preprocessing import daily_returns
from src.stock_selection import rank_stocks, split_dates


def test_normalisation_and_bounds():
    weights = normalise(np.array([[0, 0, 0], [1, 0, 0], [2, 3, -1]]))
    check_weights(weights)
    np.testing.assert_allclose(weights[1], [0.57, 0.215, 0.215])
    for bad in [[-0.1, 0.55, 0.55], [0.58, 0.22, 0.2], [0.1, 0.1, 0.1]]:
        with pytest.raises(ValueError):
            check_weights(np.array(bad))


def test_markowitz_known_optimum_and_negative_excess():
    mean = np.full(10, 0.10)
    covariance = np.eye(10) * 0.04
    answer = max_sharpe(mean, covariance, 0.05)
    np.testing.assert_allclose(answer, 0.1, atol=1e-5)
    ret, vol, sharpe, hhi = portfolio_stats(answer, mean, covariance, 0.05)
    assert ret == pytest.approx(0.1)
    assert vol == pytest.approx(0.2 / np.sqrt(10))
    assert sharpe == pytest.approx(0.05 / vol)
    assert hhi == pytest.approx(0.1)
    negative = max_sharpe(mean, covariance, 0.11)
    check_weights(negative)
    assert negative.max() == CAP
    assert np.count_nonzero(negative) == 2


def test_frontier_has_no_internal_dominance():
    prices = read_csv(SAMPLE).iloc[:350, :10]
    mean, cov = estimates(daily_returns(prices))
    chosen, front = optimise(prices.columns, mean, cov, 0.05, generations=8)
    check_weights(front[prices.columns].to_numpy())
    assert front["Chosen"].sum() == 1
    assert front.loc[front["Ideal distance"].idxmin(), "Chosen"]
    np.testing.assert_allclose(chosen, front.loc[front["Chosen"], prices.columns].iloc[0])
    goals = np.column_stack([front.Volatility, -front["Expected return"],
                             -front.Sharpe, -front.Diversification])
    for point in goals:
        better = (goals <= point).all(axis=1) & (goals < point).any(axis=1)
        assert not better.any()
    markowitz = max_sharpe(mean, cov, 0.05)
    assert portfolio_stats(markowitz, mean, cov, 0.05)[2] >= front.Sharpe.max() - 1e-6


def test_first_day_loss_and_volatility_reduction():
    returns = pd.DataFrame({"A": [-0.05, 0.05], "B": [-0.1, 0.1]})
    allocation = pd.DataFrame({"NSGA-III": [1, 0], "Markowitz": [0, 1]}, index=["A", "B"])
    result, wealth, drawdown = compare(returns, allocation, 0.0)
    assert result.loc["Markowitz", "Max drawdown"] == pytest.approx(-0.10)
    assert drawdown.iloc[0, 0] == pytest.approx(-0.05)
    assert wealth.iloc[-1, 0] == pytest.approx(0.95 * 1.05)
    assert volatility_reduction(result) == pytest.approx(50)
    result.loc["Markowitz", "Volatility"] = 0
    assert np.isnan(volatility_reduction(result))


def test_future_prices_cannot_change_weights():
    prices = read_csv(SAMPLE).head(300)
    scores = rank_stocks(pd.DataFrame({"score": np.arange(12) / 12}, index=prices.columns))
    _, signal = split_dates(prices)
    original = build_portfolios(prices, scores, generations=5)
    changed = prices.copy()
    changed.iloc[-5:, 5] *= 1.4
    second = build_portfolios(changed, scores, generations=5)
    pd.testing.assert_frame_equal(original["allocation"], second["allocation"])
    assert original["wealth"].index[0] == prices.index[prices.index.get_loc(signal) + 1]
    assert not original["comparison"].equals(second["comparison"])
