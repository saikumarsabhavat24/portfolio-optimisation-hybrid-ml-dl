import numpy as np
import pandas as pd
import pytest
from scipy.stats import jarque_bera

from src.data_collection import DEMO, SAMPLE, download_prices, load_sample, read_csv
from src.feature_engineering import indicators, make_examples
from src.preprocessing import clean_prices, daily_returns
from src.statistical_analysis import describe, normality
from src.stock_selection import split_dates


def test_download_uses_adjusted_close_and_inclusive_end(monkeypatch):
    import yfinance as yf

    def fake_download(symbols, **kwargs):
        assert str(kwargs["end"]) == "2024-01-03"
        assert kwargs["auto_adjust"] is False
        assert kwargs["interval"] == "1d"
        dates = pd.date_range("2024-01-01", periods=2)
        return pd.DataFrame({("Adj Close", "A"): [10, 11], ("Close", "A"): [20, 21]}, index=dates)

    monkeypatch.setattr(yf, "download", fake_download)
    prices = download_prices(["A"], "2024-01-01", "2024-01-02")
    assert prices["A"].tolist() == [10, 11]
    with pytest.raises(RuntimeError, match="No adjusted data"):
        download_prices(["A", "B"], "2024-01-01", "2024-01-02")
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(RuntimeError, match="no adjusted prices"):
        download_prices(["A"], "2024-01-01", "2024-01-02")


def test_sample_and_csv(tmp_path):
    sample = load_sample(DEMO[:10], "2021-02-01", "2021-02-05")
    assert sample.shape == (5, 10)
    path = tmp_path / "sample.csv"
    sample.to_csv(path)
    pd.testing.assert_frame_equal(read_csv(path), sample)


def test_cleaning_and_simple_returns():
    dates = ["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    raw = pd.DataFrame({"A": [103, 100, 110, 121, 0], "B": [25, 20, 18, None, 16]}, index=dates)
    prices = clean_prices(raw)
    assert len(prices) == 2
    np.testing.assert_allclose(daily_returns(prices).iloc[0], [0.1, -0.1])
    with pytest.raises(ValueError):
        clean_prices(raw.tail(1))


def test_summary_and_normality_decisions():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"normal": rng.normal(size=3000), "skewed": rng.exponential(size=3000)})
    result = describe(frame)
    assert result["statistics"].loc["normal", "mean"] == pytest.approx(frame["normal"].mean())
    np.testing.assert_allclose(result["covariance"], np.cov(frame.T))
    np.testing.assert_allclose(result["correlation"], np.corrcoef(frame.T))
    assert result["rolling_volatility"].iloc[19, 0] == pytest.approx(frame.iloc[:20, 0].std())
    jb = result["jarque_bera"]
    assert jb["Normality at 5%"].tolist() == ["Fail to reject", "Reject"]
    assert jb.loc["normal", "JB statistic"] == pytest.approx(jarque_bera(frame["normal"]).statistic)
    assert normality(pd.DataFrame({"flat": [2] * 20})).iloc[0, 2] == "Undefined"


def test_indicators_and_no_future_dependency():
    prices = pd.Series(np.arange(1.0, 70))
    features = indicators(prices)
    assert features.loc[19, "SMA 20"] == 10.5
    assert features.loc[25, "RSI 14"] == 100
    assert features.loc[21, "Lag 1"] == pytest.approx(1 / 20)
    assert indicators(prices * 0 + 1).iloc[-1]["RSI 14"] == 50
    prices.iloc[40:] *= 2
    pd.testing.assert_frame_equal(features.iloc[:40], indicators(prices).iloc[:40])


def test_alignment_of_sequences_and_labels():
    prices = read_csv(SAMPLE).iloc[:300, :2]
    train_end, signal = split_dates(prices)
    history = prices.loc[:signal]
    x, labels, latest = make_examples(history)
    assert x.shape[1:] == latest.shape[1:] == (10, 11)
    assert labels["Date"].is_monotonic_increasing
    assert labels["Date"].max() < signal
    assert (labels["Date"] < train_end).any()
    row = labels.iloc[0]
    stock = history[row["Stock"]]
    index = stock.index.get_loc(row["Date"])
    assert row["Actual"] == int(stock.iloc[index + 1] > stock.iloc[index])
    assert x[0, -1, 0] == pytest.approx(stock.pct_change().iloc[index])
    with pytest.raises(ValueError):
        split_dates(prices.head(100))
