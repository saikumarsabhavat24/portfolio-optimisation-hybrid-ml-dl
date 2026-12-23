import numpy as np
import pandas as pd

from src.data_collection import SAMPLE, read_csv
from src.ml_models import evaluate_predictions
from src.stock_selection import rank_stocks, split_dates, train_and_rank


def test_exact_top_ten_and_mean():
    scores = pd.DataFrame({"tree": np.arange(12) / 12, "lstm": [0.4] * 12})
    ranking = rank_stocks(scores)
    assert ranking.Selected.sum() == 10
    assert list(ranking.index[ranking.Selected]) == list(range(11, 1, -1))
    assert ranking.loc[6, "Hybrid"] == 0.45


def test_undefined_auc():
    probabilities = pd.DataFrame({"test": [0.9, 0.8]})
    result = evaluate_predictions(np.array([1, 1]), probabilities)
    assert np.isnan(result.loc["test", "ROC-AUC"])
    assert result.loc["test", "Error rate"] == 0


def test_training_and_separate_target_dates():
    prices = read_csv(SAMPLE).iloc[:265]
    train_end, signal = split_dates(prices)
    result = train_and_rank(prices, epochs=1)
    test = result["predictions"]
    assert test["Target date"].min() > train_end
    assert test["Target date"].max() == signal
    assert (test["Target date"] > test.Date).all()
    names = ["Random Forest", "Gradient Boosting", "LSTM"]
    assert test[names].ge(0).all().all() and test[names].le(1).all().all()
    np.testing.assert_allclose(test[names].mean(axis=1), test.Hybrid)
    assert np.isfinite(result["metrics"]).all().all()
    assert result["scores"].Selected.sum() == 10
