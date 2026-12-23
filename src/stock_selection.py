"""Train on the first 60%, test on the next 20%, then rank stocks."""
import joblib
import pandas as pd

from src.data_collection import ROOT
from src.dl_models import predict_lstm, train_lstm
from src.feature_engineering import make_examples
from src.ml_models import evaluate_predictions, train_trees


def split_dates(prices):
    if len(prices) < 250:
        raise ValueError("Choose a longer period with at least 250 common price dates.")
    train_end = prices.index[int(len(prices) * 0.60) - 1]
    signal_date = prices.index[int(len(prices) * 0.80) - 1]
    return train_end, signal_date


def rank_stocks(probabilities):
    ranking = probabilities.copy()
    ranking["Hybrid"] = probabilities.mean(axis=1)
    ranking = ranking.sort_values("Hybrid", ascending=False, kind="stable")
    ranking["Selected"] = False
    ranking.loc[ranking.index[:10], "Selected"] = True
    ranking.index.name = "Stock"
    return ranking


def train_and_rank(prices, epochs=5, save=False):
    if prices.shape[1] < 10:
        raise ValueError("Select at least ten stocks.")
    train_end, signal_date = split_dates(prices)
    history = prices.loc[:signal_date]
    x, labels, latest = make_examples(history)
    # A feature on train_end predicts the following day, so it belongs in testing.
    train = (labels["Date"] < train_end).to_numpy()
    y = labels.loc[train, "Actual"].to_numpy()
    if len(set(y)) < 2:
        raise ValueError("Training needs both up and non-up days. Change the date range.")
    test = labels.loc[~train].reset_index(drop=True)
    dates = history.index.get_indexer(test["Date"])
    test["Target date"] = history.index[dates + 1]
    probabilities = pd.DataFrame(index=test.index)
    scores = pd.DataFrame(index=prices.columns)

    # Trees see the most recent row. The LSTM sees all ten rows.
    trees = train_trees(x[train, -1], y)
    for name, model in trees.items():
        probabilities[name] = model.predict_proba(x[~train, -1])[:, 1]
        scores[name] = model.predict_proba(latest[:, -1])[:, 1]
    model, scaler = train_lstm(x[train], y, epochs)
    probabilities["LSTM"] = predict_lstm(model, scaler, x[~train])
    scores["LSTM"] = predict_lstm(model, scaler, latest)

    probabilities["Hybrid"] = probabilities.mean(axis=1)
    # A simple constant prediction helps put accuracy in context.
    probabilities["Training base rate"] = y.mean()
    metrics = evaluate_predictions(test["Actual"], probabilities)
    predictions = pd.concat([test, probabilities], axis=1)
    if save:
        joblib.dump(trees, ROOT / "models/trees.joblib")
        joblib.dump(scaler, ROOT / "models/scaler.joblib")
        model.save(ROOT / "models/lstm.keras")
    return {"scores": rank_stocks(scores), "metrics": metrics, "predictions": predictions}
