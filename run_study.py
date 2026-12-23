"""Run the full experiment and save CSV reports for the dashboard."""
import argparse
import json

import pandas as pd

from src.data_collection import DEMO, NSE, ROOT, download_prices, load_sample, read_csv
from src.evaluation import volatility_reduction
from src.portfolio import build_portfolios
from src.preprocessing import clean_prices, daily_returns
from src.statistical_analysis import describe
from src.stock_selection import split_dates, train_and_rank

OUTPUT = ROOT / "outputs"
RAW = ROOT / "data/raw/yahoo_prices.csv"
PROCESSED = ROOT / "data/processed"


def run_study(raw, source, rate=0.05, epochs=5, generations=80):
    prices = clean_prices(raw)
    train_end, signal = split_dates(prices)
    returns = daily_returns(prices)
    print(f"{source} • {len(prices)} dates • {prices.shape[1]} candidates")
    print("Training models...", flush=True)
    training = train_and_rank(prices, epochs, save=True)
    print("Running portfolio optimisers...", flush=True)
    portfolios = build_portfolios(prices, training["scores"], rate, generations)
    summary = describe(returns)
    settings = {"source": source, "risk_free": rate, "epochs": epochs, "generations": generations,
                "candidates": list(prices.columns), "start": str(prices.index[0].date()),
                "end": str(prices.index[-1].date()), "train_end": str(train_end.date()),
                "signal": str(signal.date()), "execution": str(portfolios["wealth"].index[0].date())}

    # Write the run description last so the app can detect a completed run.
    (OUTPUT / "run.json").unlink(missing_ok=True)
    prices.to_csv(PROCESSED / "prices.csv")
    returns.to_csv(PROCESSED / "returns.csv")
    for name, table in {**summary, **training, **portfolios}.items():
        table.to_csv(OUTPUT / f"{name}.csv")
    (OUTPUT / "run.json").write_text(json.dumps(settings, indent=2))
    print(training["metrics"].round(4).to_string())
    print(portfolios["comparison"].round(4).to_string())
    print("Non-dominated portfolios", len(portfolios["frontier"]))
    print(f"Volatility reduction {volatility_reduction(portfolios['comparison']):.2f}%")


def load_run():
    settings = json.loads((OUTPUT / "run.json").read_text())
    prices = read_csv(PROCESSED / "prices.csv")
    training = {}
    for name in ["metrics", "scores", "predictions"]:
        training[name] = pd.read_csv(OUTPUT / f"{name}.csv", index_col=0)
    for column in ["Date", "Target date"]:
        training["predictions"][column] = pd.to_datetime(training["predictions"][column])
    portfolios = {}
    for name in ["allocation", "frontier", "expected", "comparison", "wealth", "drawdown"]:
        if name in ["wealth", "drawdown"]:
            portfolios[name] = read_csv(OUTPUT / f"{name}.csv")
        else:
            portfolios[name] = pd.read_csv(OUTPUT / f"{name}.csv", index_col=0)
    return prices, settings, training, portfolios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sample", action="store_true", help="Use the fictional data")
    mode.add_argument("--cached", action="store_true", help="Reuse the last Yahoo CSV")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--symbols", nargs="+", help="Space-separated tickers")
    parser.add_argument("--rate", type=float, default=0.05, help="Annual risk-free rate as a decimal")
    args = parser.parse_args()
    symbols = args.symbols or (DEMO if args.sample else NSE)
    symbols = list(dict.fromkeys(s.upper() for s in symbols))
    if len(symbols) < 10 or args.start >= args.end:
        parser.error("Provide at least ten distinct symbols and increasing YYYY-MM-DD dates.")
    try:
        if args.sample:
            raw = load_sample(symbols, args.start, args.end)
            source = "Synthetic sample"
        else:
            source = "Yahoo Finance"
            if args.cached:
                raw = read_csv(RAW).loc[args.start:args.end, symbols]
            else:
                raw = download_prices(symbols, args.start, args.end)
                raw.to_csv(RAW)
        run_study(raw, source, args.rate)
    except (RuntimeError, ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(1, f"Study stopped. {error}\nCheck the inputs or use --sample for offline testing.\n")


if __name__ == "__main__":
    main()
