"""Descriptive analysis of daily returns."""
import numpy as np
import pandas as pd
from scipy.stats import jarque_bera


def normality(returns):
    rows = []
    for name in returns:
        values = returns[name].dropna()
        if len(values) < 3 or values.nunique() < 2:
            rows.append([name, np.nan, np.nan, "Undefined", "Too few distinct observations."])
            continue
        statistic, p = jarque_bera(values)
        if p < 0.05:
            decision = "Reject"
            note = "Evidence against normal returns."
        else:
            decision = "Fail to reject"
            note = "Insufficient evidence against normality."
        rows.append([name, statistic, p, decision, note])
    columns = ["Stock", "JB statistic", "p-value", "Normality at 5%", "Interpretation"]
    return pd.DataFrame(rows, columns=columns).set_index("Stock")


def describe(returns):
    summary = returns.describe().T
    summary["skewness"] = returns.skew()
    summary["excess kurtosis"] = returns.kurt()
    return {
        "statistics": summary,
        "correlation": returns.corr(),
        "covariance": returns.cov(),
        "rolling_volatility": returns.rolling(20).std(),
        "jarque_bera": normality(returns),
    }
