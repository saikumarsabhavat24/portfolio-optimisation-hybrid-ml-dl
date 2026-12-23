"""Maximum Sharpe portfolio with the same budget and cap as NSGA-III."""
import numpy as np
from scipy.optimize import minimize

from src.evaluation import CAP, check_weights, portfolio_stats


def max_sharpe(mean, covariance, risk_free):
    n = len(mean)

    def negative_sharpe(weights):
        return -portfolio_stats(weights, mean, covariance, risk_free)[2]

    # Each corner of this 57%-capped simplex contains two stocks (57% and 43%).
    corners = []
    for i in range(n):
        for j in range(n):
            if i != j:
                weights = np.zeros(n)
                weights[i] = CAP
                weights[j] = 1 - CAP
                corners.append(weights)

    # When all feasible excess returns are non-positive, a corner is optimal.
    if max(w @ mean for w in corners) <= risk_free:
        return min(corners, key=negative_sharpe)

    # Start from a feasible portfolio with positive excess return.
    start = max(corners, key=lambda w: w @ mean)
    solution = minimize(negative_sharpe, start, method="SLSQP",
                        bounds=[(0, CAP)] * n,
                        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                        options={"maxiter": 500, "ftol": 1e-11})
    if not solution.success:
        raise RuntimeError("Markowitz optimisation failed. " + solution.message)
    check_weights(solution.x)
    return solution.x
