"""NSGA-III searches for a range of trade-offs between four goals."""
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

from src.evaluation import CAP, check_weights, portfolio_stats


def normalise(values):
    weights = np.maximum(values, 0.0)
    weights[weights.sum(axis=1) == 0] = 1
    weights /= weights.sum(axis=1, keepdims=True)
    # With a 57% cap only one weight can exceed the limit after normalising.
    for row in weights:
        largest = row.argmax()
        if row[largest] > CAP:
            excess = row[largest] - CAP
            row += excess / (len(row) - 1)
            row[largest] = CAP
    return weights


# pymoo calls these two methods during each generation.
class BudgetRepair(Repair):
    def _do(self, problem, X, **kwargs):
        return normalise(X)


class PortfolioProblem(Problem):
    def __init__(self, mean, covariance, risk_free):
        super().__init__(n_var=len(mean), n_obj=4, xl=0.0, xu=CAP)
        self.mean = mean
        self.covariance = covariance
        self.risk_free = risk_free

    def _evaluate(self, X, out, *args, **kwargs):
        ret, vol, sharpe, hhi = portfolio_stats(X, self.mean, self.covariance, self.risk_free)
        # pymoo minimises every column, so flip signs for the two rewards.
        out["F"] = np.column_stack([vol, -ret, -sharpe, hhi])


def optimise(symbols, mean, covariance, risk_free, generations=80):
    problem = PortfolioProblem(mean, covariance, risk_free)
    directions = get_reference_directions("das-dennis", 4, n_partitions=5)
    algorithm = NSGA3(ref_dirs=directions, repair=BudgetRepair())
    result = minimize(problem, algorithm, ("n_gen", generations), seed=42, verbose=False)
    # Use the entire final population, then retain distinct non-dominated solutions.
    weights = np.unique(result.pop.get("X"), axis=0)
    check_weights(weights)
    objectives = problem.evaluate(weights)
    indices = NonDominatedSorting().do(objectives, only_non_dominated_front=True)
    weights = weights[indices]
    goals = objectives[indices]

    # Display one compromise without using any test returns to pick it.
    spread = np.ptp(goals, axis=0)
    spread[spread == 0] = 1
    scaled = (goals - goals.min(axis=0)) / spread
    distances = np.sqrt((scaled ** 2).sum(axis=1))
    best = distances.argmin()

    frontier = pd.DataFrame(weights, columns=symbols)
    frontier["Expected return"] = -goals[:, 1]
    frontier["Volatility"] = goals[:, 0]
    frontier["Sharpe"] = -goals[:, 2]
    frontier["Diversification"] = 1 - goals[:, 3]
    frontier["Ideal distance"] = distances
    frontier["Chosen"] = frontier.index == best
    frontier.index = pd.RangeIndex(1, len(frontier) + 1, name="Portfolio")
    return weights[best], frontier
