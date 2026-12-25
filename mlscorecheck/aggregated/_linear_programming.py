"""
Some general purpose linear programming functionalities
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pulp as pl

from ..core import logger
from ._solvers import get_solver
from ._utils import random_identifier

__all__ = ["add_bounds", "create_lp_target", "solve"]


def add_bounds(lp_problem: pl.LpProblem, variables: dict, bounds: dict, label: str) -> pl.LpProblem:
    """
    Adding bounds to a linear program

    Args:
        lp_problem (pl.LpProblem): the linear programming problem
        variables (dict(str,pl.LpVariable)): the variables to add bounds to
        bounds (dict(str,tuple(float|int,float|int))): the bounds to add
        label (str): the label of the entity containing the variables
                        bounds are added to

    Returns:
        pl.LpProblem: the adjusted linear programming problem
    """
    if bounds is None:
        return lp_problem

    for variable in bounds:
        if variable in variables:
            if bounds[variable][0] is not None and not np.isnan(bounds[variable][0]):
                logger.info(
                    "%s: adding lower bound %s for %s",
                    label,
                    str(bounds[variable][0]),
                    variable,
                )
                lp_problem += bounds[variable][0] <= variables[variable]
            else:
                logger.info("%s: No lower bound for variable %s", label, variable)
            if bounds[variable][1] is not None and not np.isnan(bounds[variable][1]):
                logger.info(
                    "%s: adding upper bound %s for %s",
                    label,
                    bounds[variable][1],
                    variable,
                )
                lp_problem += variables[variable] <= bounds[variable][1]
            else:
                logger.info("%s: No upper bound for variable %s", label, variable)

    return lp_problem


def create_lp_target(
    obj: Any, scores: dict, eps: float | dict, lp_problem: pl.LpProblem
) -> pl.LpProblem:
    """
    Add the target and the score conditions to the linear programming problem

    Args:
        obj (Evaluation/Experiment): the object to process
        scores (dict(str,float)): the scores
        eps (dict(str,float)|float): the numerical uncertainties
        lp_problem (pl.LpProblem): the linear programming problem

    Returns:
        pl.LpProblem: the updated linear programming problem
    """
    for key in scores:
        if key in ["acc", "sens", "spec", "bacc"] and key in obj.scores:
            lp_problem += obj.scores[key] >= scores[key] - eps[key]
            lp_problem += obj.scores[key] <= scores[key] + eps[key]

    # adding the objective
    lp_problem += 1

    return lp_problem


def _normalize_status(result: Any) -> int:
    """
    Normalize the outcome of ``LpProblem.solve`` to the PuLP 3 status codes

    PuLP < 4 returns the status code (1: optimal, 0: not solved/timed out,
    -1: infeasible), PuLP >= 4 returns a statistics object with a richer
    status, where hitting a limit (time, nodes, etc.) has its own negative code.

    Args:
        result (int|obj): the return value of ``LpProblem.solve``

    Returns:
        int: 1 if a feasible solution was found, 0 if the solver stopped
        without a solution, -1 if the problem is infeasible, other codes are
        passed through
    """
    status = int(getattr(result, "status", result))
    if status <= -4:
        # PuLP >= 4: a limit was hit before the solver could finish
        return 1 if getattr(result, "has_solution", False) else 0
    return status


def solve(obj: Any, scores: dict, eps: float | dict, solver: Any = None) -> pl.LpProblem:
    """
    Solving a problem.

    Args:
        obj (object): an object to solve
        scores (dict(str,float)): the scores to match
        eps (dict(str,float)|float): the numerical uncertainty
        solver (obj): the solver object to use, if None, the preferred available
                        solver is used

    Returns:
        pl.LpProblem: the solved linear programming problem
    """
    if not isinstance(eps, dict):
        eps = dict.fromkeys(["acc", "sens", "spec", "bacc"], eps)

    lp_problem = pl.LpProblem(f"feasibility_{random_identifier(8)}")

    lp_problem = obj.init_lp(lp_problem, scores)

    lp_problem = create_lp_target(obj, scores, eps, lp_problem)

    if solver is None:
        solver = get_solver()

    result = lp_problem.solve(solver=solver)

    lp_problem.status = _normalize_status(result)

    return lp_problem
