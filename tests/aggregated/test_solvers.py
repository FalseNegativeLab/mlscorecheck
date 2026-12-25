"""
This module tests the solver selection
"""

import pulp as pl
import pytest

from mlscorecheck.aggregated import _solvers, available_solvers, get_solver, preferred_solver_name
from mlscorecheck.aggregated._linear_programming import _normalize_status


def test_preferred_solver_is_available():
    """
    Testing that the preferred solver is one of the available ones
    """
    assert preferred_solver_name() in available_solvers()


def test_get_solver_falls_back_to_preferred():
    """
    Testing that an unavailable solver name falls back to the preferred solver
    """
    solver = get_solver("dummy", timeout=1, verbosity=0)
    assert solver.name == preferred_solver_name()


def test_get_solver_solves():
    """
    Testing that the selected solver solves a simple integer program
    """
    problem = pl.LpProblem("dummy")
    x = problem.add_variable("x", 0, 10, pl.LpInteger)
    problem += x
    problem += x >= 2.5
    problem.solve(get_solver(verbosity=0))
    assert x.varValue == 3


def test_no_solver_available(monkeypatch):
    """
    Testing the error message when no solver is available
    """
    monkeypatch.setattr(_solvers, "available_solvers", list)
    with pytest.raises(RuntimeError, match="highspy"):
        preferred_solver_name()


def test_fallback_to_any_available_solver(monkeypatch):
    """
    Testing that a solver not in the preference list is used if nothing else is available
    """
    monkeypatch.setattr(_solvers, "available_solvers", lambda: ["SOME_SOLVER"])
    assert preferred_solver_name() == "SOME_SOLVER"


class _Stats:
    """
    Mock of the PuLP >= 4 solve statistics object
    """

    def __init__(self, status, has_solution):
        self.status = status
        self.has_solution = has_solution


@pytest.mark.parametrize(
    "result, expected",
    [
        (1, 1),
        (0, 0),
        (-1, -1),
        (_Stats(1, True), 1),
        (_Stats(-1, False), -1),
        (_Stats(-4, False), 0),
        (_Stats(-4, True), 1),
        (_Stats(-6, False), 0),
    ],
)
def test_normalize_status(result, expected):
    """
    Testing the normalization of the solver status across PuLP versions
    """
    assert _normalize_status(result) == expected
