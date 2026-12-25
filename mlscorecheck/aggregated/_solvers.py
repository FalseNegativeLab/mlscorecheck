"""
This module implements the selection of the linear programming solver.

PuLP up to version 3 bundles the CBC solver; from PuLP 4 on, no solver is
bundled and HiGHS (through the ``highspy`` package, a dependency of
mlscorecheck) is the default. Solvers are looked up lazily, at the time a
problem is solved, so importing mlscorecheck never fails because of a
missing solver.
"""

from __future__ import annotations

from typing import Any

import pulp as pl

__all__ = ["available_solvers", "get_solver", "preferred_solver_name"]

# solvers in the order of preference
SOLVER_PREFERENCE = ("PULP_CBC_CMD", "HiGHS", "HiGHS_CMD", "COIN_CMD")

# options making the CBC solver deterministic
CBC_OPTIONS = ["RandomS 1", "RandomC 1", "randomS 1", "randomC 1"]


def available_solvers() -> list[str]:
    """
    The names of the PuLP solvers available in the environment

    Returns:
        list[str]: the names of the available solvers
    """
    return list(pl.listSolvers(onlyAvailable=True))


def preferred_solver_name() -> str:
    """
    The name of the preferred available solver

    Returns:
        str: the name of the solver

    Raises:
        RuntimeError: if no solver is available
    """
    solvers = available_solvers()
    for name in SOLVER_PREFERENCE:
        if name in solvers:
            return name
    if solvers:
        return solvers[0]
    raise RuntimeError(
        "No linear programming solver is available for PuLP. Install one, "
        "for example HiGHS: pip install highspy"
    )


def get_solver(
    solver_name: str | None = None, *, timeout: float | None = None, verbosity: int = 1
) -> Any:
    """
    Instantiate a PuLP solver

    Args:
        solver_name (str|None): the name of the solver, if None or not available,
                                the preferred available solver is used
        timeout (float|None): the time limit in seconds
        verbosity (int): 0 for no solver output, non-zero to print the solver output

    Returns:
        obj: the PuLP solver object
    """
    if solver_name is None or solver_name not in available_solvers():
        solver_name = preferred_solver_name()

    params: dict[str, Any] = {"timeLimit": timeout, "msg": verbosity}
    if solver_name in ("PULP_CBC_CMD", "COIN_CMD"):
        params["options"] = CBC_OPTIONS

    return pl.getSolver(solver_name, **params)
