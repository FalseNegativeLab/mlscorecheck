"""
This module implements a symbolic expression abstraction for the
ease of handling symbolic formulas
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._interval import Interval, IntervalUnion

from ..core import safe_eval
from ._interval import sqrt

__all__ = ["Expression"]


class Expression:
    """
    The class represents a formal expression
    """

    def __init__(
        self, expression: str, symbols: list, functional_symbols: list | None = None, **kwargs: dict
    ) -> None:
        """
        The constructor of the expression

        Args:
            expression (str): the formal expression
            symbols (list(str)): the symbols in the expression
            functional_symbols (list(str)|None): the function symbols
            kwargs (dict): the additional keyword arguments
        """
        _ = kwargs

        if functional_symbols is None:
            self.functional_symbols = {"sqrt": sqrt}

        self.expression = expression
        self.symbols = symbols

    def evaluate(self, subs: dict) -> float | int | Interval | IntervalUnion:
        """
        Evaluates the expression

        Args:
            subs (dict(str,key)): the substitution

        Returns:
            numeric|Interval|IntervalUnion: the result of the evaluation
        """
        subs = {**{symbol: subs[symbol] for symbol in self.symbols}, "sqrt": sqrt}
        return safe_eval(self.expression, subs)

    def to_dict(self) -> dict:
        """
        Converts the expression into a dictionary representation

        Returns:
            dict: the dictionary representation
        """
        return {
            "expression": self.expression,
            "symbols": self.symbols,
            "functional_symbols": self.functional_symbols,
        }
