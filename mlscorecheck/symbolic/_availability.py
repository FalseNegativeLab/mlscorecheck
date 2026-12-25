"""
This module implements a function to check if a symbolic toolkit is available
"""

from __future__ import annotations

import importlib

__all__ = ["check_importability", "get_symbolic_toolkit", "symbolic_toolkits"]

symbolic_toolkits = []


def check_importability(package: str) -> str | None:
    """
    Tests the importability of a package

    Args:
        str: the name of the package

    Returns:
        str|None: the name of the package if importable or None if not importable
    """
    try:
        _ = importlib.import_module(package)
        return package
    except ModuleNotFoundError:
        return None


symbolic_toolkits.append(check_importability("sympy"))
symbolic_toolkits.append(check_importability("sage"))

symbolic_toolkits = [package for package in symbolic_toolkits if package is not None]


def get_symbolic_toolkit() -> str | None:
    """
    Returns the name of an available symbolic toolkit (in sympy, sage order)

    Returns:
        str | None: the name of the available module, or None if none available
    """
    return symbolic_toolkits[0] if len(symbolic_toolkits) > 0 else None
