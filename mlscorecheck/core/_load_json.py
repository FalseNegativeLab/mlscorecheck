"""
This module implements the loading of data
"""

from __future__ import annotations

import json
import os
from importlib.resources import files
from typing import Any

__all__ = ["load_json"]


def load_json(directory: str, file: str) -> Any:
    """
    Load a JSON file from the package

    Args:
        directory (str): the name of the directory to load from
        file (str): the name of the file to load

    Returns:
        obj: the loaded object
    """
    sio = files("mlscorecheck").joinpath(os.path.join(directory, file)).read_text()

    return json.loads(sio)
