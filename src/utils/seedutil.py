"""Deterministic seeding."""
from __future__ import annotations
import numpy as np


def rng_for(seed: int) -> np.random.Generator:
    """A fresh, independent NumPy Generator for a given integer seed."""
    return np.random.default_rng(int(seed))
