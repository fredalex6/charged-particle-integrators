"""Shared contract for all modules.

A system is a System object. Every method has the signature

    t, x, v = method(system, h, N)

with t of shape (N+1,) and x, v of shape (N+1, 3).
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class System:
    name: str
    B: Callable     # B(x)
    A: Callable     # A(x)
    dA: Callable    # A'(x)
    U: Callable     # U(x)
    gradU: Callable # grad U(x)
    x0: np.ndarray
    v0: np.ndarray


def energy(system, x, v):
    """E = 1/2 |v|^2 + U(x), eq. (3), for x, v of shape (N, 3). Returns shape (N,)."""
    raise NotImplementedError
