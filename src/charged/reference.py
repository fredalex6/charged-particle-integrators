"""Reference solution with solve_ivp, also used for starting values."""

import numpy as np
from scipy.integrate import solve_ivp


def rhs(t, y, system):
    """Right-hand side of (1) with y = [x, v]."""
    raise NotImplementedError


def reference_solution(system, t, x0=None, v0=None, rtol=1e-12, atol=1e-12):
    """Integrate (1) from (x0, v0) (default: system.x0, system.v0) and evaluate at the times t.

    Returns x, v of shape (len(t), 3). t may be decreasing (backward half step for Boris).
    """
    raise NotImplementedError
