"""3.2 Tokamak magnetic field, eq. (5), with U = 0."""

import numpy as np
from numba import njit


from charged.common import System

@njit(cache=True)
def B_tok(x):
    x1, x2, x3 = x
    r_squared = x1**2 + x2**2
    r = np.sqrt(r_squared)
    y1 = -(2*x2 + x1*x3) / (2*r_squared)
    y2 = (2*x1 - x2*x3) / (2*r_squared)
    y3 = (r - 1) / (2*r)
    return np.array([y1, y2, y3])

@njit(cache=True)
def A_tok(x):
    x1, x2, x3 = x
    r_squared = x1**2 + x2**2
    r = np.sqrt(r_squared)
    y1 = 0.0
    y2 = 0.5 * (x1 - np.log(r + x1))
    y3 = -0.5 * (x3 * np.arctan(x2/x1) + np.log(r_squared))
    return np.array([y1, y2, y3])



def dA_tok(x):
    raise NotImplementedError


tokamak = System(
    name="Tokamak",
    B=B_tok, A=A_tok, dA=dA_tok,
    U=lambda x: 0.0,
    gradU=lambda x: np.zeros(3),
    x0=np.array([1.2, 0.0, 0.0]),
    v0=np.array([0.0, 4.816e-4, -2.059e-3]),
)
