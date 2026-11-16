import numpy as np
from numba import njit

from .system import System


class Tokamak(System):
    def __init__(self):
        # inital values
        self.x_init = np.array([1.2, 0.0, 0.0])
        self.v_init = np.array([0.0, 4.816e-4, -2.059e-3])

    @staticmethod
    @njit(cache=True)
    def B(x) -> np.ndarray:
        x1, x2, x3 = x
        r2 = x1**2 + x2**2
        r = np.sqrt(r2)

        B1 = -(2*x2 + x1*x3) / (2 * r2)
        B2 = (2*x1 - x2*x3) / (2 * r2)
        B3 = (r - 1) / (2 * r)

        return np.array([B1, B2, B3])

    @staticmethod
    @njit(cache=True)
    def A(x: np.ndarray) -> np.ndarray:
        x1, x2, x3 = x
        r2 = x1**2 + x2**2
        r = np.sqrt(r2)

        A1 = 0.0
        A2 = 1/2 * (x1 - np.log(r + x1))
        A3 = -1/2 * (x3*np.arctan2(x2, x1) + np.log(r2)) # arctan2 avoids division by 0

        return np.array([A1, A2, A3])

    @staticmethod
    @njit(cache=True)
    def dA(x: np.ndarray) -> np.ndarray:
        """Jacobian of A. dA[i, j] = dA_i/dx_j."""
        x1, x2, x3 = x
        r2 = x1**2 + x2**2
        r = np.sqrt(r2)

        # nested tuples for JIT
        return np.array((
            (0.0, 0.0, 0.0),
            ((r - 1) / (2*r), -x2 / (2*r*(r + x1)), 0.0),
            ((x2*x3 - 2*x1) / (2*r2), -(x1*x3 + 2*x2) / (2*r2), -0.5*np.arctan2(x2, x1)),
        ))

    def U(self, x) -> float:
        return 0.0

    @staticmethod
    @njit(cache=True)
    def gradU(x) -> np.ndarray:
        return np.zeros(3)