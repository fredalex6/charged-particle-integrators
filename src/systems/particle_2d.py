import numpy as np
from numba import njit

from .system import System


class Particle2D(System):
    def __init__(self):
        self.x_init = np.array([0.0, 1.0, 0.1])
        self.v_init = np.array([0.09, 0.05, 0.20])

    @staticmethod
    @njit(cache=True)
    def B(x) -> np.ndarray:
        x1, x2, x3 = x
        r2 = x1**2 + x2**2

        B1 = 0.0
        B2 = 0.0
        B3 = np.sqrt(r2)

        return np.array([B1, B2, B3])

    @staticmethod
    @njit(cache=True)
    def A(x) -> np.ndarray:
        x1, x2, x3 = x
        r2 = x1**2 + x2**2
        r = np.sqrt(r2)

        A1 = -x2 * r
        A2 = x1 * r
        A3 = 0.0

        return 1/3 * np.array([A1, A2, A3])

    @staticmethod
    @njit(cache=True)
    def dA(x) -> np.ndarray:
        """Jacobian of A. dA[i, j] = dA_i/dx_j."""
        x1, x2, x3 = x
        r2 = x1**2 + x2**2
        r = np.sqrt(r2)

        # nested tuples for JIT
        dA1 = (-x1*x2, -(r2 + x2**2), 0.0)
        dA2 = (r2 + x1**2, x1*x2, 0.0)
        dA3 = (0.0, 0.0, 0.0)

        return 1/(3*r) * np.array((dA1, dA2, dA3))

    @staticmethod
    @njit(cache=True)
    def U(self, x) -> float:
        x1, x2, x3 = x.T
        r2 = x1**2 + x2**2

        return 1/100 * 1/np.sqrt(r2)

    @staticmethod
    @njit(cache=True)
    def gradU(x) -> np.ndarray:
        x1, x2, x3 = x
        r2 = x1**2 + x2**2

        dU1 = x1 / r2**(3/2)
        dU2 = x2 / r2**(3/2)
        dU3 = 0.0

        return -1/100 * np.array([dU1, dU2, dU3])