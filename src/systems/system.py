from abc import ABC, abstractmethod

import numpy as np

# abstract system class, with methods made with
# Tokamak and the 2D charged particle system in mind
class System(ABC):
    x_init: np.ndarray
    v_init: np.ndarray

    @abstractmethod
    def B(self, x): ...

    @abstractmethod
    def A(self, x): ...

    @abstractmethod
    def dA(self, x): ...

    @abstractmethod
    def U(self, x): ...

    @abstractmethod
    def gradU(self, x): ...

    def diff_eq(self, t: float, y: np.ndarray) -> np.ndarray:
        """The differential system, the parameter 'fun' in scipy.solve_ivp."""
        x, v = y[:3], y[3:]
        _dA = self.dA(x)
        return np.concatenate([v, (_dA.T - _dA) @ v - self.gradU(x)])

    def energy(self, x, v):
        """E = 1/2 |v|^2 + U(x), eq. (3), for x, v of shape (N, 3). Returns shape (N,)."""
        return 1/2 * np.linalg.norm(v, axis=-1)**2 + self.U(x)