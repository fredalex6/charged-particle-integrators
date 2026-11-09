import numpy as np
from numba import njit

from ..systems.system import System
from ..reference import reference_solution


@njit(cache=True)
def Delta(y: np.ndarray, j: int) -> np.ndarray:
    """Five-point central difference centered in y[j]."""
    return 1/12 * (y[j-2] - 8*y[j-1] + 8*y[j+1] - y[j+2])


@njit
def F(j, x, Ax, dA, gradU, h):
    v_j = 1/h * Delta(x, j)
    A_j = 1/h * Delta(Ax, j)
    return dA(x[j]).T @ v_j - A_j - gradU(x[j])


@njit
def multistep_step(x, Ax, A, dA, gradU, h, N, beta0, beta1, alpha):
    # avoid unnecessary computation
    F_prev = F(3, x, Ax, dA, gradU, h)
    F_curr = F(4, x, Ax, dA, gradU, h)

    for n in range(4, N - 3):
        F_next = F(n+1, x, Ax, dA, gradU, h)
        rhs = h**2 * (beta1*(F_prev + F_next) + beta0*F_curr) # right-hand side of eq. (10)
        x[n+4] = rhs - alpha[:-1] @ x[n-4:n+4] # find next x value
        Ax[n+4] = A(x[n+4]) # save A(x[n+4])
        F_prev, F_curr = F_curr, F_next

    return x


def symmetric_multistep_method(system: System, h: float, N: int, a: tuple[float, float, float] = (-0.7, 0.1, 0.9)) -> tuple[np.ndarray, np.ndarray]:
    """Fourth-order symmetric multistep method, eq. (10).

    Starting values x(0), ..., x(7) from reference_solution.
    v from the five-point central difference (not available at the last two steps).
    """

    # approximate solution
    x = np.zeros((N + 1, 3))
    v = np.zeros((N + 1, 3))
    
    # save all A(x[j]) to avoid unnecessary computation
    Ax = np.zeros((N + 1, 3)) 

    # generating starting values with RK45
    t_eval = h * np.arange(8)
    x0, _ = reference_solution(system, t_eval=t_eval, rtol=1e-10, atol=1e-12)

    # initialize x with starting values
    x[:8] = x0[:8]

    for j in range(8):
        Ax[j] = system.A(x[j])

    # multistep parameters
    a1, a2, a3 = a

    beta0 = 1/3 * (20*a1*a2*a3 - 4*(a1*a2 + a1*a3 + a2*a3) - 28*(a1 + a2 + a3) - 52)
    beta1 = 1/3 * (2*a1*a2*a3 + 14*(a1*a2 + a1*a3 + a2*a3) + 26*(a1 + a2 + a3) + 38)

    alpha = np.array([1, -7/5, 9/25, 22/125, -34/125, 22/125, 9/25, -7/5, 1])

    # solve diff system with the multistep method
    x = multistep_step(x, Ax, system.A, system.dA, system.gradU, h, N, beta0, beta1, alpha)

    # estimate velocity in the system
    j = np.arange(2, N - 1)
    v[j] = 1/h * Delta(x, j)

    return x, v