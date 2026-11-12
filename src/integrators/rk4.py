import numpy as np
from numba import njit

from ..systems.system import System


@njit
def f(x, v, B, gradU):
    return np.cross(v, B(x)) - gradU(x)


@njit
def rk4_step(x, v, h, B, gradU):
    k1_x = h*v
    k1_v = h*f(x, v, B, gradU)

    k2_x = h*(v+1/2*k1_v)
    k2_v = h*f(x + 1/2*k1_x, v + 1/2*k1_v, B, gradU)

    k3_x = h*(v+1/2*k2_v)
    k3_v = h*f(x + 1/2*k2_x, v + 1/2*k2_v, B, gradU)

    k4_x = h*(v+k3_v)
    k4_v = h*f(x + k3_x, v + k3_v, B, gradU)

    x_next = x + 1/6*(k1_x + 2*k2_x + 2*k3_x + k4_x)
    v_next = v + 1/6*(k1_v + 2*k2_v + 2*k3_v + k4_v)

    return x_next, v_next


@njit
def rk4_loop(x_vals, v_vals, h, B, gradU):
    N = len(x_vals) - 1
    
    for n in range(N):
        x_vals[n+1], v_vals[n+1] = rk4_step(
            x_vals[n], v_vals[n], h, B, gradU,
        )


def solve_rk4(
    system: System,
    h: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_steps = round(T / h)

    #vectorization and optimization using jit - need to assign dimention of x and v vector before
    t_vals = np.arange(n_steps + 1)*h
    x_vals = np.empty((n_steps + 1, 3))
    v_vals = np.empty((n_steps + 1, 3))

    x_vals[0] = system.x_init
    v_vals[0] = system.v_init

    rk4_loop(x_vals, v_vals, h, system.B, system.gradU)

    return t_vals, x_vals, v_vals
