import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp
from numba import njit


from ..systems.system import System

def initialize_boris(
    system: System,
    h: float,
) -> np.ndarray:
    
    y0 = np.concatenate([
        system.x_init,
        system.v_init,
    ])
    
    sol = solve_ivp(
        system.diff_eq,
        (0, -h/2),
        y0, 
        rtol = 1e-10,
        atol = 1e-12,
    )
    
    return sol.y[3:, -1]

@njit
def boris_step(
    x: np.ndarray,
    v_half: np.ndarray,
    h: float,
    B: np.ndarray,
    grad_U: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    v_minus = v_half - h/2 * grad_U
    
    t = h/2 * B
    s = 2*t/(1 + np.dot(t, t))
    
    v_prime = v_minus + np.cross(v_minus, t)
    v_plus = v_minus + np.cross(v_prime, s)
    
    v_next_half = v_plus - h/2 * grad_U
    x_next = x + h * v_next_half
    
    return x_next, v_next_half

@njit
def boris_loop(
    positions: np.ndarray,
    velocities_half: np.ndarray,
    h: float,   
    B,
    gradU,
):
    N = len(positions) - 1
    for n in range(N + 1):
        x = positions[n]
        x_next, v_half_next = boris_step(
            x, velocities_half[n], h, B(x), gradU(x), 
        )
        velocities_half[n + 1] = v_half_next
        if n < N:
            positions[n + 1] = x_next
    
    


def solve_boris(
    system: System,
    h: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if h <= 0 or T <= 0:
        raise ValueError("h and T must be positive")
    
    N = round(T / h)
    
    if not np.isclose(N*h, T):
        raise ValueError("T must be a multiple of h")
    
    v_initial_half = initialize_boris(system, h)
    
    times = np.arange(N + 1)*h
    positions = np.empty((N + 1, 3))
    velocities_half = np.empty((N + 2, 3))
    
    positions[0] = system.x_init
    velocities_half[0] = v_initial_half
    
    boris_loop(positions, velocities_half, h, system.B, system.gradU)
    velocities = 0.5*(
        velocities_half[:-1] + velocities_half[1:]
        )
    
    return times, positions, velocities