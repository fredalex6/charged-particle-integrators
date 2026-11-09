import numpy as np
from scipy.integrate import solve_ivp
from .systems.system import System


def reference_solution(system: System, t_eval: np.ndarray, rtol: float = 1e-12, atol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Integrate (1) from (x0, v0) (default: system.x0, system.v0) and evaluate at the times t_eval.

    Returns x, v of shape (len(t_eval), 3). 
    """
    y0 = np.concatenate([system.x_init, system.v_init])
    sol = solve_ivp(system.diff_eq, (0, t_eval[-1]), y0, t_eval=t_eval, method="RK45", rtol=rtol, atol=atol)
    
    return sol.y[:3].T, sol.y[3:].T