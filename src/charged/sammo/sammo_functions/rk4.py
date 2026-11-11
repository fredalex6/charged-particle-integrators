import numpy as np
from numba import njit

### 5A 1

@njit(cache=True)
def rk4(
        x_0: np.array,
        v_0: np.array,
        h: float,
        n_steps: int,
        f,

):
    #vectorization and optimization using jit - need to assign dimention of x and v vector before
    x_vals = np.empty((n_steps + 1, x_0.size), dtype=np.float64)
    v_vals = np.empty((n_steps + 1, x_0.size), dtype=np.float64)

    x_vals[0] = x_0
    v_vals[0] = v_0
    

    x = x_0
    v = v_0
    
    for n in range(n_steps):

        #x_n and v_n
        x = x_vals[n]
        v = v_vals[n]

        k1_x = h*v
        k1_v = h*f(x, v)

        k2_x = h*(v+1/2*k1_v)
        k2_v = h*f(x + 1/2*k1_x, v + 1/2*k1_v)

        k3_x = h*(v+1/2*k2_v)
        k3_v = h*f(x + 1/2*k2_x, v + 1/2*k2_v)
        
        k4_x = h*(v+k3_v)
        k4_v = h*f(x + k3_x, v + k3_v)

       
        v_vals[n+1] = v + 1/6*(k1_v + 2*k2_v + 2*k3_v + k4_v)
        x_vals[n+1] = x + 1/6*(k1_x + 2*k2_x + 2*k3_x + k4_x)

    return x_vals, v_vals
        
