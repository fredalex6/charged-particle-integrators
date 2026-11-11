##5B 1

import numpy as np
from numba import njit
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from time import perf_counter


from charged.sammo.sammo_functions.rk4 import rk4
from systems.particle_2d import Particle2D

B_particle = Particle2D.B
gradU_particle = Particle2D.gradU
U_particle = Particle2D.U


###First get reference solution like in 5A

#we need to adjust f so that it takes in the stacked vector, 
#Because solve ivp only has the stacked vector.

@njit
def f(x, v):
    return np.cross(v, B_particle(x))-gradU_particle(x)


@njit(cache=True)
def energy_2D_Particle(x,v):
    return 1/2*(np.linalg.norm(v)**2) + U_particle(x)

@njit(cache=True)
def rhs(t, y):
    x = y[:3]
    v = y[3:]
    return np.concatenate((v, f(x, v)))



v_0 = np.array([0.09, 0.05, 0.20])
x_0 = np.array([0, 1.0, 0.1])


h = 0.1
T = 10**4
n_steps = int(T/h)


t_vals = h * np.arange(n_steps + 1)
runtimes = []

#solve_ivp needs stacked vector:
y_0 = np.concatenate((x_0, v_0))

stacked = solve_ivp(rhs, (0, T), y_0, method="RK45", t_eval=t_vals, rtol=1e-12, atol=1e-12)


#Get out x1, x2, x3
x_ref = stacked.y[:3, :].T





h_vals = [h/(2**i) for i in range(3)]

e_i_vals = []


# Compile RK4 before measuring its runtime
rk4(x_0, v_0, h, 1, f)

for h_i in h_vals: 
    n_steps = int(T/h_i)


    start = perf_counter()
    x_vals, v_vals = rk4(x_0, v_0, h_i, n_steps, f)
    end = perf_counter()

    runtimes.append(end-start)

   
    error_i = np.linalg.norm(x_vals[-1] - x_ref[-1])
    e_i_vals.append(error_i)


    
p_vals = [2, 4]
plt.figure(figsize=(8, 6))

plt.loglog(h_vals, e_i_vals, 'o-', label="RK4")

# Reference lines with orders 2 and 4

#For each we want the error to pass through the starting error
#and then see if the error scales as expected(C*h^4)
#This we see if the lines are parrallell.
for p in p_vals:
    reference = e_i_vals[0] * (np.array(h_vals) / h_vals[0])**p
    plt.loglog(h_vals, reference, '--', label=f"Order {p}")

plt.xlabel("Step size $h$")
plt.ylabel("Global error")
plt.title("Convergence of RK4 – 2D Particle")
plt.legend()
plt.grid(True, which="both")
plt.show()



plt.figure(figsize=(8, 6))

plt.loglog(e_i_vals, runtimes, 'o-', label="RK4")

plt.xlabel("Global error")
plt.ylabel("Runtime (seconds)")
plt.title("Work–precision diagram – 2D Particle")
plt.legend()
plt.grid(True, which="both")
plt.show()
