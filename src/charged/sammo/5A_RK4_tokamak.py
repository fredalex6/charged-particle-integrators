import numpy as np
from numba import njit
import matplotlib.pyplot as plt


from charged.sammo.sammo_functions.rk4 import rk4
from charged.sammo.sammo_functions.tokamak import A_tok, B_tok

x_0 = np.array([1.2, 0.0, 0.0])
v_0 = np.array([0, 4.816*10**-4, -2.059*10**-3])

h = 0.1
T = 10**5
n_steps = int(T/h)

@njit
def f(x, v):
    return np.cross(v, B_tok(x))

x_vals, v_vals = rk4(x_0, v_0, h, n_steps, f)

x1 = x_vals[:, 0]
x2 = x_vals[:, 1]
x3 = x_vals[:, 2]


#Help chat with plotting x1 and x2 nicely
plt.figure(figsize=(8, 6))

plt.plot(x_vals[:, 0], x_vals[:, 1])

plt.xlabel(r"$x_1$")
plt.ylabel(r"$x_2$")
plt.title("Tokamak trajectory")
plt.axis("equal")
plt.grid()
plt.show()

R = np.sqrt(x1**2 + x2**2)

plt.figure(figsize=(8, 6))

plt.plot(R, x_vals[:, 2])

plt.xlabel(r"$R$")
plt.ylabel(r"$x_3$")
plt.title("Tokamak banana orbit")
plt.grid()
plt.show()


### 5A 2
from scipy.integrate import solve_ivp

@njit(cache=True)
def energy_tokamak(v):
    return 1/2*(np.linalg.norm(v)**2)


#we need to adjust f so that it takes in the stacked vector, 
#Because solve ivp only has the stacked vector. 
@njit(cache=True)
def rhs(t, y):
    x = y[:3]
    v = y[3:]
    return np.concatenate((v, f(x, v)))

t_vals = h * np.arange(n_steps + 1)
#solve_ivp needs stacked vector:
y_0 = np.concatenate((x_0, v_0))

stacked = solve_ivp(rhs, (0, T), y_0, method="RK45", t_eval=t_vals, rtol=1e-12, atol=1e-12)
#Get out x1, x2, x3
x_ref = stacked.y[:3, :].T

###############
#axis = 1 to get euclidian norm
error_rk4 = np.linalg.norm(x_vals - x_ref, axis=1)

#Help chat with plotting error nicely
plt.figure(figsize=(9, 6))


plt.semilogy(t_vals, error_rk4, label="RK4")

plt.xlabel("Time")
plt.ylabel(r"$\|x_n-x_{\mathrm{ref}}(t_n)\|_2$")
plt.title("Position error over time – Tokamak")
plt.legend()
plt.grid()
plt.show()

change_energy = []
for v in ((v_vals)):
    change_energy.append(np.abs(energy_tokamak(v)-energy_tokamak(v_0)))

plt.figure(figsize=(9, 6))

plt.semilogy(t_vals, change_energy, label="RK4")

plt.xlabel("Time")
plt.ylabel(r"$|E(x_n,v_n)-E(x_0,v_0)|$")
plt.title("Energy deviation over time – Tokamak")
plt.legend()
plt.grid()
plt.show()

