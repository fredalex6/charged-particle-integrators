import numpy as np
import matplotlib.pyplot as plt

from charged.preddy.tokamak import Tokamak
from charged.preddy.multistep import symmetric_multistep_method
from scripts.make_reference import load_reference


T = 10**5; h = 0.1
N = round(T / h)

t_eval = h * np.arange(N + 1)
_, x_ref, v_ref = load_reference("tokamak", T, h)

tokamak = Tokamak()
x, v = symmetric_multistep_method(tokamak, h, N)

x1, x2, x3 = x.T
R = np.sqrt(x1**2 + x2**2)

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=2, figsize=(14, 6))

ax1[0].plot(x1, x2)
ax1[1].plot(R, x3)

ax1[0].set_title(rf"Tokamak, $x_1$ vs $x_2$ solved with symmetric multistep, N = {N}")
ax1[0].set_xlabel(r"$x_1$")
ax1[0].set_ylabel(r"$x_2$")
ax1[0].set_aspect("equal") 

ax1[1].set_title(rf"Tokamak, $R$ vs $x_3$ solved with symmetric multistep, N = {N}")
ax1[1].set_xlabel(r"$R = \sqrt{x_1^2 + x_2^2}$")
ax1[1].set_ylabel(r"$x_3$")

error = np.linalg.norm(x - x_ref, axis=1)
ax2[0].semilogy(t_eval, error)

ax2[0].set_title(rf"Tokamak, error for symmetric multistep, N = {N}")
ax2[0].set_xlabel(r"$t_n$")
ax2[0].set_ylabel(r"$\|x_{(n)} - x_{\text{ref}}(t_n)\|_2$")

E = tokamak.energy(x, v)
E_start = tokamak.energy(tokamak.x_init, tokamak.v_init)

e = abs(E - E_start)

ax2[1].semilogy(t_eval[2:-2], e[2:-2])

ax2[1].set_title(rf"Tokamak, energy difference, symmetric multistep, N = {N}")
ax2[1].set_xlabel(r"$t_n$")
ax2[1].set_ylabel(r"$|E(x{(n)}, v{(n)}) - E(x{(0)}, v{(0)})|$")

plt.tight_layout()
plt.show()