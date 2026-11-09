import matplotlib.pyplot as plt
import numpy as np

from scripts.make_reference import load_reference
from src.systems.particle_2d import Particle2D
from src.systems.tokamak import Tokamak

from src.integrators.boris import solve_boris
from src.integrators.multistep import symmetric_multistep_method

from pathlib import Path

T = 100000; h = 0.1
N = round(T / h)

t_eval = h * np.arange(N + 1)

#system = Particle2D(); configuration = '2d'
system = Tokamak(); configuration = 'tokamak'

if configuration == '2d':
    _, x_ref, v_ref = load_reference('particle2d', T, h)
else:
    _, x_ref, v_ref = load_reference('tokamak', T, h)

x_symmetric_multistep, v_symmetric_multistep = symmetric_multistep_method(system, h, N)

_, x_boris, v_boris = solve_boris(system, h, T)

x1_sm, x2_sm, x3_sm = x_symmetric_multistep.T
x1_bor, x2_bor, x3_bor = x_boris.T

R_sm = np.sqrt(x1_sm**2 + x2_sm**2)
R_bor = np.sqrt(x1_bor**2 + x2_bor**2)

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=2, figsize=(14, 6), layout = 'constrained')

ax1[0].plot(x1_sm, x2_sm, color = 'orange', label = 'Symmetric Multistep')
ax1[0].plot(x1_sm, x2_sm, color = 'blue', label = 'Boris')

ax1[1].plot(R_sm, x3_sm, color = 'orange')
ax1[1].plot(R_bor, x3_bor, color = 'blue')

ax1[0].set_title(rf"$x_1$ vs $x_2$")
ax1[0].set_xlabel(r"$x_1$")
ax1[0].set_ylabel(r"$x_2$")
ax1[0].set_aspect("equal") 

ax1[1].set_title(rf"$R$ vs $x_3$")
ax1[1].set_xlabel(r"$R = \sqrt{x_1^2 + x_2^2}$")
ax1[1].set_ylabel(r"$x_3$")

error_sm = np.linalg.norm(x_symmetric_multistep - x_ref, axis=1)
error_bor = np.linalg.norm(x_boris - x_ref, axis=1)
ax2[0].semilogy(t_eval, error_sm, color = 'orange')
ax2[0].semilogy(t_eval, error_bor, color = 'blue')

ax2[0].set_title(rf"Error")
ax2[0].set_xlabel(r"$t_n$")
ax2[0].set_ylabel(r"$\|x_{(n)} - x_{\text{ref}}(t_n)\|_2$")

E_sm = system.energy(x_symmetric_multistep, v_symmetric_multistep)
E_bor = system.energy(x_boris, v_boris)
E_start = system.energy(system.x_init, system.v_init)

e_sm = abs(E_sm - E_start)
e_bor = abs(E_bor - E_start)

ax2[1].semilogy(t_eval[2:-2], e_sm[2:-2], color = 'orange')
ax2[1].semilogy(t_eval[2:-2], e_bor[2:-2], color = 'blue')

ax2[1].set_title(rf"energy difference")
ax2[1].set_xlabel(r"$t_n$")
ax2[1].set_ylabel(r"$|E(x{(n)}, v{(n)}) - E(x{(0)}, v{(0)})|$")

fig.suptitle(f'{configuration} Charged particle (T = {T:g}, h = {h:g}, N = {N})')
fig.legend(loc = 'outside lower center', ncols = 2)

#chatgpt
figure_dir = Path("results") / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_dir / f"compare_long_time_{configuration}.png", dpi=300)
#chatgpt